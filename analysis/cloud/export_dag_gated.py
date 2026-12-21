#!/usr/bin/env python
"""export_dag_gated.py -- the browsable export of a DAG-gated run (`dag-gated-export/1`).

Spec: docs/superpowers/specs/2026-11-11-dag-gated-dashboard-export.md. Reads a fitted
run dir and writes `<run>/dag_export/{manifest,nodes,vocab,topics}.json` (minified,
columnar; the browser in `dag-dashboard/` reads them), then prints the raw and gzip
size of each file and the total (also in `manifest.sizes`). Pure Python + numpy: no
Spark, no YARN, safe on the master mid-anything. The pure work is
`charmpheno.export.dag_gated`; this file only gathers the inputs:

- `<run>/model/result` (spark_vi.io.export.load_result): λ per domain, and the node set
  (`metadata["dag_node_set"]`, with n_bg and tpn) -- the cleaned model when the fit
  dropped unsupported nodes;
- `<run>/label_dag.json`: the DAG the fit was GIVEN (every node the browser shows:
  kept, pruned, spliced, unsupported);
- `<run>/bundle_meta.json`: the per-domain vocab maps (term code -> index);
- `<run>/manifest.json`: domain names, cdr, mondo_version / mondo_cache_dir, and the
  node-statistics file name;
- `<run>/node_statistics.tsv` (the model AS FITTED): the support of the nodes dropped as
  unsupported, which the cleaned node set no longer carries (banded on export);
- Mondo labels for every given node from the Mondo release's `mondo_nodes.tsv` in the
  fit's Mondo cache (`<mondo_cache_dir>/<mondo_version>_mondo_nodes.tsv`, fetched once
  if absent, as the fit fetches it); fallback: the bundle meta's names (kept nodes
  only), then the id;
- term names: `--names <csv>` (resolve_vocab_names / inspect_topics format), or
  `--resolve-names` (runs resolve_vocab_names.py: a targeted `bq query`, off-YARN), or
  `<run>/concept_names.csv` when present;
- marks (optional): each node's OWN codes from `<run>/code_map.tsv` (the fit's code
  ladder landed on the fitted node set; `--own-codes TSV`, `--no-own-codes`) and its
  POSITIVE HPO-profile concepts from `<run>/profile_marks.tsv` (`hpo_profile_marks.py`,
  `make profile-marks`; `--profile-marks TSV`, `--no-profile`), read against the
  condition vocabulary. A `profile_marks.json` next to the marks TSV (the make target
  writes it) names the HPO release; `--hpo-release` overrides it. With the profile, the
  stage-1 profile-terms table `<run>/hpoa/profile_terms.tsv` (`hpoa_profile_survey.py
  --emit-profile`, also made by `make profile-marks`; `--profile-terms TSV`,
  `--no-profile-terms`) adds, per topic node, every positive HPO annotation term with
  why it is or is not counted; it needs the marks table's `hp_id` column.

The export holds model parameters and banded node support only: no per-document or
patient data (AGENTS.md, egress floor). It refuses a run whose vocabulary floor
(`corpus_manifest.min_patient_count`) or node-set floor (`min_docs_per_node`) is below
the egress floor, and ships the topic NPMI only when the result's `min_pair_count` is at
least the floor (readout `--npmi --npmi-min-pair-count 20`). Still: copy it out of the
workspace only per the workspace's egress rules.

  python export_dag_gated.py --run-dir <run> [--names concept_names.csv | --resolve-names]
  make -C analysis/cloud export-dag-gated ID=173 RESOLVE_NAMES=1
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent.parent / "spark-vi"),
           str(_HERE.parent.parent / "charmpheno")):
    if _p not in sys.path:
        sys.path.append(_p)


def resolve_run(pattern) -> Path:
    """An exact run dir, or a glob (`.../0173-*`) matching exactly one dir that holds a
    saved model (`model/result/manifest.json`)."""
    p = Path(pattern)
    if (p / "model" / "result" / "manifest.json").exists():
        return p
    hits = [Path(m) for m in glob.glob(str(pattern))
            if (Path(m) / "model" / "result" / "manifest.json").exists()]
    if len(hits) != 1:
        raise SystemExit(f"[export-dag-gated] {pattern!r} matches {len(hits)} run dirs "
                         "with a saved model (<run>/model/result); pass an exact dir")
    return hits[0]


def given_dag_from_edges(edges) -> dict:
    """`[[child, parent | null], ...]` -> `{node: [parents]}`, every node a key."""
    out: dict = {}
    for c, p in edges:
        out.setdefault(c, [])
        if p is not None:
            out[c].append(p)
            out.setdefault(p, [])
    return {n: sorted(ps, key=str) for n, ps in out.items()}


def load_term_names(path) -> dict:
    """`{(domain, code): name}` for new CSVs; legacy files use `{code: name}`."""
    names = {}
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        first = next(reader, None)
        domain_keyed = first is not None and first[:3] == [
            "domain", "concept_id", "concept_name"]
        rows = reader if domain_keyed else ([first] if first else []) + list(reader)
        for row in rows:
            if len(row) < 2 or not row[0].strip():
                continue
            k = row[1].strip() if domain_keyed else row[0].strip()
            try:
                k = int(k)
            except ValueError:
                if k == "concept_id":
                    continue
            names[(row[0], k) if domain_keyed else k] = row[2] if domain_keyed else row[1]
    return names


def _mondo_nodes_file(cache_dir, version, *, fetch=True, run_dir=None):
    """The fit's `mondo_nodes.tsv`, looked up where a relative cache dir may resolve
    (cwd, the run dir, the repo root, analysis/cloud); fetched into the first
    candidate when absent and `fetch`. None when unavailable."""
    fname = f"{version}_mondo_nodes.tsv"
    c = Path(cache_dir)
    roots = [Path.cwd(), *( [Path(run_dir)] if run_dir else []), _HERE.parent.parent,
             _HERE]
    cands = [c] if c.is_absolute() else [r / c for r in roots]
    for d in cands:
        if (d / fname).exists() and (d / fname).stat().st_size > 0:
            return d / fname
    if not fetch:
        return None
    try:
        from charmpheno.mondo.ontology import download_cached
        return download_cached(version, "mondo_nodes.tsv", cands[0])
    except Exception as exc:          # offline, or no write access
        print(f"[export-dag-gated] could not fetch the Mondo {version} nodes file "
              f"({exc}); falling back to the bundle meta's names", flush=True)
        return None


def load_mondo_names(path, wanted) -> dict:
    """`{curie: label}` for the `wanted` ids from a Mondo `mondo_nodes.tsv`
    (columns include `id` and `name`)."""
    wanted = {str(w) for w in wanted}
    out = {}
    csv.field_size_limit(1 << 24)
    with open(path, newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        for row in r:
            i = row.get("id")
            if i in wanted and row.get("name"):
                out[i] = row["name"]
    return out


def _node_cid(n):
    if isinstance(n, int):
        return n
    s = str(n)
    try:
        return int(s.split(":", 1)[1]) if ":" in s else int(s)
    except ValueError:
        return None


def node_names_for(nodes, *, mondo_tsv=None, bundle_names=None) -> tuple:
    """`({node: label}, n from Mondo, n from the bundle meta)`: Mondo labels first,
    then the bundle meta's `name_by_id` (keyed by the bridge's integer cid, kept nodes
    only); an unnamed node keeps its id (the exporter's default)."""
    names = load_mondo_names(mondo_tsv, nodes) if mondo_tsv else {}
    n_mondo = sum(1 for n in nodes if str(n) in names)
    out = {n: names[str(n)] for n in nodes if str(n) in names}
    n_bundle = 0
    for n in nodes:
        if n in out:
            continue
        c = _node_cid(n)
        v = (bundle_names or {}).get(str(c)) if c is not None else None
        if v is not None and str(v) != str(n):
            out[n] = v
            n_bundle += 1
    return out, n_mondo, n_bundle


def unsupported_support(run, manifest) -> dict:
    """`{node id (str): support}` from the as-fitted node statistics TSV, or {}."""
    fname = ((manifest.get("node_statistics") or {}).get("file")
             or "node_statistics.tsv")
    p = Path(run) / fname
    if not p.exists():
        return {}
    out = {}
    with open(p, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("node") and row.get("support"):
                out[row["node"]] = int(float(row["support"]))
    return out


def load_own_codes(path, nodes) -> dict:
    """`{node id: {std concept id}}` from a `code_map.tsv` (`std_cid\tnode_cid`, the fit
    driver's `write_code_map`; read with inspect_topics' `load_code_map`). The node's
    integer cid is mapped back to its id among `nodes` (`_node_cid`, the bridge's
    `node_cid`); rows on a cid outside `nodes` are dropped."""
    from inspect_topics import load_code_map
    by_cid = {}
    for n in nodes:
        c = _node_cid(n)
        if c is not None:
            by_cid[c] = n
    out = {}
    for cid, stds in load_code_map(path).items():
        n = by_cid.get(int(cid))
        if n is not None:
            out.setdefault(n, set()).update(int(x) for x in stds)
    return out


def read_profile_marks(path) -> list:
    """`[(mondo_id, concept_id, neg)]`, deduplicated, from a profile-marks TSV
    (`hpo_profile_marks.py`: columns mondo_id, hp_id, concept_id, neg; extra columns,
    e.g. `hp_id` or an `--emit-eta` table's, are ignored). `neg` parsed as
    `profile_eta` parses it."""
    from profile_eta import _neg_flags
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if rows:
        for col in ("mondo_id", "concept_id", "neg"):
            if col not in rows[0]:
                raise SystemExit(f"[export-dag-gated] {path} has no {col} column "
                                 f"(columns: {list(rows[0])})")
    negs = _neg_flags([r["neg"] for r in rows])
    # deduplicated: the table carries one row per (node, HPO term, concept)
    return sorted({(str(r["mondo_id"]), int(r["concept_id"]), bool(g))
                   for r, g in zip(rows, negs)})


def read_profile_mark_terms(path):
    """`[(mondo_id, hp_id, concept_id, neg)]` from a profile-marks TSV carrying `hp_id`
    (`hpo_profile_marks.py` since the HPO-terms block), or None when the table has no
    `hp_id` column (an older table: its rows cannot be tied to a profile term)."""
    from profile_eta import _neg_flags
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows or "hp_id" not in rows[0]:
        return None
    negs = _neg_flags([r["neg"] for r in rows])
    return [(str(r["mondo_id"]), str(r["hp_id"]), int(r["concept_id"]), bool(g))
            for r, g in zip(rows, negs)]


def read_profile_terms(path) -> list:
    """`[(mondo_id, hp_id, hp_name, neg, n_snomed_codes)]` from the stage-1
    `hpoa_profile_survey.py --emit-profile` TSV (columns mondo_id, hp_id, hp_name, neg,
    freq, n_snomed_codes; extra columns ignored)."""
    from profile_eta import _neg_flags
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if rows:
        for col in ("mondo_id", "hp_id", "neg", "n_snomed_codes"):
            if col not in rows[0]:
                raise SystemExit(f"[export-dag-gated] {path} has no {col} column "
                                 f"(columns: {list(rows[0])})")
    negs = _neg_flags([r["neg"] for r in rows])
    return [(str(r["mondo_id"]), str(r["hp_id"]), str(r.get("hp_name") or ""), bool(g),
             int(float(r["n_snomed_codes"] or 0))) for r, g in zip(rows, negs)]


def marks_domain_index(domains) -> int:
    """The condition domain (own codes and profile concepts are Condition concepts):
    the domain named `condition`, else domain 0 (inspect_topics' convention)."""
    for m, d in enumerate(domains):
        if str(d).lower().startswith("condition"):
            return m
    return 0


def format_sizes(sizes) -> str:
    from charmpheno.export.dag_gated import FILES
    lines = [f"  {'file':<14} {'raw':>12} {'gzip':>12}"]
    tr = tg = 0
    for f in FILES:
        r, g = sizes[f]
        tr += r
        tg += g
        lines.append(f"  {f:<14} {r:>12,} {g:>12,}")
    lines.append(f"  {'total':<14} {tr:>12,} {tg:>12,}"
                 f"   ({tr / 1e6:.2f} MB raw, {tg / 1e6:.2f} MB gzip)")
    return "\n".join(lines)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True,
                    help="the run dir (or a quoted glob such as '.../0173-*')")
    ap.add_argument("--out", default=None, help="output dir (default <run>/dag_export)")
    ap.add_argument("--single-file", default=None, metavar="HTML",
                    help="also write the browser page with the export embedded, one "
                         "self-contained file that opens without a server (default "
                         "<run>/dag_view.html; see dag-dashboard/README.md)")
    ap.add_argument("--no-single-file", action="store_true",
                    help="do not write the self-contained page")
    ap.add_argument("--npmi-file", default=None, metavar="JSON",
                    help="topic NPMI to ship per topic (topic_npmi.py output; default "
                         "<run>/npmi_top10.json when it exists)")
    ap.add_argument("--no-npmi", action="store_true", help="ship no NPMI")
    ap.add_argument("--own-codes", default=None, metavar="TSV",
                    help="each node's own codes (std_cid, node_cid; default "
                         "<run>/code_map.tsv when it exists)")
    ap.add_argument("--no-own-codes", action="store_true", help="ship no own codes")
    ap.add_argument("--profile-marks", default=None, metavar="TSV",
                    help="HPO-profile marks (mondo_id, concept_id, neg; "
                         "hpo_profile_marks.py / `make profile-marks`; default "
                         "<run>/profile_marks.tsv when it exists)")
    ap.add_argument("--no-profile", action="store_true", help="ship no HPO profile")
    ap.add_argument("--profile-terms", default=None, metavar="TSV",
                    help="every HPO profile term per node (hpoa_profile_survey.py "
                         "--emit-profile; default <run>/hpoa/profile_terms.tsv when it "
                         "exists): ships each topic node's positive HPO terms with why "
                         "each is or is not counted")
    ap.add_argument("--no-profile-terms", action="store_true",
                    help="ship no per-node HPO terms")
    ap.add_argument("--no-force-profile", action="store_true",
                    help="do not add a node's HPO-profile concepts to its topic's shipped "
                         "terms (by default every one ships, however low its weight)")
    ap.add_argument("--hpo-release", default=None,
                    help="the HPO release the profile marks came from (default: the "
                         "marks TSV's .json sidecar, written by `make profile-marks`)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--names", default=None,
                   help="term-name CSV (concept_id,concept_name), keyed by the vocab "
                        "feature id (resolve_vocab_names.py's output)")
    g.add_argument("--resolve-names", action="store_true",
                   help="run resolve_vocab_names.py (a targeted bq query, off-YARN) "
                        "into <run>/concept_names.csv first")
    ap.add_argument("--mondo-cache-dir", default=None,
                    help="override the manifest's corpus_manifest.mondo_cache_dir")
    ap.add_argument("--mondo-version", default=None,
                    help="override the manifest's corpus_manifest.mondo_version")
    ap.add_argument("--no-fetch-mondo", action="store_true",
                    help="never download the Mondo nodes file; fall back to the "
                         "bundle meta's names (kept nodes only)")
    ap.add_argument("--top-beta", type=int, default=40)
    ap.add_argument("--top-lift", type=int, default=40)
    ap.add_argument("--lift-pool", type=int, default=200)
    ap.add_argument("--created-utc", default=None,
                    help="pin manifest.created_utc (reproducible exports)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from charmpheno.egress import EGRESS_FLOOR
    from charmpheno.export.dag_gated import build_export, npmi_exportable, write_export
    from spark_vi.dag.nodeset import NodeSet
    from spark_vi.io.export import load_result

    run = resolve_run(args.run_dir)
    out = Path(args.out) if args.out else run / "dag_export"
    manifest = json.loads((run / "manifest.json").read_text())
    cm = manifest.get("corpus_manifest") or {}
    # Disclosure: the vocabulary must be floored at the egress floor (every shipped
    # term attested by >= EGRESS_FLOOR patients). Refuse when it is not, or unknown.
    mpc = cm.get("min_patient_count")
    if mpc is None or int(mpc) < EGRESS_FLOOR:
        raise SystemExit(
            f"[export-dag-gated] refusing: the run's corpus_manifest.min_patient_count "
            f"is {mpc!r}, but an export needs a vocabulary floored at >= {EGRESS_FLOOR} "
            "patients per term (the egress floor)")
    label_dag = json.loads((run / "label_dag.json").read_text())
    meta = json.loads((run / "bundle_meta.json").read_text())
    res = load_result(str(run / "model" / "result"))
    md = res.metadata["dag_node_set"]
    ns = NodeSet.from_dict(md)
    n_bg, tpn = int(md["n_bg"]), int(md["tpn"])
    lam = res.global_params["lambda"]
    if not isinstance(lam, dict):
        lam = {0: lam}
    vocab_maps = meta.get("vocab_maps") or [meta["vocab_map"]]
    domains = list(manifest.get("domain_names") or
                   [f"domain{m}" for m in range(len(vocab_maps))])
    given = given_dag_from_edges(label_dag.get("dag") or meta.get("label_dag"))
    print(f"[export-dag-gated] {run.name}: K={n_bg + len(ns.nodes) * tpn} "
          f"({n_bg} bg + {len(ns.nodes)} nodes x {tpn}); given DAG {len(given)} nodes "
          f"({len(ns.nodes)} kept / {len(ns.pruned)} pruned / {len(ns.spliced)} "
          f"spliced / {len(ns.unsupported)} unsupported); domains "
          + ", ".join(f"{d} {len(vm)}" for d, vm in zip(domains, vocab_maps)),
          flush=True)

    # term names
    names_path = args.names
    if args.resolve_names:
        names_path = str(run / "concept_names.csv")
        cmd = [sys.executable, str(_HERE / "resolve_vocab_names.py"), "--run-dir",
               str(run), "--bundle-meta", str(run / "bundle_meta.json"),
               "--out", names_path]
        print("[export-dag-gated] resolving term names: " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    elif names_path is None and (run / "concept_names.csv").exists():
        names_path = str(run / "concept_names.csv")
    term_names = load_term_names(names_path) if names_path else {}
    if not term_names:
        print("[export-dag-gated] WARNING: no term names: the page will show term CODES "
              "only. Re-run with RESOLVE_NAMES=1 (make) / --resolve-names, or pass "
              "--names <csv>.", flush=True)
    print(f"[export-dag-gated] term names: {len(term_names)} from "
          f"{names_path or '(none: vocab.name stays empty)'}", flush=True)

    # node names
    version = args.mondo_version or cm.get("mondo_version")
    cache_dir = args.mondo_cache_dir or cm.get("mondo_cache_dir") or "data/mondo"
    tsv = (_mondo_nodes_file(cache_dir, version, fetch=not args.no_fetch_mondo,
                             run_dir=run) if version else None)
    node_names, n_mondo, n_bundle = node_names_for(
        list(given), mondo_tsv=tsv, bundle_names=meta.get("name_by_id"))
    print(f"[export-dag-gated] node names: {n_mondo} from {tsv or '(no Mondo file)'}, "
          f"{n_bundle} from the bundle meta, {len(given) - n_mondo - n_bundle} "
          "unnamed (id shown)", flush=True)

    stats = unsupported_support(run, manifest)
    extra = {n: stats.get(str(n)) for n in ns.unsupported}
    n_known = sum(v is not None for v in extra.values())
    print(f"[export-dag-gated] unsupported-node support from the as-fitted node "
          f"statistics: {n_known} of {len(extra)}", flush=True)

    npmi = None
    if not args.no_npmi:
        npath = Path(args.npmi_file) if args.npmi_file else run / "npmi_top10.json"
        if npath.exists():
            npmi = json.loads(npath.read_text())
            ok, why = npmi_exportable(npmi)
            if ok:
                print(f"[export-dag-gated] NPMI from {npath} (top {npmi.get('top_n')}, "
                      f"{npmi.get('split')} split, min_pair_count "
                      f"{npmi.get('min_pair_count')})", flush=True)
            else:
                print(f"[export-dag-gated] NPMI from {npath} NOT shipped: {why}",
                      flush=True)
                npmi = None
        else:
            print(f"[export-dag-gated] no NPMI ({npath} not found; run the readout "
                  "with --npmi first, or pass --npmi-file)", flush=True)
    # marks: own codes and HPO profile concepts (ontology / code-ladder mappings)
    md = marks_domain_index(domains)
    own_codes = profile = hpo_terms = hpo_names = None
    marks_meta = {}
    if not args.no_own_codes:
        opath = Path(args.own_codes) if args.own_codes else run / "code_map.tsv"
        if opath.exists():
            own_codes = load_own_codes(opath, list(given))
            marks_meta["own"] = {"source": opath.name}
            print(f"[export-dag-gated] own codes from {opath}: "
                  f"{sum(len(v) for v in own_codes.values())} (code, node) pairs on "
                  f"{len(own_codes)} nodes (domain {domains[md]})", flush=True)
        elif args.own_codes:
            raise SystemExit(f"[export-dag-gated] --own-codes: {opath} not found")
        else:
            print(f"[export-dag-gated] no own codes ({opath} not found)", flush=True)
    if not args.no_profile:
        ppath = (Path(args.profile_marks) if args.profile_marks
                 else run / "profile_marks.tsv")
        if ppath.exists():
            from charmpheno.export.dag_gated import positive_profile_sets
            profile, pst = positive_profile_sets(read_profile_marks(ppath))
            rel = args.hpo_release
            side = ppath.with_suffix(".json")
            if rel is None and side.exists():
                rel = (json.loads(side.read_text()) or {}).get("hpo_release")
            marks_meta["profile"] = {"source": ppath.name,
                                     **({"hpo_release": rel} if rel else {})}
            n_in = sum(1 for n in profile if n in given)
            print(f"[export-dag-gated] HPO profile from {ppath}"
                  f"{f' (HPO {rel})' if rel else ''}: {pst['n_rows']} rows, "
                  f"{pst['n_neg_rows']} NOT-annotated dropped, {pst['n_contested']} "
                  f"contested concepts dropped; {len(profile)} profiled nodes, {n_in} "
                  "in the label DAG", flush=True)
            if not args.no_profile_terms:
                tpath = (Path(args.profile_terms) if args.profile_terms
                         else run / "hpoa" / "profile_terms.tsv")
                if tpath.exists():
                    mrows = read_profile_mark_terms(ppath)
                    if mrows is None:
                        msg = (f"{ppath} has no hp_id column (an older table), so its "
                               "concepts cannot be tied to the HPO terms; re-run `make "
                               "profile-marks`")
                        if args.profile_terms:
                            raise SystemExit(f"[export-dag-gated] --profile-terms: {msg}")
                        print(f"[export-dag-gated] no HPO terms: {msg}", flush=True)
                    else:
                        from charmpheno.export.dag_gated import hpo_term_statuses
                        hpo_terms, hpo_names = hpo_term_statuses(
                            read_profile_terms(tpath), mrows, profile, vocab_maps[md])
                        marks_meta["profile_terms"] = {"source": tpath.name}
                        print(f"[export-dag-gated] HPO terms from {tpath}: "
                              f"{sum(len(v) for v in hpo_terms.values())} positive "
                              f"(node, term) pairs on {len(hpo_terms)} nodes", flush=True)
                elif args.profile_terms:
                    raise SystemExit(f"[export-dag-gated] --profile-terms: {tpath} "
                                     "not found")
                else:
                    print(f"[export-dag-gated] no HPO terms ({tpath} not found; `make "
                          "profile-marks ID=N` writes it)", flush=True)
        elif args.profile_marks:
            raise SystemExit(f"[export-dag-gated] --profile-marks: {ppath} not found")
        else:
            print(f"[export-dag-gated] no HPO profile ({ppath} not found; "
                  "`make profile-marks ID=N` writes it)", flush=True)
    files = build_export(
        lam, ns, n_bg=n_bg, tpn=tpn, given_dag=given, domains=domains,
        vocab_maps=vocab_maps, node_names=node_names, term_names=term_names,
        extra_support=extra, run=run.name, mondo_version=version or "",
        cdr=cm.get("cdr", ""), created_utc=args.created_utc,
        top_beta=args.top_beta, top_lift=args.top_lift, lift_pool=args.lift_pool,
        npmi=npmi, own_codes=own_codes, profile=profile, marks_meta=marks_meta,
        marks_domain=md, force_profile=not args.no_force_profile,
        hpo_terms=hpo_terms, hpo_names=hpo_names)
    sizes = write_export(files, out)
    mk = files["manifest.json"].get("marks")
    if mk:
        nd = files["nodes.json"]
        for key in ("own", "profile"):
            if key in mk:
                print(f"[export-dag-gated] marks.{key}: {mk[key]['nodes']} nodes listed, "
                      f"{sum(1 for x in nd[key + '_n'] if x)} with a concept in the "
                      "vocabulary", flush=True)
        tm = (mk.get("profile") or {}).get("terms")
        if tm:
            print(f"[export-dag-gated] marks.profile.terms: {tm['nodes']} topic nodes, "
                  f"{tm['hpo_terms']} HPO terms; (node, term) pairs by status "
                  + ", ".join(f"{k} {v}" for k, v in tm["by_status"].items()), flush=True)
        dm = files["manifest.json"]["domains"][mk["domain"]]
        print(f"[export-dag-gated] vocab: {dm.get('mark_terms', 0)} marked terms added "
              f"to {domains[mk['domain']]} (in no shipped topic list)", flush=True)
    n_null = sum(s is None for s in files["nodes.json"]["support"])
    print(f"[export-dag-gated] wrote {out} ({len(files['nodes.json']['id'])} nodes, "
          f"{n_null} with support not recorded; {len(files['vocab.json']['code'])} "
          f"terms; {len(files['topics.json']['node'])} topics)", flush=True)
    print(format_sizes(sizes), flush=True)
    if not args.no_single_file:
        from charmpheno.export.dag_gated import embed_in_page
        page = _HERE.parent.parent / "dag-dashboard" / "index.html"
        html_out = Path(args.single_file) if args.single_file else run / "dag_view.html"
        html_out.write_text(embed_in_page(page.read_text(encoding="utf-8"), out),
                            encoding="utf-8")
        print(f"[export-dag-gated] wrote the self-contained page {html_out} "
              f"({html_out.stat().st_size / 1e6:.2f} MB): open it in a browser, no server "
              "needed", flush=True)
    return files, sizes


if __name__ == "__main__":
    main()
