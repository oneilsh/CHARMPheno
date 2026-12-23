"""Row meaning: does each topic-word row of a multi-domain fit mean something?

Two checks, pooled into one score per run (spec
docs/superpowers/specs/2026-12-22-domain-row-meaning-design.md):
  * data backing: `spark_vi.eval.topic.credible.credible_words` says which words of a
    row the data supports. A row with no word shown is either thin (no word reaches
    the data floor: too little data) or no-credible (enough data, nothing over its
    corpus rate: it mirrors the corpus); spark-vi's `RowBacking` reports both. A
    top-N slot of a row that is not thin holding an unbacked word is a hidden word.
  * cross-domain coupling: `npmi_cross[_<tag>].json` (topic_npmi.run_npmi_cross,
    written by `dag_gated_readout --npmi-cross`) says whether a row's words co-occur
    with the topic's other rows' words beyond chance.

EGRESS: the .md and stdout carry pooled counts, shares and medians only. Per-topic
data stays in the run-dir JSON (workspace-internal).

    python analysis/cloud/row_meaning.py score <run_dir> [--tag T] [--eta 0.01,0.02]
    python analysis/cloud/row_meaning.py compare <run_a> <run_b> [--tag T]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from charmpheno.egress import EGRESS_FLOOR
from spark_vi.eval.topic.credible import credible_words

TOP_N = 10


def eta_of(manifest):
    """Per-domain η the fit used, from `manifest["topic_concentration"]["eta"]`."""
    tc = (manifest or {}).get("topic_concentration")
    if not tc or tc.get("eta") is None:
        raise ValueError("manifest has no topic_concentration.eta: this run predates "
                         "the saved prior; re-fit, or score it with "
                         "`row_meaning.py score <run> --eta a,b,...` (the readout "
                         "has no --eta)")
    return [float(x) for x in np.atleast_1d(tc["eta"])]


def _lams(run_dir):
    npz = np.load(Path(run_dir) / "gated_pc_result.npz")
    if "lambda" in npz.files:
        return [npz["lambda"]]
    ks = sorted((k for k in npz.files if k.startswith("lambda_")),
                key=lambda k: int(k.split("_", 1)[1]))
    return [npz[k] for k in ks]


def _median(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return float(np.median(xs)) if xs else float("nan")


def _share(a, b):
    return (a / b) if b else float("nan")


def row_states(b):
    """(thin, no_credible), each (K,) bool, from one domain's `RowBacking`.

    thin: no word of the row reaches the data floor (λ − η >= min_data); the row
    learned nothing there. no_credible: the row has data, but no word clears the
    credible bound over its corpus rate. spark-vi computes both (`credible_words`,
    spark-vi #27); a row with neither has at least one shown word."""
    return np.asarray(b.thin, dtype=bool), np.asarray(b.no_credible, dtype=bool)


def _cross_path(run_dir, tag):
    return Path(run_dir) / (("npmi_cross_" + tag if tag else "npmi_cross") + ".json")


def _topic_table(run_dir, tag=None, eta=None):
    """Per-topic facts of one run: (meta, entries). Each entry: topic, kind, cid
    (from the cross JSON row, else None), per-domain backing counts, and the cross
    JSON row (else None). Workspace-internal; only aggregates leave it."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    lams = _lams(run_dir)
    n_bg = int(manifest["n_bg"])
    names = manifest.get("domain_names") or [f"dom{i}" for i in range(len(lams))]
    names = [names[m] if m < len(names) else str(m) for m in range(len(lams))]
    eta = list(eta) if eta is not None else eta_of(manifest)
    backs = credible_words({m: x for m, x in enumerate(lams)}, eta,
                           min_data=float(EGRESS_FLOOR))
    cj = _cross_path(run_dir, tag)
    cross_js = json.loads(cj.read_text()) if cj.exists() else None
    top_n = int((cross_js or {}).get("top_n", TOP_N))
    cross_by_topic = ({int(r["topic"]): r for r in cross_js["rows"]}
                      if cross_js else {})
    states = [row_states(b) for b in backs]
    entries = []
    for k in range(lams[0].shape[0]):
        bk = {}
        for m, (lam, b) in enumerate(zip(lams, backs)):
            td, nc = (bool(states[m][0][k]), bool(states[m][1][k]))
            top = np.argsort(-lam[k], kind="stable")[:top_n]
            bk[m] = dict(thin_data=td, no_credible=nc,
                         slots=0 if td else len(top),
                         hidden=0 if td else int((~b.shown[k, top]).sum()))
        cr = cross_by_topic.get(k)
        entries.append(dict(topic=k, kind="node" if k >= n_bg else "bg",
                            cid=(cr or {}).get("cid"), backing=bk, cross=cr))
    meta = dict(run=run_dir.name, n_bg=n_bg, K=lams[0].shape[0], names=names,
                top_n=top_n, ndom=len(lams), has_cross=cross_js is not None)
    return meta, entries


def _aggregate(meta, entries):
    """Pooled counts, shares and medians over `entries`, split node vs background."""
    names, ndom = meta["names"], meta["ndom"]
    out = {"backing": {}, "cross": None}
    for g in ("node", "bg"):
        es = [e for e in entries if e["kind"] == g]
        out["backing"][g] = {}
        for m in range(ndom):
            td = sum(e["backing"][m]["thin_data"] for e in es)
            nc = sum(e["backing"][m]["no_credible"] for e in es)
            slots = sum(e["backing"][m]["slots"] for e in es)
            hid = sum(e["backing"][m]["hidden"] for e in es)
            out["backing"][g][names[m]] = dict(
                rows=len(es), rows_thin=td, rows_thin_share=_share(td, len(es)),
                rows_no_credible=nc, rows_no_credible_share=_share(nc, len(es)),
                words_hidden_share=_share(hid, slots))
    if ndom == 1:
        out["cross"] = "single domain"
    elif meta["has_cross"]:
        cross = {}
        for g in ("node", "bg"):
            rs = [e["cross"] for e in entries if e["kind"] == g and e["cross"]]
            per = {}
            for m in range(ndom):
                def cpl(r, m=m):
                    return r["coupling_all"].get(str(m), r["coupling_all"].get(m, float("nan")))
                # `thin_domains` in the cross JSON means "nothing shown" (thin or
                # no-credible): such a row has no words to pair, so it is not scored
                thin = [r for r in rs if m in r.get("thin_domains", [])]
                live = [r for r in rs if m not in r.get("thin_domains", [])]
                scorable = [r for r in live if cpl(r) is not None and not math.isnan(cpl(r))]
                # a row is flagged only in topics with 3+ scorable domains
                flaggable = [r for r in scorable if r["scorable_domains"] >= 3]
                unc = sum(1 for r in flaggable if m in r["uncoupled_rows"])
                per[names[m]] = dict(
                    rows_scorable=len(scorable), rows_flaggable=len(flaggable),
                    rows_uncoupled=unc, rows_uncoupled_share=_share(unc, len(flaggable)),
                    rows_cant_tell=len(live) - len(scorable),
                    rows_nothing_shown_not_scored=len(thin))
            cross[g] = dict(
                domains=per, topics=len(rs),
                topics_uncoupled=int(sum(bool(r["topic_uncoupled"]) for r in rs)),
                median_whole_all=_median([r["whole_all"] for r in rs]),
                median_whole_gated=_median([r["whole_gated"] for r in rs]))
        out["cross"] = cross
    return out


def _lines(title, agg, top_n):
    L = [title]
    for g in ("node", "bg"):
        for dn, v in agg["backing"][g].items():
            L.append(f"- {g} · {dn}: {v['rows_thin']}/{v['rows']} rows thin (no word "
                     f"reaches the {EGRESS_FLOOR}-token data floor, {v['rows_thin_share']:.1%})"
                     f" · {v['rows_no_credible']} rows with nothing over the corpus rate "
                     f"({v['rows_no_credible_share']:.1%}) · hidden top-{top_n} words "
                     f"(rows not thin) {v['words_hidden_share']:.1%}")
    cross = agg["cross"]
    if cross == "single domain":
        L.append("- cross-domain coupling: single domain")
    elif cross is None:
        L.append("- cross-domain coupling: not scored (no npmi_cross json; run "
                 "dag_gated_readout --npmi-cross)")
    else:
        for g, c in cross.items():
            L.append(f"- {g}: {c['topics']} topics · {c['topics_uncoupled']} uncoupled · "
                     f"median whole NPMI all {c['median_whole_all']:+.4f} / gated "
                     f"{c['median_whole_gated']:+.4f}")
            for dn, v in c["domains"].items():
                L.append(f"    {dn}: {v['rows_uncoupled']}/{v['rows_flaggable']} rows "
                         f"uncoupled · {v['rows_cant_tell']} can't tell · "
                         f"{v['rows_nothing_shown_not_scored']} nothing shown, not scored")
        L.append("- note: a row is flagged uncoupled only in topics with 3+ scorable "
                 "domains; two-domain topics are flagged as a whole (topics uncoupled). "
                 f"Pairs need a joint count >= {EGRESS_FLOOR}, so rare-word pairs read "
                 "'can't tell': the uncoupled counts are lower bounds.")
    return L


def score_run(run_dir, *, tag=None, eta=None):
    """Pooled row-meaning score; writes row_meaning[_<tag>].json and .md."""
    run_dir = Path(run_dir)
    meta, entries = _topic_table(run_dir, tag, eta)
    agg = _aggregate(meta, entries)
    out = {"run": meta["run"], "top_n": meta["top_n"], "n_bg": meta["n_bg"],
           "K": meta["K"], "domains": meta["names"], "tag": tag, **agg}
    stem = "row_meaning" + (f"_{tag}" if tag else "")
    (run_dir / f"{stem}.json").write_text(json.dumps(out, indent=1))
    L = _lines(f"# {run_dir.name} — row meaning (pooled)", agg, meta["top_n"])
    (run_dir / f"{stem}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return out


def _fmt(x):
    """A share delta in percentage points."""
    return ("n/a" if x is None or (isinstance(x, float) and math.isnan(x))
            else f"{100 * x:+.1f} pp")


def _delta_lines(label, A, B):
    L = []
    for g in ("node", "bg"):
        for dn, va in A["backing"][g].items():
            vb = B["backing"][g].get(dn)
            if vb:
                L.append(f"{label}{g} · {dn}: thin rows "
                         f"{_fmt(vb['rows_thin_share'] - va['rows_thin_share'])}"
                         f" · rows with nothing over the corpus rate "
                         f"{_fmt(vb['rows_no_credible_share'] - va['rows_no_credible_share'])}"
                         f" · hidden words "
                         f"{_fmt(vb['words_hidden_share'] - va['words_hidden_share'])}")
        ca, cb = A["cross"], B["cross"]
        if isinstance(ca, dict) and isinstance(cb, dict):
            for dn, va in ca[g]["domains"].items():
                vb = cb[g]["domains"].get(dn)
                if vb:
                    L.append(f"{label}{g} · {dn}: uncoupled rows "
                             f"{_fmt(vb['rows_uncoupled_share'] - va['rows_uncoupled_share'])}")
            L.append(f"{label}{g}: topics uncoupled "
                     f"{_fmt(_share(cb[g]['topics_uncoupled'], cb[g]['topics']) - _share(ca[g]['topics_uncoupled'], ca[g]['topics']))}"
                     f" · median whole NPMI all "
                     f"{cb[g]['median_whole_all'] - ca[g]['median_whole_all']:+.4f}")
    return L


def compare(run_a, run_b, *, tag=None):
    """Paired share deltas B − A. Node topics are restricted to the Mondo ids present
    in BOTH runs (cid from each run's cross JSON) and every share is recomputed on
    those topics; background topics are pooled. Pooled lines over each run's own node
    set are printed only as 'unpaired'."""
    (ma, ea), (mb, eb) = (_topic_table(r, tag) for r in (run_a, run_b))
    L = [f"# row meaning, B − A (percentage points): {Path(run_a).name} (A) vs "
         f"{Path(run_b).name} (B)"]
    ca = {e["cid"]: e for e in ea if e["kind"] == "node" and e["cid"] is not None}
    cb = {e["cid"]: e for e in eb if e["kind"] == "node" and e["cid"] is not None}
    shared = sorted(set(ca) & set(cb))
    bga = [e for e in ea if e["kind"] == "bg"]
    bgb = [e for e in eb if e["kind"] == "bg"]
    if shared:
        L.append(f"node topics paired by Mondo id: {len(shared)} shared "
                 f"(A has {len(ca)}, B has {len(cb)})")
        A = _aggregate(ma, [ca[c] for c in shared] + bga)
        B = _aggregate(mb, [cb[c] for c in shared] + bgb)
        L += _delta_lines("", A, B)
        d = [cb[c]["cross"]["whole_all"] - ca[c]["cross"]["whole_all"] for c in shared
             if ca[c]["cross"] and cb[c]["cross"]
             and not math.isnan(ca[c]["cross"]["whole_all"])
             and not math.isnan(cb[c]["cross"]["whole_all"])]
        if d:
            L.append(f"shared node topics: median whole NPMI B−A {np.median(d):+.4f} · "
                     f"B better on {_fmt(sum(x > 0 for x in d) / len(d))}")
    else:
        L.append("node pairing unavailable (no Mondo ids shared: both runs need an "
                 "npmi_cross json with cid, and an overlapping node set)")
    L.append("unpaired (each run's own node set; not comparable across node sets):")
    L += _delta_lines("  unpaired · ", _aggregate(ma, ea), _aggregate(mb, eb))
    print("\n".join(L))
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="row_meaning.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("run_dir")
    s.add_argument("--tag", default=None)
    s.add_argument("--eta", default=None,
                   help="comma-separated per-domain eta (override for runs that "
                        "predate the saved prior)")
    c = sub.add_parser("compare")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.cmd == "score":
        score_run(a.run_dir, tag=a.tag,
                  eta=[float(x) for x in a.eta.split(",")] if a.eta else None)
    else:
        compare(a.run_a, a.run_b, tag=a.tag)
    sys.exit(0)
