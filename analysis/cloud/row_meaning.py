"""Row meaning: does each topic-word row of a multi-domain fit mean something?

Two checks, pooled into one score per run (spec
docs/superpowers/specs/2026-12-22-domain-row-meaning-design.md):
  * data backing: `spark_vi.eval.topic.credible.credible_words` says which words of a
    row the data supports; a row with none is thin, and a top-10 slot holding an
    unbacked word is a hidden word.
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


def score_run(run_dir, *, tag=None, eta=None):
    """Pooled row-meaning score; writes row_meaning[_<tag>].json and .md."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    lams = _lams(run_dir)
    n_bg = int(manifest["n_bg"])
    names = manifest.get("domain_names") or [f"dom{i}" for i in range(len(lams))]
    eta = list(eta) if eta is not None else eta_of(manifest)
    backs = credible_words({m: x for m, x in enumerate(lams)}, eta,
                           min_data=float(EGRESS_FLOOR))
    K = lams[0].shape[0]
    groups = {"node": [k for k in range(K) if k >= n_bg],
              "bg": [k for k in range(K) if k < n_bg]}
    cj = run_dir / (("npmi_cross_" + tag if tag else "npmi_cross") + ".json")
    cross_js = json.loads(cj.read_text()) if cj.exists() else None
    top_n = int((cross_js or {}).get("top_n", TOP_N))
    out = {"run": run_dir.name, "top_n": top_n, "n_bg": n_bg, "K": K, "domains": names[:len(lams)],
           "tag": tag, "backing": {}, "cross": None}
    for g, ks in groups.items():
        out["backing"][g] = {}
        for m, (lam, b) in enumerate(zip(lams, backs)):
            thin = int(sum(bool(b.thin[k]) for k in ks))
            slots = hidden = 0
            for k in ks:
                if b.thin[k]:
                    continue        # thin rows are reported as thin, not scored here
                top = np.argsort(-lam[k], kind="stable")[:top_n]
                slots += len(top)
                hidden += int((~b.shown[k, top]).sum())
            out["backing"][g][names[m] if m < len(names) else str(m)] = dict(
                rows=len(ks), rows_thin=thin, rows_thin_share=_share(thin, len(ks)),
                words_hidden_share=_share(hidden, slots))
    if len(lams) == 1:
        out["cross"] = "single domain"
    elif cross_js is not None:
        rows = cross_js["rows"]
        cross = {}
        for g in ("node", "bg"):
            rs = [r for r in rows if r["kind"] == g]
            per = {}
            for m in range(len(lams)):
                def cpl(r, m=m):
                    return r["coupling_all"].get(str(m), r["coupling_all"].get(m, float("nan")))
                thin = [r for r in rs if m in r.get("thin_domains", [])]
                live = [r for r in rs if m not in r.get("thin_domains", [])]
                scorable = [r for r in live if cpl(r) is not None and not math.isnan(cpl(r))]
                # a row is flagged only in topics with 3+ scorable domains
                flaggable = [r for r in scorable if r["scorable_domains"] >= 3]
                unc = sum(1 for r in flaggable if m in r["uncoupled_rows"])
                per[names[m] if m < len(names) else str(m)] = dict(
                    rows_scorable=len(scorable), rows_flaggable=len(flaggable),
                    rows_uncoupled=unc,
                    rows_uncoupled_share=_share(unc, len(flaggable)),
                    rows_cant_tell=len(live) - len(scorable),
                    rows_thin_not_scored=len(thin))
            cross[g] = dict(
                domains=per, topics=len(rs),
                topics_uncoupled=int(sum(bool(r["topic_uncoupled"]) for r in rs)),
                median_whole_all=_median([r["whole_all"] for r in rs]),
                median_whole_gated=_median([r["whole_gated"] for r in rs]))
        out["cross"] = cross
    stem = "row_meaning" + (f"_{tag}" if tag else "")
    (run_dir / f"{stem}.json").write_text(json.dumps(out, indent=1))
    L = [f"# {run_dir.name} — row meaning (pooled)"]
    for g in ("node", "bg"):
        for dn, v in out["backing"][g].items():
            L.append(f"- {g} · {dn}: {v['rows_thin']}/{v['rows']} rows thin "
                     f"({v['rows_thin_share']:.1%}) · hidden top-{top_n} words (non-thin rows) "
                     f"{v['words_hidden_share']:.1%}")
    if out["cross"] == "single domain":
        L.append("- cross-domain coupling: single domain")
    elif out["cross"] is None:
        L.append("- cross-domain coupling: not scored (no npmi_cross json; run "
                 "dag_gated_readout --npmi-cross)")
    else:
        for g, c in out["cross"].items():
            L.append(f"- {g}: {c['topics']} topics · {c['topics_uncoupled']} uncoupled · "
                     f"median whole NPMI all {c['median_whole_all']:+.4f} / gated "
                     f"{c['median_whole_gated']:+.4f}")
            for dn, v in c["domains"].items():
                L.append(f"    {dn}: {v['rows_uncoupled']}/{v['rows_flaggable']} rows "
                         f"uncoupled · {v['rows_cant_tell']} can't tell · "
                         f"{v['rows_thin_not_scored']} thin, not scored")
    if isinstance(out["cross"], dict):
        L.append("- note: a row is flagged uncoupled only in topics with 3+ scorable "
                 "domains; two-domain topics are flagged as a whole (topics uncoupled).")
    (run_dir / f"{stem}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return out


def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.1%}"


def compare(run_a, run_b, *, tag=None):
    """Paired share deltas B − A. Background and domain shares are pooled; node topics
    are paired by Mondo id (readout_dag.json int2cid) for the median whole-NPMI delta."""
    A, B = (score_run(r, tag=tag) for r in (run_a, run_b))
    L = [f"# row meaning, B − A: {Path(run_a).name} (A) vs {Path(run_b).name} (B)"]
    for g in ("node", "bg"):
        for dn, va in A["backing"][g].items():
            vb = B["backing"][g].get(dn)
            if vb:
                L.append(f"{g} · {dn}: thin rows {_fmt(vb['rows_thin_share'] - va['rows_thin_share'])}"
                         f" · hidden words {_fmt(vb['words_hidden_share'] - va['words_hidden_share'])}")
        ca, cb = A["cross"], B["cross"]
        if isinstance(ca, dict) and isinstance(cb, dict):
            for dn, va in ca[g]["domains"].items():
                vb = cb[g]["domains"].get(dn)
                if vb:
                    L.append(f"{g} · {dn}: uncoupled rows "
                             f"{_fmt(vb['rows_uncoupled_share'] - va['rows_uncoupled_share'])}")
            L.append(f"{g}: topics uncoupled "
                     f"{_fmt(_share(cb[g]['topics_uncoupled'], cb[g]['topics']) - _share(ca[g]['topics_uncoupled'], ca[g]['topics']))}"
                     f" · median whole NPMI all "
                     f"{cb[g]['median_whole_all'] - ca[g]['median_whole_all']:+.4f}")
    try:
        def by_cid(run):
            rd = json.loads((Path(run) / "readout_dag.json").read_text())
            i2c = {int(k): int(v) for k, v in rd["int2cid"].items()}
            rows = json.loads((Path(run) / (("npmi_cross_" + tag if tag else "npmi_cross")
                                            + ".json")).read_text())["rows"]
            return {i2c[r["node"]]: r["whole_all"] for r in rows
                    if r["kind"] == "node" and r["node"] is not None and r["node"] in i2c}
        a, b = by_cid(run_a), by_cid(run_b)
        d = [b[c] - a[c] for c in a if c in b
             and not math.isnan(a[c]) and not math.isnan(b[c])]
        if d:
            L.append(f"node topics paired by Mondo id: median whole NPMI B−A "
                     f"{np.median(d):+.4f} · B better on {_fmt(sum(x > 0 for x in d) / len(d))}")
    except (FileNotFoundError, KeyError) as e:
        L.append(f"node pairing unavailable ({type(e).__name__}: {e})")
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
