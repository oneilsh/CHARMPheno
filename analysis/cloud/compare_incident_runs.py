"""Exp 0152: per-node new-diagnosis AUC of two runs (and an optional raw-code arm),
matched by MONDO ID — the two fits number their nodes differently, so nodes are
joined through each run's `readout_dag.json` int2cid. Pooled numbers only.

    python3 analysis/cloud/compare_incident_runs.py \\
        <runA> <prevalence json A> <runB> <prevalence json B> [<raw json, in runA>] \\
        [--by-category <ribbon tsv>]

Reports, on the nodes present in every arm (>= 20 incident positives each): macro
incident AUC per arm, the paired median B − A and raw − B, wins, and the same by
incident-positive band.

`--by-category` (exp 0190) repeats the paired comparison within groups of nodes
named by a label-set TSV's `category` column (the DisMech ribbon's: Mendelian,
Complex, Genetic, ...). Mendelian and Genetic pool into one group, because a gene
token can only help a disease with a genetic cause; every other category pools into
the second. Still pooled: counts of nodes and summary AUCs per group.

`--only <label-set tsv>` (exp 0198) keeps only the nodes the TSV lists: a node-subset
readout also scores the set's ancestors, which would otherwise dominate the median."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def by_cid(run, js_name, arm):
    rd = json.loads((Path(run) / "readout_dag.json").read_text())
    i2c = {int(k): int(v) for k, v in rd["int2cid"].items()}
    names = rd.get("name_by_id", {})
    pn = json.loads((Path(run) / js_name).read_text())[arm]["per_node"]
    out = {}
    for k, v in pn.items():
        c = i2c.get(int(k))
        if c is not None and c >= 0:
            out[c] = dict(v, name=names.get(str(c), str(c)))
    return out


def compare(A, B, R=None):
    keys = sorted(set(A) & set(B) & (set(R) if R is not None else set(A)))
    if not keys:
        return {"n": 0}
    a = np.array([A[k]["auc_incident"] for k in keys])
    b = np.array([B[k]["auc_incident"] for k in keys])
    out = {"n": len(keys), "A": float(a.mean()), "B": float(b.mean()),
           "B_minus_A_median": float(np.median(b - a)), "B_wins": int((b > a).sum())}
    if R is not None:
        r = np.array([R[k]["auc_incident"] for k in keys])
        out.update(R=float(r.mean()), R_minus_B_median=float(np.median(r - b)),
                   B_beats_R=int((b > r).sum()))
    bands = {}
    npos = np.array([A[k]["n_pos_incident"] for k in keys])
    for lo, hi in ((20, 50), (50, 100), (100, 300), (300, 1000), (1000, 10 ** 9)):
        sel = (npos >= lo) & (npos < hi)
        if sel.sum() >= 5:
            row = {"n": int(sel.sum()), "A": float(a[sel].mean()),
                   "B": float(b[sel].mean()),
                   "B_minus_A_median": float(np.median((b - a)[sel]))}
            if R is not None:
                row["R"] = float(r[sel].mean())
            bands[f"{lo}-{hi if hi < 10 ** 9 else 'inf'}"] = row
    out["bands"] = bands
    return out


GENETIC_CATEGORIES = ("Mendelian", "Genetic")


def load_categories(tsv) -> dict:
    """{Mondo integer id: category} from a label-set TSV (`mondo_id` as MONDO:%07d,
    `category`; `#` lines are header comments). Matches `by_cid`'s keys, which are
    the numeric part of the Mondo id (`charmpheno.mondo.native_dag.mondo_cid`)."""
    import csv
    with open(tsv) as fh:
        rows = csv.DictReader((ln for ln in fh if not ln.startswith("#")), delimiter="\t")
        return {int(r["mondo_id"].split(":")[1]): (r.get("category") or "").strip()
                for r in rows if r.get("mondo_id", "").startswith("MONDO:")}


def category_groups(cats: dict) -> dict:
    """{group label: set of Mondo integer ids}: genetic causes vs everything else."""
    gen = {c for c, cat in cats.items() if cat in GENETIC_CATEGORIES}
    return {"Mendelian or Genetic": gen, "every other category": set(cats) - gen}


def main(argv):
    argv = list(argv)
    cats = None
    if "--by-category" in argv:
        i = argv.index("--by-category")
        cats = load_categories(argv[i + 1])
        del argv[i:i + 2]
    only = None
    if "--only" in argv:
        i = argv.index("--only")
        only = set(load_categories(argv[i + 1]))
        del argv[i:i + 2]
    runA, jsA, runB, jsB = argv[1:5]
    raw = argv[5] if len(argv) > 5 else None
    for arm in ("history_stacked", "history_flat"):
        A, B = by_cid(runA, jsA, arm), by_cid(runB, jsB, arm)
        R = by_cid(runA, raw, arm) if raw else None
        if only is not None:
            # The set's own nodes: a node-subset readout also scores the subset's
            # readout ancestors (the stacked product needs their heads), which
            # are not members unless the set lists them (exp 0198).
            A = {k: v for k, v in A.items() if k in only}
            B = {k: v for k, v in B.items() if k in only}
            R = {k: v for k, v in R.items() if k in only} if R is not None else None
        c = compare(A, B, R)
        print(f"## {arm} — {c['n']} nodes shared")
        if not c["n"]:
            continue
        line = (f"A {c['A']:.4f} · B {c['B']:.4f} · median B−A {c['B_minus_A_median']:+.4f}"
                f" · B wins {c['B_wins']}/{c['n']}")
        if R is not None:
            line += (f" · raw {c['R']:.4f} · median raw−B {c['R_minus_B_median']:+.4f}"
                     f" · B beats raw {c['B_beats_R']}/{c['n']}")
        print(line)
        print("| incident positives (A) | nodes | A | B | median B−A | raw |")
        print("|---|--:|--:|--:|--:|--:|")
        for band, r in c["bands"].items():
            print(f"| {band} | {r['n']} | {r['A']:.3f} | {r['B']:.3f} | "
                  f"{r['B_minus_A_median']:+.3f} | {r.get('R', float('nan')):.3f} |")
        print()
        if cats is not None:
            for label, ids in category_groups(cats).items():
                g = compare({k: v for k, v in A.items() if k in ids},
                            {k: v for k, v in B.items() if k in ids})
                if not g["n"]:
                    print(f"### {arm} · {label}: no shared nodes")
                    continue
                print(f"### {arm} · {label}: {g['n']} nodes · A {g['A']:.4f} · "
                      f"B {g['B']:.4f} · median B−A {g['B_minus_A_median']:+.4f} · "
                      f"B wins {g['B_wins']}/{g['n']}")
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
