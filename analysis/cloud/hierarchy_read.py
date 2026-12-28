"""The hierarchy read (exp 0198 follow-on): per-node new-diagnosis AUC up and down the
Mondo hierarchy, and how a node's stacked score depends on its ancestors' heads.
Pooled: counts of nodes and summary AUCs per band; a band under MIN_BAND nodes is not
shown.

Inputs, per run: `readout_dag.json` (readout ids, parents, Mondo ids), `label_dag.json`
(the fitted node set) and a prevalence file with per-node incident AUCs for the
`history_stacked` and `history_flat` arms (`prevalence_check.node_aucs_from_metrics`:
nodes at or over the floor only), plus the evaluation set's label-set TSV.

Why each part:

1. **By depth and by height.** Depth is the readout DAG's shortest path from the root
   (Mondo's generality); height is the fitted DAG's longest path down to a kept leaf
   (how much fitted structure sits below a node). Each band reports the stacked AUC,
   the flat AUC (the node's own head) and their gap, the lift stacking gives.
2. **The ancestors' heads, run A vs run B.** The stacked score is the product of a
   node's head and its ancestors' heads, `P_stack(c) = prod_{a in closure(c)}
   sigma(z_a)`. If a node's own head does not change between two runs but its stacked
   AUC does, the change sits in its ancestors. This part pairs the two runs on the
   nodes that are proper ancestors of a scored set member (members and non-members
   apart), and correlates each member's stacked change with the mean flat change of
   its scored proper ancestors.
3. **Parent-child pairs.** For each set member and each direct readout parent with
   results: child AUC minus parent AUC, stacked and flat. A child's target is a subset
   of its parent's, so the gap reads how much harder the more specific question is.

    python3 analysis/cloud/hierarchy_read.py <runA> <runB> <set tsv>
        [--prevalence FILE]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("history_stacked", "history_flat")
MIN_BAND = 5
DEPTH_BANDS = ((None, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, None))
HEIGHT_BANDS = ((0, 0), (1, 1), (2, 2), (3, None))


class Run:
    """One run's readout DAG and per-node incident AUCs, keyed by Mondo integer id."""

    def __init__(self, run: Path, prevalence: str):
        rd = json.loads((run / "readout_dag.json").read_text())
        self.name = run.name
        i2c = {int(k): int(v) for k, v in rd["int2cid"].items()}
        self.parents = {}
        for k, ps in rd["parent_int"].items():
            c = i2c.get(int(k))
            if c is not None and c >= 0:
                self.parents[c] = [i2c[int(p)] for p in ps
                                   if i2c.get(int(p)) is not None and i2c[int(p)] >= 0]
        self.depth = min_depths(self.parents)
        prev = json.loads((run / prevalence).read_text())
        self.auc = {}
        for arm in ARMS:
            per = prev[arm]["per_node"]
            self.auc[arm] = {i2c[int(k)]: float(v["auc_incident"]) for k, v in per.items()
                             if i2c.get(int(k)) is not None and i2c[int(k)] >= 0}
        ns = json.loads((run / "label_dag.json").read_text())["node_set"]
        self.height = fitted_heights(ns)

    def scored(self) -> set:
        return set(self.auc[ARMS[0]]) & set(self.auc[ARMS[1]])


def cid(curie: str) -> int:
    return int(str(curie).split(":", 1)[1])


def min_depths(parents: dict) -> dict:
    """Shortest path from the readout root, as `readout_dag._depths` counts it. The
    root (Mondo id -1) is dropped from `parents`, so a node left with no parent is a
    child of the root: depth 1."""
    memo = {}

    def d(c, stack=()):
        if c in memo:
            return memo[c]
        ps = [p for p in parents.get(c, []) if p not in stack]
        memo[c] = 1 if not ps else 1 + min(d(p, stack + (c,)) for p in ps)
        return memo[c]
    for c in parents:
        d(c)
    return memo


def fitted_heights(node_set: dict) -> dict:
    """{Mondo int id: longest path down to a kept leaf} over the fitted DAG."""
    kids = {}
    for n, ps in node_set["parents"]:
        for p in ps:
            kids.setdefault(str(p), []).append(str(n))
    memo = {}

    def h(n):
        if n not in memo:
            memo[n] = 0 if n not in kids else 1 + max(h(k) for k in kids[n])
        return memo[n]
    return {cid(n): h(str(n)) for n in node_set["nodes"]}


def proper_ancestors(c: int, parents: dict) -> set:
    out, stack = set(), list(parents.get(c, []))
    while stack:
        p = stack.pop()
        if p not in out:
            out.add(p)
            stack.extend(parents.get(p, []))
    return out


def in_band(x, band) -> bool:
    lo, hi = band
    return x is not None and (lo is None or x >= lo) and (hi is None or x <= hi)


def band_name(band) -> str:
    lo, hi = band
    return f"<= {hi}" if lo is None else (f">= {lo}" if hi is None else
                                          (str(lo) if lo == hi else f"{lo}-{hi}"))


def spearman(x, y) -> float:
    """Spearman's rank correlation (average ranks for ties); nan under 3 points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return float("nan")

    def ranks(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for u in np.unique(v):
            sel = v == u
            r[sel] = r[sel].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def by_band_lines(run: Run, members: set, key: str) -> list[str]:
    """Part 1 for one run: members by depth or height band."""
    values, bands = ((run.depth, DEPTH_BANDS) if key == "depth"
                     else (run.height, HEIGHT_BANDS))
    st, fl = run.auc[ARMS[0]], run.auc[ARMS[1]]
    pool = [c for c in members & run.scored()]
    lines = [f"| {key} | nodes | stacked | flat | median stacked − flat |",
             "|---|--:|--:|--:|--:|"]
    for band in bands:
        sel = [c for c in pool if in_band(values.get(c), band)]
        if len(sel) < MIN_BAND:
            lines.append(f"| {band_name(band)} | {len(sel)} | | | |")
            continue
        s = np.array([st[c] for c in sel])
        f = np.array([fl[c] for c in sel])
        lines.append(f"| {band_name(band)} | {len(sel)} | {s.mean():.3f} | {f.mean():.3f} | "
                     f"{np.median(s - f):+.3f} |")
    return lines


def paired(A: Run, B: Run, nodes, arm: str) -> dict:
    keys = sorted(set(nodes) & set(A.auc[arm]) & set(B.auc[arm]))
    if not keys:
        return {"n": 0}
    a = np.array([A.auc[arm][k] for k in keys])
    b = np.array([B.auc[arm][k] for k in keys])
    return {"n": len(keys), "A": float(a.mean()), "B": float(b.mean()),
            "median": float(np.median(b - a)), "wins": int((b > a).sum())}


def paired_line(label: str, p: dict) -> str:
    if p["n"] < MIN_BAND:
        return f"- {label}: {p['n']} nodes (under {MIN_BAND}, not shown)"
    return (f"- {label}: {p['n']} nodes · A {p['A']:.4f} · B {p['B']:.4f} · "
            f"median B−A {p['median']:+.4f} · B wins {p['wins']}/{p['n']}")


def ancestor_lines(A: Run, B: Run, members: set) -> list[str]:
    """Part 2: the scored proper ancestors of the scored set members, A vs B."""
    both = A.scored() & B.scored()
    scored_members = members & both
    anc = set()
    for c in scored_members:
        anc |= proper_ancestors(c, B.parents) & both
    groups = (("set members", scored_members),
              ("ancestors that are set members", anc & members),
              ("ancestors that are not set members", anc - members))
    lines = []
    for arm in ARMS:
        for label, nodes in groups:
            lines.append(paired_line(f"{arm} · {label}", paired(A, B, nodes, arm)))
    # Each member's stacked change against the mean flat change of its scored proper
    # ancestors: a positive correlation says members lose where their ancestors do.
    xs, ys = [], []
    st, fl = ARMS
    for c in sorted(scored_members):
        ancs = proper_ancestors(c, B.parents) & both
        ancs = [a for a in ancs if a in A.auc[fl] and a in B.auc[fl]]
        if not ancs:
            continue
        xs.append(np.mean([B.auc[fl][a] - A.auc[fl][a] for a in ancs]))
        ys.append(B.auc[st][c] - A.auc[st][c])
    if len(xs) >= MIN_BAND:
        lines.append(f"- member stacked change vs mean flat change of its scored "
                     f"ancestors: Spearman {spearman(xs, ys):+.3f} over {len(xs)} members; "
                     f"median ancestor flat change {np.median(xs):+.4f}")
    return lines


def pair_lines(run: Run, members: set) -> list[str]:
    """Part 3 for one run: member vs each direct parent with results."""
    sc = run.scored()
    out = []
    for arm in ARMS:
        gaps, depths = [], []
        for c in sorted(members & sc):
            for p in run.parents.get(c, []):
                if p in sc:
                    gaps.append(run.auc[arm][c] - run.auc[arm][p])
                    depths.append(run.depth.get(c))
        if len(gaps) < MIN_BAND:
            out.append(f"- {arm}: {len(gaps)} pairs (under {MIN_BAND}, not shown)")
            continue
        g = np.array(gaps)
        out.append(f"- {arm}: {len(g)} child-parent pairs · median child − parent "
                   f"{np.median(g):+.4f} · child higher in {int((g > 0).sum())}/{len(g)}")
        for band in DEPTH_BANDS:
            sel = [x for x, d in zip(gaps, depths) if in_band(d, band)]
            if len(sel) >= MIN_BAND:
                out.append(f"    child depth {band_name(band)}: {len(sel)} pairs · median "
                           f"{np.median(sel):+.4f}")
    return out


def read_members(tsv) -> set:
    with open(tsv) as fh:
        lines = [ln for ln in fh if not ln.startswith("#")]
    head = lines[0].rstrip("\n").split("\t")
    i = head.index("mondo_id")
    return {cid(ln.rstrip("\n").split("\t")[i]) for ln in lines[1:] if ln.strip()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("run_a", type=Path)
    p.add_argument("run_b", type=Path)
    p.add_argument("set_tsv")
    p.add_argument("--prevalence", default="prevalence_check_stacked_nodes_rare.json")
    a = p.parse_args(argv)
    A, B = Run(a.run_a, a.prevalence), Run(a.run_b, a.prevalence)
    members = read_members(a.set_tsv)
    print(f"# Hierarchy read: {A.name} (A) vs {B.name} (B), {a.prevalence}. "
          f"Pooled; bands under {MIN_BAND} nodes not shown.")
    for run in (A, B):
        for key in ("depth", "height"):
            print(f"\n## {run.name}: set members by {key}")
            print("\n".join(by_band_lines(run, members, key)))
    print("\n## Ancestors' heads, A vs B")
    print("\n".join(ancestor_lines(A, B, members)))
    for run in (A, B):
        print(f"\n## {run.name}: child-parent pairs (child a set member)")
        print("\n".join(pair_lines(run, members)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
