"""Phases, paired statistics and verdicts of the realistic gate-schedule simulator.

What this runs
--------------
The phased comparison of
[the spec](../../docs/superpowers/specs/2026-12-26-realistic-gate-schedule-simulator-design.md)
("Comparisons (phased)", "Pass rule", and call 3, which is the binding verdict rule),
recorded in experiment 0195:

- **Phase 1:** background timing {start, after_leaves, last} x the `balanced` seed,
  global clock, on the default world. Baseline `start+balanced`.
- **Phase 2:** seed rule {balanced, subtree, intersection} x the timings still in
  contention after phase 1 (`in_contention`, at most two). Baseline: `balanced` at the
  same timing. Phase 1's balanced fits are reused (same path).
- **Phase 3:** one axis at a time around the default world (multi-label rate, warm,
  shared-layer share). Each setting runs its own baseline (`start+balanced`) and the
  phase-2 leaders (`phase2_leaders`, at most two), 3 seeds.
- **Phase bgseed** (exp 0196): `start+balanced` against `start+balanced+bgcorpus`
  (the background seeded at iteration 0 with the corpus word counts, `fit.py`'s
  `bg_seed="corpus"`) on the default world (warm 4, 5 seeds), warm 1 (3 seeds) and
  multi-label 0.30 (3 seeds), reusing exp 0195's baselines, same verdict rule.

A variant is named `<timing>+<rule>`, with `+bgcorpus` appended for the corpus
background seed (`parse_variant`, `vkey`). A corpus task stores `bg_seed: "corpus"`;
a task without the key is `bg_seed: "random"` (every exp 0195 record), and
`check_record` reads the two as different tasks.

Every fit runs in its own worker process (`ProcessPoolExecutor`, spawn context; the
engine's `LocalRunner(processes=0)` does not fork on macOS, so parallelism is across
fits). A worker builds its world itself (deterministic from the seed and the setting,
about 7 s) and caches it for the next fit of the same world. One fit's record (scores,
settings, wall times) is written as JSON to
`<runs>/<world setting>/warm<w>/<variant>/seed<k>.json` (gitignored); a record
already on disk is reused, so a phase can resume, and phase 2 reads phase 1's
balanced fits from the same paths.

Records and the world they were made in
---------------------------------------
Every record stores its task (`check_record`), the stamp of its world (threshold,
kept-node count, V and `world.world_fingerprint`; `check_world`) and the git HEADs of
CHARMPheno and of the spark-vi on the path (`code_heads`, for the record only, never
checked). Before a record is reused, re-scored or tabled, its world is rebuilt from
the current `world.py` and must match the stamp; otherwise `RecordMismatch`. Records
made before fingerprints existed carry only threshold, kept count and V: those are
checked weakly, on those three, and the run says so; `--stamp` adds the fingerprint
to such a record after checking that re-scoring its saved fit reproduces every stored
score.

The support threshold (spec call 7) is fixed per world setting: the threshold
`build_world` chooses at seed 0 is passed to every seed of that setting, so all seeds
of a setting prune with one rule (`thresholds.json` in the runs directory).

The verdict rule (spec call 3)
------------------------------
Per seed, the paired difference d = variant - baseline (the seeds share the corpus and
the minibatch draws). Over seeds, mean and sample sd (ddof 1) of d (`paired`). A
variant **wins** if

- leak improves (mean d < -2 sd) and shared-layer capture does not worsen by more than
  1 sd (mean d >= -1 sd), or capture improves (mean d > 2 sd) and leak does not worsen
  by more than 1 sd (mean d <= 1 sd);
- and leaf specific capture does not fall by more than 1 sd (mean d >= -1 sd);
- and starved blocks do not rise (mean d <= 0).

`leak` is the share of background tokens attributed to node blocks over the
documents whose gate holds a node block (an agent ruling, SDD ledger Ruling 8, for the
maintainer to check; `leak_all` is recorded beside it). "Starved blocks" counts the union of the score's `starved_nodes`
(data mass < 1) and `flat_nodes` (the production flat-block rule): the spec's
"Starved blocks" score names both. No multiplicity correction beyond the 2-sd bar and
the conditions on the other scores: a ranking device, not a hypothesis test. Every
pass-rule score must be finite for every seed of both variants; `verdict` raises
rather than compare fewer seeds.

A node's **own documents** ("own docs" in the tables) are the documents whose
frontier holds the node. The "own docs" / "no own docs" capture columns split the
interior nodes by whether they have any.

Running
-------
From the CHARMPheno root. The fits need spark-vi PR #30's gate-schedule options
(`fit.py`), so `SPARK_VI_CLONE` is a clone of github.com/oneilsh/spark-vi checked out
at branch `claude/gate-schedule-options` (the vendored `spark-vi/` lacks them until PR
#30 is merged and vendored):

    export PYTHONPATH=.:$SPARK_VI_CLONE:charmpheno
    .venv/bin/python -m analysis.sim.run --phase 1 --out docs/experiments/<exp>.md
    .venv/bin/python -m analysis.sim.run --phase bgseed --out docs/experiments/0196-background-corpus-seed.md

- `--out <doc>` appends the phase's tables to the doc, and refuses if the doc already
  holds that phase's heading (a rerun would duplicate them); `--force` appends anyway.
- `--tables-only` prints a phase's tables to stdout from the records on disk, fitting
  nothing (it still rebuilds each world to check the records' stamps, a few minutes).
  Exp 0195's supplementary tables are
  `--phase 3 --variants after_leaves+balanced start+subtree --tables-only`.
- `--rescore` re-scores the phase's saved fits with the current `score.py` and appends
  the tables again, marked rescored.
- `--stamp` re-scores the phase's saved fits and, only where every score reproduces,
  writes the world fingerprint into the record; it changes no score.

Depends on numpy, pandas (spikiness check only) and the other `analysis.sim` modules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

# Score keys, in one place (the names `analysis.sim.score.score` returns).
KEYS = {
    "leak": "leak",
    "leak_all": "leak_all",
    "capture": "shared_capture",
    "capture_single": "shared_capture_single_child",
    "capture_multi": "shared_capture_multi_child",
    "capture_own": "shared_capture_own",
    "capture_no_own": "shared_capture_no_own",
    "capture_leaf_landing": "shared_capture_leaf_landing",
    "shared_to_bg": "shared_to_bg",
    "shared_to_desc": "shared_to_desc",
    "leaf": "spec_capture_leaf",
    "spec_interior": "spec_capture_interior",
    "soft_split": "soft_split",
    "partial_to_bg": "partial_to_bg",
    "js": "js_mean",
    "starved": "starved",
    "flat": "flat",
    "starved_nodes": "starved_nodes",
    "flat_nodes": "flat_nodes",
    "n_blocks": "n_blocks",
    "n_interior_single": "n_interior_single_child",
    "n_interior_multi": "n_interior_multi_child",
    "n_interior_no_own": "n_interior_no_own",
}

TIMING_ORDER = ("start", "after_leaves", "last")          # simplest first
RULE_ORDER = ("balanced", "subtree", "intersection")      # simplest first
BASE_TIMING, BASE_RULE = "start", "balanced"
WIN_SD, GUARD_SD = 2.0, 1.0
CAP = 2

DEFAULT_WORLD = dict(n_docs=30000, target_nodes=(200, 400), shared_share=0.30,
                     multilabel_rate=0.15, unlabelled_share=0.5)
DEFAULT_WARM = 4
# phase 3: (label, world setting name, world overrides, warm)
PHASE3_SETTINGS = (
    ("multilabel 0", "ml0", {"multilabel_rate": 0.0}, DEFAULT_WARM),
    ("multilabel 0.30", "ml30", {"multilabel_rate": 0.30}, DEFAULT_WARM),
    ("warm 1", "default", {}, 1),
    ("warm 2", "default", {}, 2),
    ("shared share 0.15", "sh15", {"shared_share": 0.15}, DEFAULT_WARM),
    ("shared share 0.45", "sh45", {"shared_share": 0.45}, DEFAULT_WARM),
)
RUNS = Path("data/runs/sim")
PHASE_TITLES = {"1": "## Phase 1 results: background timing × balanced",
                "2": "## Phase 2 results: seed rule × timings in contention",
                "3": "## Phase 3 results: robustness, one axis at a time",
                "bgseed": "## Background corpus seed results"}
# phase bgseed (exp 0196): (label, world setting name, world overrides, warm, seeds)
BGSEED_SETTINGS = (
    ("default", "default", {}, DEFAULT_WARM, 5),
    ("warm 1", "default", {}, 1, 3),
    ("multilabel 0.30", "ml30", {"multilabel_rate": 0.30}, DEFAULT_WARM, 3),
)
BGSEED_VARIANTS = ("start+balanced", "start+balanced+bgcorpus")
BG_SUFFIX = {"random": "", "corpus": "+bgcorpus"}
# the registered world settings: name -> overrides of DEFAULT_WORLD
WORLD_SETTINGS = {"default": {}, **{w: over for _, w, over, _ in PHASE3_SETTINGS}}


def vkey(timing: str, rule: str, bg_seed: str = "random") -> str:
    """A variant's name: `<timing>+<rule>`, plus `+bgcorpus` for the corpus
    background seed."""
    return f"{timing}+{rule}{BG_SUFFIX[bg_seed]}"


def parse_variant(variant: str) -> tuple:
    """`(timing, rule, bg_seed)` from a variant name (`vkey`'s inverse)."""
    parts = variant.split("+")
    if len(parts) == 2:
        return parts[0], parts[1], "random"
    if len(parts) == 3 and parts[2] == "bgcorpus":
        return parts[0], parts[1], "corpus"
    raise ValueError(f"variant must be <timing>+<rule>[+bgcorpus], got {variant!r}")


def task_key(t: dict) -> str:
    """The variant name of a task (or a record's stored task)."""
    return vkey(t["timing"], t["rule"], t.get("bg_seed", "random"))


# --------------------------------------------------------------------------------
# Paired statistics and verdicts
# --------------------------------------------------------------------------------

def starved_count(s: dict) -> int:
    """Blocks starved or flat in one fit (the union of the two node lists)."""
    return len(set(s[KEYS["starved_nodes"]]) | set(s[KEYS["flat_nodes"]]))


def _value(s: dict, metric):
    if callable(metric):
        return float(metric(s))
    v = s
    for part in str(metric).split("."):
        v = v.get(part, float("nan")) if isinstance(v, dict) else float("nan")
    return float(v) if v is not None else float("nan")


def paired(results: dict, baseline_key: str, variant_key: str, metric):
    """Mean and sample sd (ddof 1) over seeds of the per-seed difference
    variant - baseline, and the number of seeds used: those present in both with a
    finite value of `metric` (a score key, a dotted path, or a callable on the score
    dict). sd is NaN for fewer than two seeds."""
    b, v = results[baseline_key], results[variant_key]
    d = []
    for s in sorted(set(b) & set(v)):
        x, y = _value(v[s], metric), _value(b[s], metric)
        if math.isfinite(x) and math.isfinite(y):
            d.append(x - y)
    n = len(d)
    if n == 0:
        return float("nan"), float("nan"), 0
    d = np.asarray(d)
    return float(d.mean()), float(d.std(ddof=1)) if n > 1 else float("nan"), n


@dataclass
class Verdict:
    """One variant against its baseline (spec call 3). `improved`: the scores that
    improved by more than 2 paired sd ("leak", "capture"); `reasons`: why it does
    not win (empty for a win); `diffs`: {score: (mean, sd, n)} of the paired
    differences used; `z`: the larger improvement in paired sds among the improved
    scores (0 if none), used to rank winners."""
    win: bool
    improved: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    diffs: dict = field(default_factory=dict)
    z: float = 0.0


ZERO_TOL = 1e-12          # a zero-sd bar: the mean must exceed this in absolute value


def _beyond(x, k, sd):
    """x clears the bar k paired sd: x > k * sd, or, when sd is 0, x > ZERO_TOL (so
    float noise on identical fits is not an effect). NaN x or sd (one seed) never
    clears a bar."""
    if not (math.isfinite(x) and math.isfinite(sd)):
        return False
    return bool(x > k * sd) if sd > 0 else bool(x > ZERO_TOL)


def _z(x, sd):
    """x in paired sds, consistent with `_beyond`: +-inf when sd is 0 and |x| clears
    the tolerance, 0 when it does not, NaN when undefined."""
    if not (math.isfinite(x) and math.isfinite(sd)):
        return float("nan")
    if sd > 0:
        return x / sd
    return math.copysign(math.inf, x) if abs(x) > ZERO_TOL else 0.0


def _rises(stv) -> bool:
    """Starved blocks rise: a mean paired difference above 0 (beyond ZERO_TOL)."""
    return bool(math.isfinite(stv[0]) and stv[0] > ZERO_TOL)


def verdict(results: dict, baseline_key: str, variant_key: str) -> Verdict:
    """Spec call 3 (module docstring, "The verdict rule")."""
    leak = paired(results, baseline_key, variant_key, KEYS["leak"])
    cap = paired(results, baseline_key, variant_key, KEYS["capture"])
    leaf = paired(results, baseline_key, variant_key, KEYS["leaf"])
    stv = paired(results, baseline_key, variant_key, starved_count)
    diffs = {"leak": leak, "capture": cap, "leaf": leaf, "starved": stv}
    n_seeds = len(set(results[baseline_key]) | set(results[variant_key]))
    short = [f"{k} n = {d[2]}" for k, d in diffs.items() if d[2] != n_seeds]
    if short:
        raise ValueError(
            f"{variant_key} vs {baseline_key}: {', '.join(short)} of {n_seeds} seed(s); "
            f"a pass-rule score is missing or non-finite for some seed, and the verdict "
            f"rule compares every seed")
    (lm, ls, _), (cm, cs, _) = leak, cap
    leak_better = _beyond(-lm, WIN_SD, ls)
    cap_better = _beyond(cm, WIN_SD, cs)
    leak_worse = _beyond(lm, GUARD_SD, ls)
    cap_worse = _beyond(-cm, GUARD_SD, cs)
    improved = [k for k, ok in (("leak", leak_better), ("capture", cap_better)) if ok]
    reasons = []
    primary = (leak_better and not cap_worse) or (cap_better and not leak_worse)
    if not improved:
        reasons.append("neither leak nor capture improves by > 2 paired sd")
    elif not primary:
        if leak_better and cap_worse:
            reasons.append("leak better but capture worse by > 1 paired sd")
        if cap_better and leak_worse:
            reasons.append("capture better but leak worse by > 1 paired sd")
    if _beyond(-leaf[0], GUARD_SD, leaf[1]):
        reasons.append("leaf specific capture falls by > 1 paired sd")
    if _rises(stv):
        reasons.append("starved blocks rise")
    z = 0.0
    if leak_better:
        z = max(z, _z(-lm, ls))
    if cap_better:
        z = max(z, _z(cm, cs))
    return Verdict(win=not reasons, improved=improved, reasons=reasons, diffs=diffs,
                   z=z)


def _better(metric):
    return -1.0 if metric == KEYS["leak"] else 1.0


def _mean(results, key, metric):
    xs = [_value(s, metric) for s in results[key].values()]
    xs = [x for x in xs if math.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def near_best(results: dict, keymap: dict, timing: str) -> bool:
    """Within 1 paired sd of the best timing on both scores (spec call 3). The best
    timing per score is the one with the best mean (ties to the simpler); "within"
    means the paired difference timing - best is no worse than 1 paired sd."""
    for metric in (KEYS["leak"], KEYS["capture"]):
        sgn = _better(metric)
        order = [t for t in TIMING_ORDER if t in keymap]
        best = order[0]
        for t in order[1:]:
            if sgn * _mean(results, keymap[t], metric) > sgn * _mean(results,
                                                                    keymap[best], metric):
                best = t
        if best == timing:
            continue
        m, sd, _ = paired(results, keymap[best], keymap[timing], metric)
        if _beyond(-sgn * m, GUARD_SD, sd if math.isfinite(sd) else 0.0):
            return False
    return True


def in_contention(results: dict, keymap: dict, cap: int = CAP) -> list:
    """The timings that go on to phase 2 (spec call 3): `start` (the baseline); then
    any timing that wins against it, ranked by `Verdict.z`; then any timing within 1
    paired sd of the best timing on both scores, simplest first. At most `cap`.
    `keymap`: {timing: results key}."""
    base = keymap[BASE_TIMING]
    others = [t for t in TIMING_ORDER if t in keymap and t != BASE_TIMING]
    verdicts = {t: verdict(results, base, keymap[t]) for t in others}
    winners = sorted((t for t in others if verdicts[t].win),
                     key=lambda t: -verdicts[t].z)
    near = [t for t in others if t not in winners and near_best(results, keymap, t)]
    return [BASE_TIMING] + (winners + near)[:cap - 1]


def phase2_leaders(results: dict, timings: list, rules=RULE_ORDER) -> list:
    """The phase-2 leaders (pre-registered in exp 0195): for each timing in
    contention, the rule that wins against `balanced` at that timing (the largest
    `Verdict.z` if more than one, ties to the earlier rule in `rules`), else
    `balanced`; `start+balanced` (the baseline) is dropped. At most two (one per
    timing in contention)."""
    rules = list(rules)
    out = []
    for t in timings:
        base = vkey(t, BASE_RULE)
        wins = [(verdict(results, base, vkey(t, r)), r) for r in rules
                if r != BASE_RULE and vkey(t, r) in results]
        # largest z; a tie goes to the earlier (simpler) rule in `rules`
        wins = [(v.z, -rules.index(r), r) for v, r in wins if v.win]
        rule = max(wins)[2] if wins else BASE_RULE
        if vkey(t, rule) != vkey(BASE_TIMING, BASE_RULE):
            out.append(vkey(t, rule))
    return out[:CAP]


def fallback_leader(results: dict, base: str) -> str | None:
    """When `phase2_leaders` is empty (pre-registered in exp 0195): the variant of
    phases 1-2 with the largest improvement over `start+balanced`, in paired sds, on
    leak or capture (so phase 3 still has a comparison)."""
    best, best_z = None, -math.inf
    for k in results:
        if k == base:
            continue
        z = -math.inf
        for metric in (KEYS["leak"], KEYS["capture"]):
            m, sd, _ = paired(results, base, k, metric)
            zm = _z(_better(metric) * m, sd)
            if not math.isnan(zm):
                z = max(z, zm)
        if z > best_z:
            best, best_z = k, z
    return best


# --------------------------------------------------------------------------------
# Spikiness check (read-only)
# --------------------------------------------------------------------------------

def _conc(rows: np.ndarray) -> dict:
    rows = rows / rows.sum(axis=1, keepdims=True)
    srt = -np.sort(-rows, axis=1)
    top10 = srt[:, :10].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(rows > 0, rows * np.log(rows), 0.0), axis=1)
    q = (10, 25, 50, 75, 90)
    return {"n_topics": int(rows.shape[0]), "V": int(rows.shape[1]),
            "top10": dict(zip(q, np.percentile(top10, q).round(3).tolist())),
            "entropy_nats": dict(zip(q, np.percentile(ent, q).round(2).tolist()))}


def _top_k(rows: np.ndarray, k: int) -> np.ndarray:
    """Each row truncated to its top k entries (the Hugging Face topics' form)."""
    out = np.zeros_like(rows)
    idx = np.argsort(-rows, axis=1)[:, :k]
    np.put_along_axis(out, idx, np.take_along_axis(rows, idx, axis=1), axis=1)
    return out


def spikiness_check(cache_dir="data/cache", dash_dir="dashboard/public/data") -> dict:
    """Topic concentration (top-10 mass, entropy in nats; quantiles over topics) of
    the Hugging Face topics (top 1,000 concepts each, renormalised) against the
    dashboard demo topics, full rows and truncated to their top 1,000 the same way.
    Reporting only (the spec's anti-goal: nothing generated comes from the dashboard
    topics). The toy `gated_demo` model is skipped."""
    import pandas as pd
    hf = pd.read_parquet(Path(cache_dir) / "lda_beta_topk.parquet")
    piv = hf.pivot_table(index="topic_id", columns="concept_id", values="weight",
                         fill_value=0.0).to_numpy()
    out = {"hf_top1000": _conc(piv)}
    for p in sorted(Path(dash_dir).glob("*/model.json")):
        m = json.loads(p.read_text())
        beta = np.asarray(m["beta"], dtype=np.float64)
        if beta.shape[1] < 1000:
            continue
        out[f"{p.parent.name}"] = _conc(beta)
        out[f"{p.parent.name}_top1000"] = _conc(_top_k(beta, 1000))
    return out


def spikiness_markdown(sp: dict) -> str:
    lines = ["| topics | K | V | top-10 mass p10 / p50 / p90 | entropy (nats) p10 / p50 / p90 |",
             "|---|--:|--:|---|---|"]
    for name, c in sp.items():
        t, e = c["top10"], c["entropy_nats"]
        lines.append(f"| {name} | {c['n_topics']} | {c['V']} | "
                     f"{t[10]:.3f} / {t[50]:.3f} / {t[90]:.3f} | "
                     f"{e[10]:.2f} / {e[50]:.2f} / {e[90]:.2f} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------
# Workers
# --------------------------------------------------------------------------------

_WORLDS: dict = {}
_SOURCES = None


def _world(world_kw: dict, seed: int, threshold):
    global _SOURCES
    from analysis.sim.world import build_world, load_sources
    key = (json.dumps(world_kw, sort_keys=True), seed, threshold)
    if key not in _WORLDS:
        if _SOURCES is None:
            _SOURCES = load_sources()
        kw = dict(world_kw)
        kw["target_nodes"] = tuple(kw["target_nodes"])
        _WORLDS.clear()                         # one world per worker at a time
        _WORLDS[key] = build_world(_SOURCES, seed=seed, threshold=threshold, **kw)
    return _WORLDS[key]


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def save_params(path, global_params: dict) -> None:
    """A fit's final `global_params` (lambda, alpha, eta and the gate keys) as a
    compressed npz, so the fit can be re-scored without refitting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in global_params.items()})


def load_params(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def rebuild_fit(world, global_params: dict, rec: dict):
    """A `FitResult` for scoring from saved `global_params`: the model rebuilt as
    `run_variant` builds it (same class, layout, alpha, eta and seed), so the
    attribution pass reads the same CAVI settings and seed. Only the scoring
    attributes matter; the gate schedule is not re-set (the scores use the full
    production gate)."""
    from analysis.sim.fit import ALPHA, FitResult, corpus_counts, model_class
    st = rec["settings"]
    bg_seed = st.get("bg_seed", "random")
    cls = model_class(st["seed_rule"], bg_seed)
    kw = ({"bg_corpus": corpus_counts(world.docs, world.V)} if bg_seed == "corpus"
          else {})
    model = cls(world.lay, world.V, alpha=ALPHA, eta=1.0 / world.V,
                random_seed=st["seed"], **kw)
    return FitResult(global_params=global_params, model=model, wall_s=rec["fit_s"],
                     iters=rec["iters"], settings=st)


def world_stamp(world) -> dict:
    """What a record stores of its world: threshold, kept-node count, V and
    `world_fingerprint` (module docstring, "Records and the world they were made
    in")."""
    from analysis.sim.world import world_fingerprint
    return {"threshold": int(world.meta["threshold"]), "n_kept": int(world.meta["n_kept"]),
            "V": int(world.meta["V"]), "fingerprint": world_fingerprint(world)}


def check_world(rec: dict, world, path) -> str:
    """Raise `RecordMismatch` unless the record's world stamp matches `world`, the
    world rebuilt for it from the current `world.py`. Returns "strong" when the
    stamp has a fingerprint, "weak" when it has only threshold, kept count and V
    (a record made before fingerprints existed)."""
    have = rec.get("world")
    if not isinstance(have, dict):
        raise RecordMismatch(f"{path} has no world stamp; it cannot be checked "
                             f"against the rebuilt world")
    now = world_stamp(world)
    keys = ["threshold", "n_kept", "V"] + (["fingerprint"] if "fingerprint" in have else [])
    diff = [k for k in keys if have.get(k) != now[k]]
    if diff:
        detail = "; ".join(f"{k}: stored {have.get(k)!r}, rebuilt {now[k]!r}" for k in diff)
        raise RecordMismatch(f"{path} was made in a different world ({detail}): a "
                             f"world.py constant or input changed since. Move it aside "
                             f"or use another --runs directory.")
    return "strong" if "fingerprint" in have else "weak"


def _git(path, *args):
    try:
        r = subprocess.run(["git", "-C", str(path), *args], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


@lru_cache(maxsize=1)
def code_heads() -> dict:
    """The git HEADs of CHARMPheno and of the spark-vi tree on the path (with its
    `VENDORED_FROM` line when it is the vendored copy), and whether `analysis/sim` /
    the spark-vi tree had uncommitted changes; None where git cannot say. For the
    record only."""
    import spark_vi
    from analysis.sim.world import REPO_ROOT

    def dirty(path, spec):
        st = _git(path, "status", "--porcelain", "--untracked-files=no", "--", spec)
        return None if st is None else bool(st)
    sv = Path(spark_vi.__file__).resolve().parents[1]
    out = {"charmpheno": {"head": _git(REPO_ROOT, "rev-parse", "HEAD"),
                          "sim_dirty": dirty(REPO_ROOT, "analysis/sim")},
           "spark_vi": {"path": str(sv), "head": _git(sv, "rev-parse", "HEAD"),
                        "dirty": dirty(sv, ".")}}
    vf = sv / "VENDORED_FROM"
    if vf.exists():
        out["spark_vi"]["vendored_from"] = vf.read_text().splitlines()[0]
    return out


# the score dict's wall times (`score.score`): not scores, never compared
SCORE_WALL_KEYS = ("attribution_s", "score_s")


def score_diff(a, b, rel=1e-9, abs_tol=1e-12):
    """Compare two score dicts (JSON-normal) leaf by leaf, wall times
    (`SCORE_WALL_KEYS`) aside: `(paths that differ, largest absolute difference over
    numeric leaves)`. NaN matches NaN; numbers match within `rel` relative or
    `abs_tol` absolute."""
    a = {k: v for k, v in a.items() if k not in SCORE_WALL_KEYS}
    b = {k: v for k, v in b.items() if k not in SCORE_WALL_KEYS}
    bad, worst = [], 0.0

    def walk(x, y, path):
        nonlocal worst
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y), key=str):
                if k not in x or k not in y:
                    bad.append(f"{path}{k}")
                else:
                    walk(x[k], y[k], f"{path}{k}.")
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                bad.append(path.rstrip("."))
                return
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{path}{i}.")
        elif (isinstance(x, (int, float)) and isinstance(y, (int, float))
              and not isinstance(x, bool) and not isinstance(y, bool)):
            if math.isnan(x) and math.isnan(y):
                return
            if math.isnan(x) or math.isnan(y):
                bad.append(path.rstrip("."))
                return
            if math.isfinite(x) and math.isfinite(y):
                worst = max(worst, abs(x - y))
            if not (x == y or math.isclose(x, y, rel_tol=rel, abs_tol=abs_tol)):
                bad.append(path.rstrip("."))
        elif x != y:
            bad.append(path.rstrip("."))
    walk(a, b, "")
    return bad, worst


def rescore_task(task: dict) -> dict:
    """Recompute a fit's scores from its saved npz and the rebuilt world (checked
    against the record's world stamp first); the record's previous scores are kept
    under `score_prev`."""
    from analysis.sim.score import score
    t0 = time.perf_counter()
    out = Path(task["out"])
    rec = json.loads(out.read_text())
    check_record(rec, task, out)
    world = _world(task["world_kw"], task["seed"], task["threshold"])
    how = check_world(rec, world, out)
    fit = rebuild_fit(world, load_params(out.with_suffix(".npz")), rec)
    rec["score_prev"] = rec["score"]
    rec["score"] = score(world, fit)
    rec["rescored_s"] = round(time.perf_counter() - t0, 2)
    rec["rescored_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out.write_text(json.dumps(_jsonable(rec), indent=1))
    rec["_world_check"] = how
    return rec


def stamp_task(task: dict) -> dict:
    """Add the world fingerprint to a record made before fingerprints existed: the
    world is rebuilt and checked weakly (`check_world`), the saved fit re-scored, and
    the fingerprint written only if every re-scored value reproduces the stored one
    (`score_diff`); else `RecordMismatch` and the record is left as it was. The
    scores are not changed. A record that already has a fingerprint is only
    checked."""
    from analysis.sim.score import score
    t0 = time.perf_counter()
    out = Path(task["out"])
    rec = json.loads(out.read_text())
    check_record(rec, task, out)
    world = _world(task["world_kw"], task["seed"], task["threshold"])
    if check_world(rec, world, out) == "strong":
        rec["_tag"] = "already stamped; fingerprint matches"
        return rec
    fit = rebuild_fit(world, load_params(out.with_suffix(".npz")), rec)
    bad, worst = score_diff(_norm(rec["score"]), _norm(score(world, fit)))
    if bad:
        raise RecordMismatch(f"{out}: re-scoring does not reproduce the stored scores "
                             f"({len(bad)} differ, e.g. {bad[:3]}; largest |diff| "
                             f"{worst:.3g}); not stamped")
    stamp = world_stamp(world)
    rec["world"]["fingerprint"] = stamp["fingerprint"]
    rec["stamp"] = {"at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "score_max_abs_diff": worst, "code": code_heads(),
                    "s": round(time.perf_counter() - t0, 2)}
    out.write_text(json.dumps(_jsonable(rec), indent=1))
    partial = out.with_suffix(".fit.json")
    if partial.exists():
        prec = json.loads(partial.read_text())
        if _norm(prec.get("task")) == _norm(rec["task"]) and isinstance(
                prec.get("world"), dict):
            prec["world"]["fingerprint"] = stamp["fingerprint"]
            partial.write_text(json.dumps(_jsonable(prec), indent=1))
    rec["_tag"] = f"stamped; every score reproduces (largest |diff| {worst:.1e})"
    return rec


def verify_group(group: list) -> list:
    """Check the world stamps of records on disk that share one world (same
    kwargs, seed and threshold): build it once, `check_world` each. Returns
    `[(record path, "strong" | "weak")]`."""
    t = group[0]
    world = _world(t["world_kw"], t["seed"], t["threshold"])
    return [(u["out"], check_world(json.loads(Path(u["out"]).read_text()), world,
                                   u["out"])) for u in group]


def run_task(task: dict) -> dict:
    """One fit and its scores, written to `task["out"]` as JSON. The final
    `global_params` go beside it (`.npz`) and the fit's record without scores
    (`.fit.json`) as soon as the fit ends, so a scoring failure never costs the
    fit: a rerun finds both and scores the saved fit instead of refitting."""
    from analysis.sim.fit import run_variant
    from analysis.sim.score import score
    t0 = time.perf_counter()
    out = Path(task["out"])
    npz, partial = out.with_suffix(".npz"), out.with_suffix(".fit.json")
    world = _world(task["world_kw"], task["seed"], task["threshold"])
    t_world = time.perf_counter() - t0
    how = "strong"
    if npz.exists() and partial.exists():
        rec = json.loads(partial.read_text())
        check_record(rec, task, partial)
        how = check_world(rec, world, partial)
        fit = rebuild_fit(world, load_params(npz), rec)
        rec["scored_from_saved_fit"] = True
    else:
        fit = run_variant(world, timing=task["timing"], seed_rule=task["rule"],
                          clock="global", warm=task["warm"], seed=task["seed"],
                          iters=task.get("iters"),
                          bg_seed=task.get("bg_seed", "random"))
        save_params(npz, fit.global_params)
        log = getattr(fit.model, "intersection_log", None)
        rec = {
            "task": {k: v for k, v in task.items() if k != "out"},
            "fit_s": round(fit.wall_s, 2), "iters": fit.iters,
            "settings": fit.settings,
            "world_s": round(t_world, 2), "world_build_s": world.meta["build_s"],
            "world": world_stamp(world), "code": code_heads(),
            "intersection": None if log is None else {
                "n_openings": len(log),
                "n_single_child": sum(r["single_child"] for r in log),
                "n_fallback": sum(r["fallback"] for r in log)},
            "pid": os.getpid(),
        }
        partial.write_text(json.dumps(_jsonable(rec), indent=1))
    t1 = time.perf_counter()
    rec["score"] = score(world, fit)
    rec["score_wall_s"] = round(time.perf_counter() - t1, 2)
    rec["total_s"] = round(time.perf_counter() - t0, 2)
    out.write_text(json.dumps(_jsonable(rec), indent=1))
    rec["_world_check"] = how
    return rec


def _set_thread_env():
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"


MODE = "fit"             # "fit", "rescore", "stamp" or "tables" (set by main's flags)
_DONE: set = set()       # record paths checked, re-scored or stamped in this invocation


def _map(fn, items: list, workers: int):
    """`(item, result, exception)` for each item: in this process when `workers <= 1`
    (so a test's monkeypatches apply), else one spawned worker process per item at a
    time (`ProcessPoolExecutor`, one BLAS thread each), in completion order."""
    if workers <= 1:
        for it in items:
            try:
                yield it, fn(it), None
            except Exception as e:                  # the caller decides
                yield it, None, e
        return
    _set_thread_env()                               # inherited by the spawned workers
    with ProcessPoolExecutor(max_workers=min(workers, len(items)),
                             mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for f in as_completed(futs):
            try:
                yield futs[f], f.result(), None
            except Exception as e:
                yield futs[f], None, e


def _world_key(t: dict):
    return (json.dumps(t["world_kw"], sort_keys=True), t["seed"], t["threshold"])


def _verify(tasks: list, workers: int, log) -> None:
    """Check the world stamps of records on disk that will be used as they are
    (`verify_group`, one rebuilt world per group); raise the first mismatch."""
    todo = [t for t in tasks if t["out"] not in _DONE]
    if not todo:
        return
    groups = {}
    for t in sorted(todo, key=lambda t: (t["world_name"], t["seed"], t["warm"])):
        groups.setdefault(_world_key(t), []).append(t)
    t0, weak = time.perf_counter(), []
    for grp, res, err in _map(verify_group, list(groups.values()), workers):
        if err is not None:
            raise err
        weak += [o for o, how in res if how == "weak"]
        _DONE.update(t["out"] for t in grp)
    msg = (f"world check: {len(todo)} record(s) on disk against {len(groups)} rebuilt "
           f"world(s), {len(todo) - len(weak)} by fingerprint")
    if weak:
        msg += (f", {len(weak)} weakly (no fingerprint: threshold, n_kept and V only; "
                f"--stamp adds one)")
    log(f"{msg} ({time.perf_counter() - t0:.0f}s)")


def run_tasks(tasks: list, workers: int, log=print) -> list:
    """Every task's record, by `MODE` (main's flags):

    - "fit": run the tasks whose JSON is not on disk, in parallel; check the world
      stamps of those on disk (`_verify`) and reuse them;
    - "rescore" / "stamp": re-score / stamp every task from its saved npz (each must
      be on disk; each checks its own world);
    - "tables": fit nothing; every record must be on disk, and its world stamp is
      checked.

    Every record on disk is first checked against its task (`check_record`)."""
    fn = {"fit": run_task, "rescore": rescore_task, "stamp": stamp_task,
          "tables": None}[MODE]
    if MODE in ("rescore", "stamp"):
        missing = [t["out"] for t in tasks
                   if not Path(t["out"]).with_suffix(".npz").exists()]
        if missing:
            raise FileNotFoundError(f"no saved params for {len(missing)} fit(s), "
                                    f"e.g. {missing[0]}")
        todo = [t for t in tasks if t["out"] not in _DONE]
    elif MODE == "tables":
        missing = [t["out"] for t in tasks if not Path(t["out"]).exists()]
        if missing:
            raise FileNotFoundError(f"--tables-only: {len(missing)} record(s) not on "
                                    f"disk, e.g. {missing[0]}; run the phase first")
        todo = []
    else:
        todo = [t for t in tasks if not Path(t["out"]).exists()]
    on_disk = [t for t in tasks if Path(t["out"]).exists()]
    for t in on_disk:                   # every record that will be reused or re-scored
        out = Path(t["out"])
        check_record(json.loads(out.read_text()), t, out)
    if MODE in ("fit", "tables"):
        _verify([t for t in on_disk if t not in todo], workers, log)
    verb = {"fit": "run", "rescore": "rescore", "stamp": "stamp", "tables": "run"}[MODE]
    log(f"{len(tasks)} fits, {len(tasks) - len(todo)} on disk, {len(todo)} to "
        f"{verb} on {min(workers, max(1, len(todo)))} workers")
    if todo:
        t0 = time.perf_counter()
        # order by world so a worker's cached world is reused when it can be
        todo.sort(key=lambda t: (t["world_name"], t["seed"], t["warm"]))
        failed, n_weak = [], 0
        for i, (t, r, e) in enumerate(_map(fn, todo, workers), 1):
            if e is not None:                       # keep the other fits going
                failed.append(t["out"])
                log(f"[{i}/{len(todo)}] FAILED {t['out']}: {type(e).__name__}: {e}")
                continue
            _DONE.add(t["out"])
            n_weak += r.pop("_world_check", None) == "weak"
            tag = {"fit": lambda: f"fit {r['fit_s']:.0f}s total {r['total_s']:.0f}s",
                   "rescore": lambda: f"rescore {r['rescored_s']:.0f}s",
                   "stamp": lambda: r["_tag"]}[MODE]()
            log(f"[{i}/{len(todo)}] {t['world_name']} warm{t['warm']} "
                f"{task_key(t)} seed{t['seed']}: {tag} leak {r['score']['leak']:.4f} "
                f"cap {r['score']['shared_capture']:.4f} "
                f"({time.perf_counter() - t0:.0f}s elapsed)")
        if n_weak:
            log(f"{n_weak} record(s) checked weakly against the rebuilt world (no "
                f"fingerprint: threshold, n_kept and V only; --stamp adds one)")
        if failed:
            raise RuntimeError(f"{len(failed)} fit(s) failed (saved fits are scored "
                               f"on a rerun): {failed}")
    return [json.loads(Path(t["out"]).read_text()) for t in tasks]


# --------------------------------------------------------------------------------
# Thresholds, tasks, results
# --------------------------------------------------------------------------------

def threshold_for(world_name: str, world_kw: dict, runs: Path, log=print) -> int:
    """The seed-0 threshold of a world setting (cached in `thresholds.json`), and
    the seed-0 world's meta saved beside it for the experiment doc."""
    path = runs / "thresholds.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    key = json.dumps(world_kw, sort_keys=True)
    if key not in cache:
        from analysis.sim.world import build_world, load_sources
        kw = dict(world_kw)
        kw["target_nodes"] = tuple(kw["target_nodes"])
        w = build_world(load_sources(), seed=0, threshold=None, **kw)
        cache[key] = int(w.meta["threshold"])
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"world_meta_{_wdir(world_name, world_kw, cache[key], None)}.json").write_text(
            json.dumps(_jsonable(w.meta), indent=1))
        path.write_text(json.dumps(cache, indent=1))
        log(f"threshold for {world_name}: {cache[key]} "
            f"({w.meta['n_kept']} kept nodes at seed 0)")
    return cache[key]


def canonical_kw(world_name: str):
    """The registered world kwargs of a setting (`DEFAULT_WORLD` plus its
    overrides, `target_nodes` as a list, as tasks store it), or None if the name is
    not registered."""
    if world_name not in WORLD_SETTINGS:
        return None
    kw = dict(DEFAULT_WORLD, **WORLD_SETTINGS[world_name])
    kw["target_nodes"] = list(kw["target_nodes"])
    return kw


def run_id(world_kw: dict, threshold, iters) -> str:
    """A short hash of what a fit's corpus and length depend on beyond the variant
    and seed: the world kwargs, the threshold and the iteration override."""
    blob = json.dumps(_jsonable({"world_kw": world_kw, "threshold": threshold,
                                 "iters": iters}), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def _wdir(world_name, world_kw, threshold, iters) -> str:
    """The world dir of `make_task`'s layout: the name for a registered setting run
    as registered, else `<name>@<run_id>`."""
    if iters is None and _norm(world_kw) == canonical_kw(world_name):
        return world_name
    return f"{world_name}@{run_id(world_kw, threshold, iters)}"


def _summary(runs: Path, phase: int, args) -> Path:
    """A phase summary's path; a smoke run (any override) gets its own file, so it
    never overwrites or feeds the real phases."""
    smoke = args.iters is not None or args.n_docs or args.target_nodes
    tag = f"@{run_id(_world_kw(args, {}), None, args.iters)}" if smoke else ""
    return runs / f"phase{phase}_summary{tag}.json"


def make_task(runs: Path, world_name: str, world_kw: dict, threshold: int, warm: int,
              variant: str, seed: int, iters=None) -> dict:
    """One fit's task and its record path.

    Path layout: `<runs>/<world dir>/warm<w>/<variant>/seed<k>.json`, the variant
    `<timing>+<rule>[+bgcorpus]` (`vkey`). A corpus task carries `bg_seed: "corpus"`;
    a `random` task carries no `bg_seed` key, so it equals exp 0195's records. The world
    dir is the setting's name for a registered setting run as registered
    (`world_kw == canonical_kw(name)` and no `iters` override), the layout every
    real record of exp 0195 already has, so those are found unchanged. Anything else
    (a smoke run's `--n-docs`, `--target-nodes` or `--iters`) goes under
    `<name>@<run_id>`, so it can never collide with a real record. A real record
    whose threshold differs from the current one shares the path but fails
    `check_record`."""
    timing, rule, bg_seed = parse_variant(variant)
    wdir = _wdir(world_name, world_kw, threshold, iters)
    out = runs / wdir / f"warm{warm}" / vkey(timing, rule, bg_seed) / f"seed{seed}.json"
    task = dict(world_name=world_name, world_kw=world_kw, threshold=threshold,
                warm=warm, timing=timing, rule=rule, seed=seed, iters=iters,
                out=str(out))
    if bg_seed != "random":
        task["bg_seed"] = bg_seed
    return task


class RecordMismatch(ValueError):
    """A record on disk was made for a different task than the one that reuses it."""


def _norm(x):
    """JSON-normal form (tuples as lists, numpy scalars as Python), for comparing a
    stored task with a current one."""
    return json.loads(json.dumps(_jsonable(x), sort_keys=True))


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def check_record(rec: dict, task: dict, path) -> None:
    """Raise `RecordMismatch` unless the record's stored task equals `task` (output
    path aside): world setting and kwargs, threshold, warm, variant (with its
    background seed: an absent `bg_seed` is "random"), seed and iters. Records are
    found by path, so this is what stops a reused, resumed or re-scored record from
    standing in for a different fit."""
    want = _flat(_norm({"bg_seed": "random",
                        **{k: v for k, v in task.items() if k != "out"}}))
    have = _flat(_norm({"bg_seed": "random", **rec.get("task", {})}))
    diff = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    if diff:
        detail = "; ".join(f"{k}: stored {have.get(k)!r}, now {want.get(k)!r}"
                           for k in diff)
        raise RecordMismatch(f"{path} was made for a different task ({detail}). "
                             f"Move it aside or use another --runs directory.")


def to_results(records: list) -> dict:
    """{variant: {seed: score}} from fit records of one world setting and warm."""
    res = {}
    for r in records:
        t = r["task"]
        res.setdefault(task_key(t), {})[t["seed"]] = r["score"]
    return res


# --------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------

def _f(x, nd=3):
    if x is None or not math.isfinite(x):
        return "n/a"
    return f"{x:.{nd}f}".replace("-", "−")


def _fz(z):
    if math.isinf(z):
        return "∞" if z > 0 else "−∞"
    return _f(z, 1)


def _ms(results, key, metric, nd=3):
    xs = [_value(s, metric) for s in results[key].values()]
    xs = np.array([x for x in xs if math.isfinite(x)])
    if xs.size == 0:
        return "n/a"
    sd = xs.std(ddof=1) if xs.size > 1 else float("nan")
    return f"{_f(xs.mean(), nd)} ± {_f(sd, nd)}"


def _d(results, base, key, metric, nd=3):
    m, sd, n = paired(results, base, key, metric)
    if n == 0:
        return "n/a"
    s = f"{m:+.{nd}f}".replace("-", "−")
    return f"{s} ± {_f(sd, nd)}"


SCORE_COLS = (("leak", KEYS["leak"]), ("leak_all", KEYS["leak_all"]),
              ("shared capture", KEYS["capture"]), ("leaf specific", KEYS["leaf"]),
              ("interior specific", KEYS["spec_interior"]),
              ("starved ∪ flat", starved_count), ("starved", KEYS["starved"]),
              ("flat", KEYS["flat"]), ("soft split (mean)", "soft_split.mean"),
              ("JS mean", KEYS["js"]))
SPLIT_COLS = (("single-child", KEYS["capture_single"]),
              ("multi-child", KEYS["capture_multi"]),
              ("own docs", KEYS["capture_own"]), ("no own docs", KEYS["capture_no_own"]),
              ("on leaf landings", KEYS["capture_leaf_landing"]),
              ("shared → bg", KEYS["shared_to_bg"]),
              ("shared → desc", KEYS["shared_to_desc"]))
DIFF_COLS = (("leak", KEYS["leak"]), ("leak_all", KEYS["leak_all"]),
             ("shared capture", KEYS["capture"]), ("single-child", KEYS["capture_single"]),
             ("multi-child", KEYS["capture_multi"]), ("own", KEYS["capture_own"]),
             ("no own", KEYS["capture_no_own"]), ("leaf specific", KEYS["leaf"]),
             ("starved ∪ flat", starved_count))


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|---|" + "|".join("--:" for _ in header[1:]) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def results_markdown(results: dict, base: str, variants: list, records: list) -> str:
    """Mean ± sd per variant, capture splits, paired differences, verdicts."""
    keys = [base] + [v for v in variants if v != base]
    wall = {}
    for r in records:
        t = r["task"]
        wall.setdefault(task_key(t), []).append(r["fit_s"])
    n = {k: len(results[k]) for k in keys}
    lab = lambda k: f"{k} (baseline)" if k == base else k
    rows = [[lab(k)] + [_ms(results, k, m, 1 if m in (starved_count, KEYS["starved"],
                                                       KEYS["flat"]) else 3)
                        for _, m in SCORE_COLS]
            + [f"{np.mean(wall.get(k, [float('nan')])):.0f}"] for k in keys]
    ns = sorted(set(n.values()))
    parts = [f"Mean ± sd over seeds (n = {', '.join(map(str, ns))}):", "",
             _table(["variant"] + [c for c, _ in SCORE_COLS] + ["fit s"], rows), "",
             "Shared-layer capture, split (mean ± sd; own docs: documents whose "
             "frontier holds the node):", "",
             _table(["variant"] + [c for c, _ in SPLIT_COLS],
                    [[lab(k)] + [_ms(results, k, m) for _, m in SPLIT_COLS]
                     for k in keys]), ""]
    others = [k for k in keys if k != base]
    if not others:
        return "\n".join(parts)
    parts += [f"Paired difference from {base} (per seed, then mean ± sd):", "",
              _table(["variant"] + [c for c, _ in DIFF_COLS],
                     [[k] + [_d(results, base, k, m, 1 if m is starved_count else 3)
                             for _, m in DIFF_COLS] for k in others]), "",
              "Against the pass rule (spec call 3):", ""]
    vrows = []
    for k in others:
        v = verdict(results, base, k)
        (lm, ls, _), (cm, cs, _) = v.diffs["leak"], v.diffs["capture"]
        (fm, fs, _), (sm, _, _) = v.diffs["leaf"], v.diffs["starved"]
        yn = lambda b: "yes" if b else "no"
        vrows.append([
            k,
            f"{yn('leak' in v.improved)} ({_fz(_z(-lm, ls))} sd)",
            f"{yn('capture' in v.improved)} ({_fz(_z(cm, cs))} sd)",
            yn(not _beyond(lm, GUARD_SD, ls)),
            yn(not _beyond(-cm, GUARD_SD, cs)),
            yn(not _beyond(-fm, GUARD_SD, fs)),
            yn(not _rises(v.diffs["starved"])),
            "**win**" if v.win else "no win"])
    parts += [_table(["variant", "leak better > 2 sd", "capture better > 2 sd",
                      "leak not worse > 1 sd", "capture not worse > 1 sd",
                      "leaf ≥ −1 sd", "starved not up", "verdict"], vrows), "",
              "(sd figures: improvement in paired sds, positive = better.)", ""]
    return "\n".join(parts)


def _title(t: str) -> str:
    """A phase heading, marked when the tables come from a rescore."""
    if MODE != "rescore":
        return t
    return f"{t} (rescored {time.strftime('%Y-%m-%d')}, current score.py)"


def _check_out(doc: Path | None, heading: str, force: bool = False) -> None:
    """Refuse (`FileExistsError`) to append under `heading` to a doc that already
    has that heading line, unless `force`: a rerun would duplicate the tables."""
    if doc is None or force or not doc.exists():
        return
    if heading.strip() in (ln.strip() for ln in doc.read_text().splitlines()):
        raise FileExistsError(
            f"{doc} already has the heading {heading.strip()!r}; appending again would "
            f"duplicate its tables. Use --tables-only to print them, or --force to "
            f"append anyway.")


def _append(doc: Path | None, text: str, force: bool = False):
    if doc is None:
        print(text)
        return
    head = text.lstrip("\n").split("\n", 1)[0]
    if head.startswith("#"):
        _check_out(doc, head, force)
    with open(doc, "a") as fh:
        fh.write("\n" + text.rstrip() + "\n")


def _write_summary(path: Path, summary: dict) -> None:
    """A phase summary (read by the next phase); not rewritten by --tables-only or
    --stamp, which change no score."""
    if MODE in ("fit", "rescore"):
        path.write_text(json.dumps(_jsonable(summary), indent=1))


def _wall_line(records, elapsed):
    fit = [r["fit_s"] for r in records]
    tot = [r["total_s"] for r in records]
    tail = ("tables regenerated from the records on disk." if MODE == "tables" else
            f"this invocation {elapsed / 60:.1f} min.")
    return (f"Wall: {len(records)} fits; per fit {np.mean(fit):.0f} s mean "
            f"({np.min(fit):.0f}–{np.max(fit):.0f}) fitting, {np.mean(tot):.0f} s with "
            f"world and scoring; {tail}")


# --------------------------------------------------------------------------------
# Phases
# --------------------------------------------------------------------------------

def phase1(args, log):
    runs, wkw = Path(args.runs), _world_kw(args, {})
    thr = threshold_for("default", wkw, runs, log)
    variants = [vkey(t, BASE_RULE) for t in TIMING_ORDER]
    tasks = [make_task(runs, "default", wkw, thr, DEFAULT_WARM, v, s, args.iters)
             for v in variants for s in range(args.seeds)]
    t0 = time.perf_counter()
    recs = run_tasks(tasks, args.workers, log)
    res = to_results(recs)
    keymap = {t: vkey(t, BASE_RULE) for t in TIMING_ORDER}
    cont = in_contention(res, keymap)
    summary = {"contention": cont,
               "verdicts": {k: verdict(res, keymap["start"], k).__dict__
                            for k in variants[1:]}}
    _write_summary(_summary(runs, 1, args), summary)
    md = [_title(PHASE_TITLES["1"]), "",
          f"Default world, warm {DEFAULT_WARM}, global clock, seeds 0–{args.seeds - 1}, "
          f"threshold {thr}.", "",
          results_markdown(res, keymap["start"], variants, recs),
          f"**Timings in contention (spec call 3):** {', '.join(cont)}.", "",
          _wall_line(recs, time.perf_counter() - t0)]
    _append(args.out, "\n".join(md), args.force)
    log(f"contention: {cont}")


def phase2(args, log):
    runs, wkw = Path(args.runs), _world_kw(args, {})
    thr = threshold_for("default", wkw, runs, log)
    timings = args.timings or json.loads(
        _summary(runs, 1, args).read_text())["contention"]
    variants = [vkey(t, r) for t in timings for r in RULE_ORDER]
    tasks = [make_task(runs, "default", wkw, thr, DEFAULT_WARM, v, s, args.iters)
             for v in variants for s in range(args.seeds)]
    t0 = time.perf_counter()
    recs = run_tasks(tasks, args.workers, log)
    res = to_results(recs)
    leaders = phase2_leaders(res, timings)
    fallback = None
    if not leaders:
        p1 = to_results(run_tasks(
            [make_task(runs, "default", wkw, thr, DEFAULT_WARM, vkey(t, BASE_RULE), s,
                       args.iters) for t in TIMING_ORDER for s in range(args.seeds)],
            args.workers, log))
        allres = {**p1, **res}
        fallback = fallback_leader(allres, vkey(BASE_TIMING, BASE_RULE))
    summary = {"timings": timings, "leaders": leaders, "fallback": fallback}
    _write_summary(_summary(runs, 2, args), summary)
    md = [_title(PHASE_TITLES["2"]), "",
          f"Default world, warm {DEFAULT_WARM}, global clock, seeds 0–{args.seeds - 1}. "
          f"Baseline: balanced at the same timing.", ""]
    for t in timings:
        md += [f"### Timing {t}", "",
               results_markdown(res, vkey(t, BASE_RULE),
                                [vkey(t, r) for r in RULE_ORDER],
                                [r for r in recs if r["task"]["timing"] == t])]
    md += [f"**Phase-2 leaders:** {', '.join(leaders) if leaders else 'none'}"
           + (f"; fallback (pre-registered): {fallback}." if fallback else "."), "",
           _wall_line(recs, time.perf_counter() - t0)]
    _append(args.out, "\n".join(md), args.force)
    log(f"leaders: {leaders} fallback: {fallback}")


def phase3(args, log):
    runs = Path(args.runs)
    if args.variants:
        leaders = args.variants
    else:
        s2 = json.loads(_summary(runs, 2, args).read_text())
        leaders = s2["leaders"] or ([s2["fallback"]] if s2["fallback"] else [])
    base = vkey(BASE_TIMING, BASE_RULE)
    variants = [base] + [v for v in leaders if v != base]
    tasks, groups = [], []
    for label, wname, over, warm in PHASE3_SETTINGS:
        wkw = _world_kw(args, over)
        thr = threshold_for(wname, wkw, runs, log)
        ts = [make_task(runs, wname, wkw, thr, warm, v, s, args.iters)
              for v in variants for s in range(args.seeds)]
        tasks += ts
        groups.append((label, wname, warm, thr, ts))
    t0 = time.perf_counter()
    recs = run_tasks(tasks, args.workers, log)
    by_out = {t["out"]: r for t, r in zip(tasks, recs)}
    md = [_title(PHASE_TITLES["3"]), "",
          f"Variants: {', '.join(variants)}; seeds 0–{args.seeds - 1}; baseline "
          f"{base} in each setting.", ""]
    summ = []
    for label, wname, warm, thr, ts in groups:
        rr = [by_out[t["out"]] for t in ts]
        res = to_results(rr)
        md += [f"### {label} (world {wname}, warm {warm}, threshold {thr})", "",
               results_markdown(res, base, variants, rr)]
        for v in variants[1:]:
            vd = verdict(res, base, v)
            m, sd, _ = vd.diffs["leak"]
            cm, cs, _ = vd.diffs["capture"]
            summ.append([label, v, f"{m:+.4f} ± {_f(sd, 4)}".replace("-", "−"),
                         f"{cm:+.4f} ± {_f(cs, 4)}".replace("-", "−"),
                         "**win**" if vd.win else "no win"])
    md += ["### Phase 3 summary", "",
           _table(["setting", "variant", "Δ leak", "Δ shared capture", "verdict"], summ),
           "", _wall_line(recs, time.perf_counter() - t0)]
    _append(args.out, "\n".join(md), args.force)


def phase_bgseed(args, log):
    """Exp 0196: the corpus background seed against `start+balanced` in each of
    `BGSEED_SETTINGS`, the baselines reused from exp 0195's records (same paths)."""
    runs = Path(args.runs)
    base, corp = BGSEED_VARIANTS
    tasks, groups = [], []
    for label, wname, over, warm, n in BGSEED_SETTINGS:
        n = args.seeds or n
        wkw = _world_kw(args, over)
        thr = threshold_for(wname, wkw, runs, log)
        ts = [make_task(runs, wname, wkw, thr, warm, v, s, args.iters)
              for v in BGSEED_VARIANTS for s in range(n)]
        tasks += ts
        groups.append((label, wname, warm, thr, n, ts))
    t0 = time.perf_counter()
    recs = run_tasks(tasks, args.workers, log)
    by_out = {t["out"]: r for t, r in zip(tasks, recs)}
    md = [_title(PHASE_TITLES["bgseed"]), "",
          f"Variants: {base} (baseline), {corp} (background seeded at iteration 0 with "
          f"the corpus word counts at the leaf-seed mass); global clock.", ""]
    summ, verdicts = [], {}
    pm = lambda m, sd: f"{m:+.4f} ± {_f(sd, 4)}".replace("-", "−")
    for label, wname, warm, thr, n, ts in groups:
        rr = [by_out[t["out"]] for t in ts]
        res = to_results(rr)
        md += [f"### {label} (world {wname}, warm {warm}, threshold {thr}, "
               f"seeds 0–{n - 1})", "", results_markdown(res, base, [base, corp], rr)]
        vd = verdict(res, base, corp)
        verdicts[label] = vd.__dict__
        summ.append([label, corp, pm(*vd.diffs["leak"][:2]),
                     pm(*vd.diffs["capture"][:2]), pm(*vd.diffs["leaf"][:2]),
                     "**win**" if vd.win else "no win"])
    _write_summary(_summary(runs, "bgseed", args), {"verdicts": verdicts})
    md += ["### Background corpus seed summary", "",
           _table(["setting", "variant", "Δ leak", "Δ shared capture",
                   "Δ leaf specific", "verdict"], summ),
           "", _wall_line(recs, time.perf_counter() - t0)]
    _append(args.out, "\n".join(md), args.force)


def _world_kw(args, over: dict) -> dict:
    kw = dict(DEFAULT_WORLD)
    if args.n_docs:
        kw["n_docs"] = args.n_docs
    if args.target_nodes:
        kw["target_nodes"] = list(args.target_nodes)
    kw.update(over)
    kw["target_nodes"] = list(kw["target_nodes"])
    return kw


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", required=True,
                    choices=["spikiness", "1", "2", "3", "bgseed"])
    ap.add_argument("--seeds", type=int, default=None,
                    help="seeds 0..N-1 (default 5; 3 in phase 3; per setting in "
                         "phase bgseed)")
    ap.add_argument("--out", type=Path, default=None,
                    help="experiment doc to append the tables to (default: stdout)")
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--iters", type=int, default=None, help="override (smoke only)")
    ap.add_argument("--n-docs", type=int, default=None, help="override (smoke only)")
    ap.add_argument("--target-nodes", type=int, nargs=2, default=None,
                    help="override (smoke only)")
    ap.add_argument("--timings", nargs="+", default=None,
                    help="phase 2: override the timings in contention")
    ap.add_argument("--variants", nargs="+", default=None,
                    help="phase 3: override the leaders (timing+rule)")
    ap.add_argument("--force", action="store_true",
                    help="append to --out even if it already has the phase's heading")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rescore", action="store_true",
                      help="re-score the phase's saved fits (npz) with the current "
                           "score.py instead of fitting; tables are appended again, "
                           "marked rescored")
    mode.add_argument("--tables-only", action="store_true",
                      help="print the phase's tables to stdout from the records on "
                           "disk; fits nothing")
    mode.add_argument("--stamp", action="store_true",
                      help="re-score the phase's saved fits and, where every score "
                           "reproduces, write the world fingerprint into records "
                           "made before fingerprints existed; changes no score")
    args = ap.parse_args(argv)
    if args.seeds is None and args.phase != "bgseed":
        args.seeds = 3 if args.phase == "3" else 5
    if args.out is not None and (args.tables_only or args.stamp):
        ap.error("--tables-only and --stamp print to stdout; drop --out")
    global MODE
    MODE = ("rescore" if args.rescore else "tables" if args.tables_only else
            "stamp" if args.stamp else "fit")
    log = lambda m: print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True,
                          file=sys.stderr if MODE == "tables" else sys.stdout)
    if args.phase == "spikiness":
        _append(args.out, spikiness_markdown(spikiness_check()), args.force)
        return
    try:                                    # before any fit, not after
        _check_out(args.out, _title(PHASE_TITLES[args.phase]), args.force)
    except FileExistsError as e:
        ap.error(str(e))
    {"1": phase1, "2": phase2, "3": phase3, "bgseed": phase_bgseed}[args.phase](args, log)


if __name__ == "__main__":
    sys.exit(main())
