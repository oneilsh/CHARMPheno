"""Fit one variant of the realistic gate-schedule simulator.

A variant is a background timing x an open-time seed rule
([the spec](../../docs/superpowers/specs/2026-12-26-realistic-gate-schedule-simulator-design.md),
"Approaches considered" and call 5):

- timing (`DagGatedOnlineLDA.set_gate_schedule(background_open=...)`): `start`,
  `after_leaves` or `last`;
- seed rule: `balanced` and `subtree` (`gated_init.leaves_first_seeds(mode=...)`), or
  `intersection` (`IntersectionSeedLDA`, below);
- background seed (`bg_seed`, exp 0196): `random` (the engine's random rows, today) or
  `corpus` (`CorpusBackgroundMixin`, below: the background starts at the corpus word
  counts). `corpus` is only defined under `start`.

The two options this needs (`set_gate_schedule(background_open=...)` and
`leaves_first_seeds(background=...)`) exist only on spark-vi PR #30 (branch
`claude/gate-schedule-options`) until it is merged and vendored, so run against that
clone (`run.py`, "Running"); `run_variant` raises naming PR #30 when they are missing.

Every rule seeds the leaves the same way (their `leaves_first_seeds` rows, applied at
iteration 0 through `init_seed`) and, under a late background, the background rows the
same way (all documents' word counts, from `open_seed`). The intersection rule takes
the `balanced` seeds for those, and replaces only the node rows at opening.

`own_idx` is never passed. In production `mode="balanced"` subtracts, for each
descendant, the source codes in its Mondo label's cross-references (`own_idx`); this
simulator's documents are bags of planted concept tokens, with no channel for those
codes separate from the tokens, so there is nothing to subtract and the balanced seed
is the equal-weight mean of the children's subtree distributions plus the node's own
documents (those whose frontier holds the node).

Settings follow the plan's Global Constraints: alpha 0.5, eta = 1/V, one topic per node,
`n_bg` from `world.lay`, minibatch SVI (`mini_batch_fraction=0.1`, tau0 = 64,
kappa = 0.51) under `LocalRunner(processes=0)`, warm 4, and `warm x levels + 60`
iterations, where levels counts the gate rounds (node heights 0..H, plus the
background's own round under `last`).
"""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass, field

import numpy as np

from spark_vi.core import LocalRunner, VIConfig
from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
from spark_vi.models.topic.gated_init import leaves_first_seeds

TIMINGS = ("start", "after_leaves", "last")
SEED_RULES = ("balanced", "subtree", "intersection")
BG_SEEDS = ("random", "corpus")
# The `t` the corpus background seed passes to `_seed_rows`, which seeds its jitter RNG
# from `random_seed * 1_000_003 + t + 7`. The leaf seed uses t = -1 and the open-time
# seeds t = gate_iter >= 0, so t = -2 gives the background its own jitter stream.
BG_SEED_T = -2
ALPHA = 0.5
MB_FRACTION = 0.1
TAU0 = 64.0
KAPPA = 0.51
POST_GATE_ITERS = 60
GATE_OPTIONS_PR = ("spark-vi PR #30 (gate-schedule options, branch "
                   "claude/gate-schedule-options)")


def gate_options_available() -> bool:
    """Whether the spark-vi on the path has the two options `run_variant` uses:
    `DagGatedOnlineLDA.set_gate_schedule(background_open=...)` and
    `leaves_first_seeds(background=...)` (module docstring). Read from the current
    module-level names, so a test can stand in an older signature."""
    return ("background_open" in inspect.signature(
                DagGatedOnlineLDA.set_gate_schedule).parameters
            and "background" in inspect.signature(leaves_first_seeds).parameters)


class IntersectionSeedLDA(DagGatedOnlineLDA):
    """`DagGatedOnlineLDA` whose node blocks open on what their children share.

    When a node block opens (a gate-schedule round reaches its height), its row is set
    to the per-word minimum, over the node's children, of the children's normalised
    data rows (lambda - eta, each summed over the child's block and normalised to sum
    to 1), renormalised, and placed at the same mass every open-time seed gets in the
    base rule: eta + mass * shape, with mass the mean row mass of the node rows that
    were open before this step (`_gate_step`'s `ref`).

    Why the minimum. The parent's block should hold the stratum its children share
    (a shared-layer word is in every child's row; a child-specific word is in one).
    The elementwise minimum keeps a word only to the extent every child uses it, so it
    is an "intersection" of the children's topics. It reads the children's current
    rows, already cleaned by competition with each other and the background, rather
    than raw document counts, and it has no parameter. Only the shape differs from
    the balanced seed; the mass is the same, so seed strength is not confounded.

    Known weaknesses (spec, "Approaches considered"):
    - under minibatch SVI the children's rows are noisy after a few iterations, and a
      minimum of noisy rows is biased low, toward words that happen to be large in
      every child's current estimate;
    - a single-child parent opens as a copy of its child (the minimum over one row),
      so the two blocks start identical and only the gate (the parent-only documents)
      can separate them; `intersection_log` records each such opening;
    - a parent's words that occur only in its own (parent-only) documents get no seed
      mass; they come only from the fit.

    Children are the layout's children (`lay.children`, from the engine parents), so a
    multi-parent child contributes its row to each of its parents. A child is always
    open when its parent opens (its height is strictly lower). Rows other than the
    newly opened node rows are exactly the base rule's: the leaves keep `init_seed`,
    and a late background keeps `open_seed`'s background rows.

    With one topic per node (`tpn = 1`) the seed is placed without the base rule's
    multiplicative jitter, which exists only to break ties between the topics of one
    block; with `tpn > 1` the base rule's jitter is applied. If the children's
    supports are disjoint (the minimum is zero everywhere) the node keeps the base
    rule's seed, and the opening is logged with `fallback=True`.

    Single-domain only (one vocabulary).
    """

    def __init__(self, *args, **kw):
        if kw.get("domains") is not None:
            raise NotImplementedError("IntersectionSeedLDA is single-domain only")
        super().__init__(*args, **kw)
        self.intersection_log: list[dict] = []

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("intersection_log", None)           # driver-only, like the seeds
        return state

    def _gate_step(self, global_params, new_lam):
        """The base step (freeze closed rows, advance the round, base seeds), then
        the newly opened node rows replaced by their intersection seed. The base
        step's lambda is the post-update lambda the base rule seeds against: the
        children's rows (open) are this step's update, and the reference rows (node
        rows open before this step) are untouched by its seeding."""
        out = super()._gate_step(global_params, new_lam)
        t = int(global_params["gate_iter"])
        open_before = np.asarray(global_params["gate_open_at"]) >= 0
        newly = np.asarray(out["gate_open_at"]) == t + 1
        newly[:self.lay.n_bg] = False
        if not newly.any():
            return out
        lam = np.array(out["lambda"], dtype=np.float64, copy=True)
        ref = open_before.copy()
        ref[:self.lay.n_bg] = False
        if not ref.any():
            ref = open_before
        mass = float(lam[ref].sum(axis=1).mean())
        eta = float(self.eta)
        data = np.clip(lam - eta, 0.0, None)
        tpn = self.lay.tpn
        rng = np.random.default_rng(
            (int(self.random_seed or 0) * 1_000_003 + t + 7) % (2 ** 32))
        for u in self.lay.nodes:
            rows = self.lay.block[u]
            if not newly[rows[0]]:
                continue
            kids = self.lay.children.get(u, [])
            rec = {"t": t + 1, "node": u, "n_children": len(kids),
                   "single_child": len(kids) == 1, "fallback": False}
            if kids:
                shape = None
                for c in kids:
                    d = data[self.lay.block[c]].sum(axis=0)
                    d = d / d.sum() if d.sum() > 0 else d
                    shape = d if shape is None else np.minimum(shape, d)
                tot = shape.sum()
            else:
                tot = 0.0
            if tot <= 0:
                rec["fallback"] = True                # keep the base rule's seed
            else:
                shape = shape / tot
                for k in rows:
                    jit = rng.gamma(100.0, 1.0 / 100.0, size=shape.shape) if tpn > 1 else 1.0
                    lam[k] = eta + mass * shape * jit
            self.intersection_log.append(rec)
        out["lambda"] = lam
        return out


class CorpusBackgroundMixin:
    """Seed the background rows at iteration 0 with the corpus word counts.

    Mixed in ahead of `DagGatedOnlineLDA` (or `IntersectionSeedLDA`); takes the corpus
    counts as `bg_corpus` ((V,), the summed word counts of every document) and
    overrides only `initialize_global`: the base initialisation (random
    Gamma(100, 1/100) lambda, then the leaf rows set from `init_seed`), then each
    background row replaced by

        eta + mass * (bg_corpus / sum(bg_corpus)) * jitter_k,

    with `mass` the mean row mass of the seeded leaf rows and `jitter_k` an independent
    gamma(100, 1/100) draw per entry of row k. It reuses the engine's `_seed_rows`
    with `ref` = the leaf rows, so the mass rule is the one every seed in the engine
    uses: a seeded row is placed at the mean mass of the node rows open when it is
    seeded (at iteration 0 those are the leaves, just seeded). Every other row is the
    base initialisation, byte for byte.

    Why (the maintainer's hypothesis, exp 0196). The leaves start at their own
    documents' word counts, which are full of the codes common to everyone, while the
    background starts nearly flat (random rows, jitter only). In the first steps a
    leaf topic therefore out-scores the background on the common words and can claim
    them before the background has learned them. Starting the background at the
    corpus average, at the same mass as the leaves, puts it on equal footing for those
    words from the first step. The symmetry breaking between background rows is
    unchanged: near-identical rows separated by multiplicative jitter (today they are
    the flat random rows; here the corpus row times independent jitter). Only the
    mean moves.

    Only meaningful when the background is open from iteration 0
    (`background_open="start"`); under a late background the engine already seeds it
    at opening with the same corpus counts (`open_seed`), and `run_variant` refuses
    the combination. Requires a leaf `init_seed` (the mass reference). Single-domain
    only.
    """

    def __init__(self, *args, bg_corpus=None, **kw):
        if kw.get("domains") is not None:
            raise NotImplementedError("CorpusBackgroundMixin is single-domain only")
        super().__init__(*args, **kw)
        c = np.asarray(bg_corpus, dtype=np.float64)
        if c.shape != (self.V,) or not (c >= 0).all() or c.sum() <= 0:
            raise ValueError(f"bg_corpus must be ({self.V},) non-negative counts with "
                             f"positive sum")
        self._bg_corpus = c

    def __getstate__(self):
        state = super().__getstate__()
        state["_bg_corpus"] = None            # driver-only, like the engine's seeds
        return state

    def initialize_global(self, data_summary):
        gp = super().initialize_global(data_summary)
        n_bg = self.lay.n_bg
        if n_bg == 0:
            return gp
        if self.gate_warm <= 0 or self._init_seed is None:
            raise ValueError("the corpus background seed needs the gate schedule with "
                             "a leaf init_seed (its mass reference)")
        if getattr(self, "background_open", "start") != "start":
            raise ValueError("the corpus background seed is defined only under "
                             "background_open='start'")
        leaves = np.asarray(gp["gate_open_at"]) == 0
        leaves[:n_bg] = False
        bg = np.zeros(self.K, dtype=bool)
        bg[:n_bg] = True
        seed = np.zeros((self.K, self.V))
        seed[:n_bg] = self._bg_corpus
        gp["lambda"] = self._seed_rows(gp["lambda"], bg, seed, ref=leaves, t=BG_SEED_T)
        return gp


class CorpusBackgroundLDA(CorpusBackgroundMixin, DagGatedOnlineLDA):
    """`DagGatedOnlineLDA` with the corpus-seeded background (`CorpusBackgroundMixin`)."""


class CorpusBackgroundIntersectionLDA(CorpusBackgroundMixin, IntersectionSeedLDA):
    """`IntersectionSeedLDA` with the corpus-seeded background."""


def model_class(seed_rule: str, bg_seed: str = "random"):
    """The engine class a variant fits with (also what `run.rebuild_fit` rebuilds)."""
    inter = seed_rule == "intersection"
    if bg_seed == "corpus":
        return CorpusBackgroundIntersectionLDA if inter else CorpusBackgroundLDA
    return IntersectionSeedLDA if inter else DagGatedOnlineLDA


def corpus_counts(docs, V: int) -> np.ndarray:
    """(V,) summed word counts of every document (float64; the counts are integers, so
    this equals the engine's `all_documents_counts`, the late background's seed)."""
    c = np.zeros(V, dtype=np.float64)
    for d in docs:
        np.add.at(c, np.asarray(d.indices, dtype=np.int64),
                  np.asarray(d.counts, dtype=np.float64))
    return c


@dataclass
class FitResult:
    """One fitted variant: the final `global_params`, the fitted `model` (with its
    schedule state and, for the intersection rule, `intersection_log`), `wall_s` (the
    fit's wall time, seeds included), the iteration count and the settings used."""
    global_params: dict
    model: DagGatedOnlineLDA
    wall_s: float
    iters: int
    settings: dict = field(default_factory=dict)


def gate_levels(lay, timing: str) -> int:
    """The number of gate rounds: node heights 0..H, plus the background's own round
    under `last` (with a background). Mirrors `set_gate_schedule`'s `_gate_H + 1`."""
    H = max((lay.height(u) for u in lay.nodes), default=0)
    return H + 1 + (1 if timing == "last" and lay.n_bg > 0 else 0)


def default_iters(lay, timing: str, *, warm: int) -> int:
    """`warm x levels + 60` (plan, Global Constraints)."""
    return warm * gate_levels(lay, timing) + POST_GATE_ITERS


def _check_variant(timing, seed_rule, bg_seed):
    if timing not in TIMINGS:
        raise ValueError(f"timing must be one of {TIMINGS}, got {timing!r}")
    if seed_rule not in SEED_RULES:
        raise ValueError(f"seed_rule must be one of {SEED_RULES}, got {seed_rule!r}")
    if bg_seed not in BG_SEEDS:
        raise ValueError(f"bg_seed must be one of {BG_SEEDS}, got {bg_seed!r}")
    if bg_seed == "corpus" and timing != "start":
        raise ValueError(f"bg_seed='corpus' is defined only under timing 'start' (a "
                         f"late background is already corpus-seeded at opening), got "
                         f"{timing!r}")
    if not gate_options_available():
        raise RuntimeError(
            f"the spark-vi on PYTHONPATH lacks set_gate_schedule(background_open=) / "
            f"leaves_first_seeds(background=): needs {GATE_OPTIONS_PR}. Put that "
            f"clone on PYTHONPATH (analysis/sim/run.py, 'Running').")


def build_model(world, *, timing: str, seed_rule: str, clock: str = "global",
                warm: int = 4, seed: int, bg_seed: str = "random"):
    """The model `run_variant` fits, with its gate schedule set, and the settings
    record. Returns `(model, settings)`."""
    _check_variant(timing, seed_rule, bg_seed)
    lay, V = world.lay, world.V
    eta = 1.0 / V
    mode = "subtree" if seed_rule == "subtree" else "balanced"
    open_seed, init_seed = leaves_first_seeds(
        world.docs, lay, V, mode=mode, leaves=True, background=(timing != "start"))
    cls = model_class(seed_rule, bg_seed)
    kw = {"bg_corpus": corpus_counts(world.docs, V)} if bg_seed == "corpus" else {}
    model = cls(lay, V, alpha=ALPHA, eta=eta, random_seed=seed, **kw)
    model.set_gate_schedule(warm, open_seed=open_seed, init_seed=init_seed,
                            clock=clock, background_open=timing,
                            tau0=TAU0, kappa=KAPPA)
    assert model._gate_H + 1 == gate_levels(lay, timing)
    settings = dict(timing=timing, seed_rule=seed_rule, clock=clock, warm=warm,
                    seed=seed, alpha=ALPHA, eta=eta, tpn=lay.tpn, n_bg=lay.n_bg,
                    mini_batch_fraction=MB_FRACTION, tau0=TAU0, kappa=KAPPA,
                    seed_mode=mode, bg_seed=bg_seed)
    return model, settings


def run_variant(world, *, timing: str, seed_rule: str, clock: str = "global",
                warm: int = 4, seed: int, iters: int | None = None,
                bg_seed: str = "random") -> FitResult:
    """Fit `world` under one variant (module docstring). `seed` drives the model's
    random lambda, its seed jitter and the minibatch draws. `bg_seed="corpus"` starts
    the background at the corpus word counts (`CorpusBackgroundMixin`; `start` only)."""
    _check_variant(timing, seed_rule, bg_seed)
    if iters is None:
        iters = default_iters(world.lay, timing, warm=warm)
    t0 = time.perf_counter()
    model, settings = build_model(world, timing=timing, seed_rule=seed_rule,
                                  clock=clock, warm=warm, seed=seed, bg_seed=bg_seed)
    config = VIConfig(max_iterations=iters, mini_batch_fraction=MB_FRACTION,
                      learning_rate_tau0=TAU0, learning_rate_kappa=KAPPA,
                      random_seed=seed)
    result = LocalRunner(model, config, processes=0).fit(world.docs)
    wall = time.perf_counter() - t0
    return FitResult(global_params=result.global_params, model=model, wall_s=wall,
                     iters=iters, settings=settings)
