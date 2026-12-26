"""Fit one variant of the realistic gate-schedule simulator.

A variant is a background timing x an open-time seed rule
([the spec](../../docs/superpowers/specs/2026-12-26-realistic-gate-schedule-simulator-design.md),
"Approaches considered" and call 5):

- timing (`DagGatedOnlineLDA.set_gate_schedule(background_open=...)`): `start`,
  `after_leaves` or `last`;
- seed rule: `balanced` and `subtree` (`gated_init.leaves_first_seeds(mode=...)`), or
  `intersection` (`IntersectionSeedLDA`, below).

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


def run_variant(world, *, timing: str, seed_rule: str, clock: str = "global",
                warm: int = 4, seed: int, iters: int | None = None) -> FitResult:
    """Fit `world` under one variant (module docstring). `seed` drives the model's
    random lambda, its seed jitter and the minibatch draws."""
    if timing not in TIMINGS:
        raise ValueError(f"timing must be one of {TIMINGS}, got {timing!r}")
    if seed_rule not in SEED_RULES:
        raise ValueError(f"seed_rule must be one of {SEED_RULES}, got {seed_rule!r}")
    if not gate_options_available():
        raise RuntimeError(
            f"the spark-vi on PYTHONPATH lacks set_gate_schedule(background_open=) / "
            f"leaves_first_seeds(background=): needs {GATE_OPTIONS_PR}. Put that "
            f"clone on PYTHONPATH (analysis/sim/run.py, 'Running').")
    lay, V = world.lay, world.V
    if iters is None:
        iters = default_iters(lay, timing, warm=warm)
    eta = 1.0 / V
    t0 = time.perf_counter()
    mode = "subtree" if seed_rule == "subtree" else "balanced"
    open_seed, init_seed = leaves_first_seeds(
        world.docs, lay, V, mode=mode, leaves=True, background=(timing != "start"))
    cls = IntersectionSeedLDA if seed_rule == "intersection" else DagGatedOnlineLDA
    model = cls(lay, V, alpha=ALPHA, eta=eta, random_seed=seed)
    model.set_gate_schedule(warm, open_seed=open_seed, init_seed=init_seed,
                            clock=clock, background_open=timing,
                            tau0=TAU0, kappa=KAPPA)
    assert model._gate_H + 1 == gate_levels(lay, timing)
    config = VIConfig(max_iterations=iters, mini_batch_fraction=MB_FRACTION,
                      learning_rate_tau0=TAU0, learning_rate_kappa=KAPPA,
                      random_seed=seed)
    result = LocalRunner(model, config, processes=0).fit(world.docs)
    wall = time.perf_counter() - t0
    settings = dict(timing=timing, seed_rule=seed_rule, clock=clock, warm=warm,
                    seed=seed, alpha=ALPHA, eta=eta, tpn=lay.tpn, n_bg=lay.n_bg,
                    mini_batch_fraction=MB_FRACTION, tau0=TAU0, kappa=KAPPA,
                    seed_mode=mode)
    return FitResult(global_params=result.global_params, model=model, wall_s=wall,
                     iters=iters, settings=settings)
