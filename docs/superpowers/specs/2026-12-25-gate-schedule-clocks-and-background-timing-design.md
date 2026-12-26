# Gate schedule: per-block step clocks and background timing

**Date:** 2026-12-25 · **Status:** draft for the maintainer's approval
**Touches:** spark-vi (`DagGatedOnlineLDA` gate schedule, upstream PR), the fit
driver's flags, one or two refits against exp 0190.

## Intent and why

The leaves-first schedule opens node blocks one height level at a time (4
iterations per level, the full gate from iteration 56 in 0190). Two asymmetries
in it may shape which codes each topic ends up with:

1. **Late openers learn slowly.** The stochastic step size is one global number,
   ρ_t = (τ₀ + t + 1)^(−κ) (`spark_vi/core/loop.py`). With τ₀ = 64 and κ = 0.51, a
   block that opens at iteration 56 starts at ρ ≈ 0.087 instead of 0.12, and keeps
   shrinking. Interior nodes are the late openers, and they have to win codes back
   from children that are already sharp.
2. **The background is always open.** Background topics are available to every
   document from iteration 0, while a patient's interior nodes (and any comorbid
   interior node) open later. Until they do, their codes have only the leaves or
   the background to go to. The background is the always-available sink.

The maintainer wants to know what these do to topic quality (descriptions,
starvation, parent topics) and readouts. Interpretability matters as much as
readout accuracy.

## Goals

- **Per-block step clocks.** A block's step size runs on its own clock, started
  when the block opens: ρ_k,t = (τ₀ + (t − t_open,k) + 1)^(−κ). Settled blocks keep
  their shrinking step; a newly opened block starts large.
- **Background timing.** The background block can open (a) from iteration 0 (today),
  (b) after the leaf round, or (c) last, after the root level.
- Learn what each does **on the synthetic planted DAG first** (minutes, the truth
  known), then on the real data with one or two refits paired against 0190 (same
  documents).

## Non-goals

- Restarting step sizes for the whole model in rounds (warm restarts). It re-boosts
  settled blocks every round, which is the churn the per-block clock avoids. Out
  of scope; revisit only if the simulator shows a reason.
- Freezing lower layers once a parent opens. It would stop the parent stripping
  the shared codes back from its children (the reason children stay open today).
- Changing the prior (ADR 0062), the gate itself, or the readout.

## Anti-goals

- The production gate must stay byte-identical when the new options are off: same
  λ, same results, no cache key change (`spark_vi/dag/ops.py` untouched).
- No variant is adopted on readout accuracy alone; descriptions and kept nodes
  weigh equally.

## Approaches considered

- **Per-block clock, block's own opening only (chosen).** Each block gets exactly
  one large-step phase, when it opens. When a parent opens it moves fast and its
  children slowly, so the parent takes up the shared codes and the children release
  them gradually. That is the intended asymmetry: the newcomer catches up, and the
  settled blocks don't churn.
- **Family bump (option, off by default).** Also give a newly opened block's
  children a moderate step increase, so they renegotiate faster. A deep leaf has up
  to 14 ancestors, so it would get up to 14 bumps. Simulator only, unless it
  clearly wins there.
- **Whole-model rounds with restarts.** Rejected for now (see non-goals).
- **Background timing (a) / (b) / (c).** All three are tried on the simulator.
  Expected trade-off for (c): leaf topics absorb common codes while the background
  is closed. When the background opens it must win them back from incumbents: the
  assignment share depends on the code's share of each row, plus a low-count
  penalty (digamma) and a newcomer's small share in each document. The background
  needs a seed (a block opened onto sharp competitors starts flat and dies, as the
  schedule's docstring records). Option (b) is the milder version.

## Decisions made

- **Background seed when it opens late.** The normalised word counts of all
  training documents (the corpus rate), at the existing open-seed scale (a typical
  open node topic's mass). No scale option: one was built and then removed by the
  maintainer (2026-12-26) as an unneeded hyperparameter. The background is
  then the mean of all documents, as an interior node's seed is the mean of its
  documents.
- **The background's clock** under (b) and (c) starts at its opening, like any block.
- **Documents with no open topic** (all attested nodes still closed, or a labelled
  background document while the background is closed) contribute nothing in that
  round: zero sufficient statistics, no α contribution. This is already how a
  closed block behaves, extended to whole documents.
- **The schedule's length** under (c) grows by one level: the full gate starts at
  `warm × (H + 1)`.
- **Upstream.** spark-vi issue first, then a pull request. The maintainer merges
  (or authorises the merge), then re-vendor. No hashed CHARMPheno module changes.
- **Evaluation measures**, existing instruments only:
  - Simulator: top-word recovery per depth, background words leaked into node rows
    (share of node-row mass on background words), dead or starved blocks.
  - Real data, against 0190: kept nodes and flat blocks before the drop; the
    census (stratum and starved counts); block identity by depth (insight 0104's
    measure); row checks (`row_meaning.py score/compare`: thin rows, hidden words,
    uncoupled rows, paired on shared nodes); background gene carving; readouts
    (detection, ranking, new diagnoses paired by Mondo id); `DOCUMENT SET: MATCHES
    0190`.

## Calls made after the builder check (mine; check these)

1. **The simulator runs in minibatch mode with 0190's step settings.** Full batch
   uses ρ = 1 every iteration (`core/loop.py`), so per-block clocks would change
   nothing there. Settings: τ₀ = 64, κ = 0.51, subsampling 0.1, warm 4, and enough
   documents that a 10% minibatch is meaningful. At least 3 seeds per variant, so
   differences are read against seed noise. The "minutes" estimate is a target,
   not a guarantee.
2. **Clock source: `gate_iter − gate_open_at`**, the schedule's own state, so a
   resumed fit or an iteration with an empty minibatch stays consistent. A block's
   first step after opening uses clock 0, ρ = (τ₀ + 1)^(−κ).
3. **Two independent flags:** `gate_clock: global | block` and `background_open:
   start | after_leaves | last`.
   - Both at their defaults (`global`, `start`) reproduce today, tested
     byte-identical.
   - `block` with `start` differs from today only for blocks opening after
     iteration 0. A test pins that leaf and background rows match the global-clock
     fit while only leaves are open.
4. **`after_leaves` opens the background together with height 1.** It does not add
   a level. `last` adds one level, so the full gate starts at `warm × (H + 1)`.
5. **Documents with no open topic skip the local step entirely** (no CAVI, zero
   statistics, no α contribution), and the runner's corpus and minibatch counts stay
   as they are. The minibatch scale is an estimate of the full-corpus statistics, in
   which these documents also contribute zero, so it stays unbiased. `local_update`
   must not run CAVI on an empty allowed set; a test covers it.
6. **A document attested only at interior nodes has no open topic until its lowest
   attested level opens.** This is how the gate works today; such documents now put
   everything into the background meanwhile. Under `last` and `after_leaves` they sit
   out those rounds. The extended simulator includes some on purpose.
7. **α stays on the global step** (`_gated_alpha_update`), as today.

## Left to the builder

- How the per-block step size reaches `update_global`: today it receives one scalar
  `learning_rate`. Options include passing τ₀ and κ into the model through
  `set_gate_schedule`, or a per-row rate vector from the runner. The model already
  keeps `gate_open_at` per block in `global_params`.
- Whether α (the tied per-node document concentration) follows the per-block clock
  or stays global. Default: stays global, since α is not optimised in production
  (insights 0059–0061).
- How to extend the synthetic example so the variants can be told apart:
  - depth 3 or more;
  - documents labelled at two unrelated nodes (multimorbidity);
  - background words at skewed (Zipf-like) corpus rates, not uniform;
  - a few small nodes near the size threshold.
  The current 7-node example has uniform background words and single labels.
- Flag and front-matter names for the fit driver (e.g. `gate_clock: block`,
  `background_open: start|after_leaves|last`), with the
  defaults reproducing today.
- The simulator's pass criteria, set before running: e.g. a variant is worth a
  refit if it lowers background leakage into node rows or raises interior-node
  recovery without losing leaf recovery.
