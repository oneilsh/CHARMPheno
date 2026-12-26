# A realistic simulator for the gate schedule and the open-time seed

**Date:** 2026-12-26 · **Status:** approved by the maintainer 2026-12-26 ("Make it so"); the builder-check calls and later amendments are agent calls, for the maintainer to check
**Touches:** a new CHARMPheno simulation package and experiment; nothing in a hashed
module; no spark-vi change unless a seed rule wins.
**Follows:** [gate schedule spec](2026-12-25-gate-schedule-clocks-and-background-timing-design.md),
exp [0194](../../experiments/0194-gate-schedule-simulator.md) (whose refit decision is
held until this simulator has run).

## Intent and why

The first simulator (spark-vi `examples/dag_gated_schedule_sim.py`, exp 0194) has two
kinds of problems. Its world is too tidy:

- parents' words never overlap their children's or the common words;
- the DAG is 19 nodes deep 3;
- no block ever died;
- recovery moves in steps of one planted word.

Its comparison is narrow:

- `start` vs `after_leaves` was clear on leakage and unclear on recovery;
- a late background confounds timing with the corpus-count seed;
- the open-time seed rule was never varied.

The questions it can't answer are the ones the maintainer now cares most about:

1. **Background timing.** Is `start` or `after_leaves` better, really, and is `last`
   (the background as the level above the root) worse once the world is realistic?
2. **Which open-time seed?** It decides how a newly opened parent competes for the
   words its children share against words common to everyone. The maintainer's target
   for where words end up:
   - words common to all children belong to the parent;
   - a word typical of one child stays with that child;
   - in between is split softly.

   Seeds matter (unseeded parents died), but the choice between sensible seeds
   moved own-code identity by only a few points (balanced vs subtree mean, insight
   0104, exp 0160).

The simulator must be realistic enough that its ranking has a chance of holding on real
data, without any new extraction from the workspace. Interpretability matters as much
as readout accuracy, so the scores are about where words land, not prediction.

## Goals

- A generator whose structure comes from real, public, disclosure-cleared sources:
  - the DAG and node sizes from the published AllOfUs-on-Mondo usage export;
  - common and comorbid codes from the public Hugging Face LDA topics (`oneilsh/lda_pasc`).
- Planted node topics whose truth is known per token, covering:
  - shared layers down each line of descent;
  - partly shared sibling concepts;
  - one-child concepts;
  - overlap with common codes;
  - comorbidity between branches.
- Continuous scores of where each kind of planted word lands.
- A phased comparison of background timing × open-time seed rule, with seed replicates
  and a pass rule committed before the run.

## Non-goals

- Re-deciding the prior (ADR 0062), the gate, or the readout.
- Multi-domain realism (measurement, drug, gene). One domain (conditions) first.
- Predicting real-data numbers. The simulator ranks variants; a real refit confirms.
- Re-litigating the per-block clock. It stays a minor arm (0194: it did little alone).

## Anti-goals

- **Circularity.** Nothing generated comes from our own fitted models: not the
  dashboard demo topics, nor any CHARMPheno run. Our dashboard topics may serve only as
  a check that the Hugging Face topics are in a plausible range of spikiness.
- **Tuning the world until a favourite variant wins.** The world's knobs are fixed, or
  swept on a pre-stated grid, before the comparison runs.
- **Patient-level or workspace data.** Every input is public or already
  disclosure-cleared, and outputs are synthetic.

## Constraints

- **spark-vi stays domain-neutral.** This simulator uses Mondo, OMOP and clinical topic
  data, so it lives in CHARMPheno (a new package, e.g. `analysis/sim/`, with its
  tests).
- **The new seed rule lives in CHARMPheno for now.** The intersection rule is
  implemented as a subclass of the vendored `DagGatedOnlineLDA` that overrides how a
  late block is seeded at opening. It goes upstream only if it wins.
- **The engine options come from spark-vi PR #30** (`background_open`, `clock`), so
  the simulator runs after that PR is merged and vendored (gate-schedule plan Task 4).
- **Large public inputs are not committed.** Each is fetched into `data/cache/` by a
  script:
  - The usage export (12 MB): `git show origin/claude/mondo-usage-dashboard:mondo-usage-dashboard/mondo_usage.json`.
  - The Hugging Face β: `scripts/fetch_lda_beta.py` already writes `data/cache/lda_beta_topk.parquet`; `scripts/build_sim_beta_npz.py` adds usage shares.

  The repo's 1 MB and data-file hooks stay satisfied.
- **Laptop budget.** One fit should take about 2 minutes or less, and the full
  comparison a few hours at most, run in phases. `LocalRunner` with several processes.
- **Minibatch mode with 0190's step settings:** subsampling 0.1, τ₀ 64, κ 0.51, warm 4
  (unless warm is the variable), n_bg and tpn scaled with the world, and the Perks
  prior η = 1/V.

## Approaches considered

- **A. A richer synthetic world from scratch.** Cheap and fully controllable, but its
  realism is whatever we guess.
- **B. Synthetic, with structure calibrated to public real sources (chosen).** The
  truth stays known and the runs stay local. The structure (DAG, size skew, common-code
  topics, co-occurrence of conditions) is measured, not guessed.
- **C. Semi-synthetic on real records.** Known signals are planted into real patients.
  The most realistic, but cluster-only, hours per fit, and harder to keep egress-safe.
  Kept as a later confirmation step if B's results are surprising.

Seed rules considered for the comparison:

- **Balanced** (today, `mode="balanced"`): equal-weight mean of the children's subtree
  distributions, plus the node's own documents, minus descendants' own codes.
- **Subtree mean** (`mode="subtree"`): the documents' mean. Weights children by size.
- **Intersection:** at opening, the parent's seed is the per-word minimum of its
  children's current topic rows, renormalised.
  - Parameter-free.
  - Uses the topics already cleaned by competition.
  - Known weaknesses: it is noisy early under minibatches; a single-child parent opens
    as a copy of its child; parent-only documents' words come only from the fit.

  It is included to test whether a rule tied to "what children share" beats balanced.

Rejected after discussion:

- a rate-contrast seed (strips common words that genuinely belong to a parent);
- a model-residual seed (strips the shared layer the children already took);
- a filter per contamination case (complex without being principled).

## Decisions made

### World

- **DAG.** A sub-DAG of the usage export (9,928 Mondo nodes with parents and depth),
  pruned with the real node-set rules: support threshold, transitive reduction,
  single-child splice, via `spark_vi.dag.nodeset.fit_node_set` on synthetic labels.
  - Size: a few hundred kept nodes, sampled as several whole top-level branches.
  - The branches are chosen so the kept height distribution resembles the real node
    set's shape (heights to about 8–10, a realistic share of nodes with more than one
    parent).
- **Node sizes.** Patients are sampled in proportion to the usage counts. Note: the
  export's meta says "distinct persons" attributed to each person's most specific term,
  while its README describes diagnosis counts; either way they serve as relative sizes.
  Small cells are binned (see the export's own description), and the counts are scaled
  down to the laptop corpus.
  - Closure support is then the sum over the subtree, as in the real data.
  - The scale-down keeps the real skew: many nodes near the threshold, a few huge.
- **Common and comorbid codes.** Each document's background is a mixture of Hugging
  Face topics (Dirichlet proportions; topic prevalence from their usage shares), so
  code-level comorbidity is built in.
- **Vocabulary.** One vocabulary, about V = 2,000–5,000 concepts: the concepts with the
  most Hugging Face mass, plus every concept the planted node topics use.
- **Node topics, in the same concept space:**
  - A node's specific concepts are its real mapped codes (the usage export lists each
    node's OMOP standard concepts). Each node gets at least a few, padded from the
    concepts nearest it in the Hugging Face topics when it has too few.
  - **Shared layer.** Each interior node also has a layer drawn by every document in
    its subtree: concepts drawn from the Hugging Face topics its descendants' codes load
    on, so the layer looks like a real family's common workup.
  - **Partly shared.** Some concepts are given to a random subset of a parent's
    children.
  - **Overlap.** By construction, some node concepts also carry background mass.
- **Labels.**
  - A document's labels are drawn from the node sizes.
  - Interior-only documents arise naturally where counts are attributed to interior
    terms.
  - Co-occurrence of conditions follows the Hugging Face topics: nodes whose codes load
    on the same topics are more likely to co-occur.
  - The multi-label rate is **swept**: 0%, 15%, 30%.
- **Document length:** a skewed distribution with a median of roughly 50–80 codes,
  swept if it matters. Committed figures: dashboard `corpus_stats.json`, about 80 codes
  per document; real minimum length 10.
- **Token sources are recorded.** Every token's generating source (a background topic,
  a node's specific concepts, a node's shared layer, a partly shared set) is kept with
  the document, so the scores can attribute tokens to sources.

### Scores (per fit)

After the fit, run one inference pass over the documents with the final model and
attribute each token's responsibility to blocks. Then compute:

- **Leak:** the share of background-generated tokens attributed to node blocks.
- **Shared-layer capture:** for each interior node, the share of its shared-layer tokens
  attributed to its own block, as opposed to its descendants or the background.
  Reported by height, and for parents with and without documents of their own.
- **Specific capture:** for each node, the share of its specific tokens attributed to
  its own block (leaves and interior separately).
- **Soft split:** for partly shared concepts, the share attributed to the parent against
  the children that carry them. Reported as a distribution, with no target.
- **Distance:** the Jensen-Shannon divergence between each block's normalised data row
  (λ − η) and its planted distribution, by height.
- **Starved blocks:**
  - blocks the production flat-block rule would drop (`nodeStatistics` /
    `dropUnsupportedNodes` with the 0190 settings);
  - blocks with data mass < 1.

### Comparisons (phased)

- **Phase 1, headline:** background timing `start` / `after_leaves` / `last` × seed
  rule `balanced`, global clock. 5 seeds, at a 15% multi-label rate.
- **Phase 2, seed rule:** `balanced` / `subtree` / `intersection` × the timings still in
  contention after phase 1. 5 seeds.
- **Phase 3, robustness:** the phase-2 leaders × multi-label rate 0/15/30% ×
  iterations per level 1/2/4. 3 seeds.
- **Pairing.** Within a seed, every variant shares the corpus.
- **Spikiness check.** Before phase 1, compare the Hugging Face topics' concentration
  (top-10 mass, entropy) with the dashboard demo topics'. Record it; don't tune on it.

### Pass rule (pre-registered in the experiment doc before phase 1)

A variant beats its baseline (`start` + `balanced`) if all of these hold:

- the mean paired difference in **leak** or **shared-layer capture** exceeds 2
  standard deviations **of the paired difference** over seeds (not of the baseline);
- specific capture at the leaves does not fall by more than 1 paired standard
  deviation;
- starved blocks do not rise.

Ties and near-ties favour the simpler option: `start` over `after_leaves` over `last`,
and `balanced` over a new rule.

### Experiment and records

- **Numbering.** A new experiment doc (the next free number) holds the pass rule, the
  world's settings, the spikiness check and each phase's results. 0194's held
  decision is resolved there. The real refit gets its own number when chosen.
- **Committed results.** Results tables and per-node simulator output may be committed
  in full, since they are synthetic. The inputs stay uncommitted and fetched.

## Calls made after the builder check (mine; check these)

The maintainer asked for the build to go ahead without a further round of questions,
so each of these is my call.

1. **Node-topic structure.**
   - A node's planted distribution has three parts:
     - its specific concepts, 60% of its mass;
     - its shared layer, 30% (interior nodes only; for a leaf this mass goes to specific);
     - partly shared sets it belongs to, 10%.
   - Within each part, weights are Dirichlet(1) over its concepts, so moderately spiky.
   - **Amended after review.** A labelled document's disease tokens go half to the label
     node's whole distribution and half to its ancestors' shared layers, weighted by
     2^−(distance upward) and normalised.
     - Why: an equal split over real Mondo closures (median 5 nodes) left only 19% of
       disease tokens specific to the label, and gave top-level roots a large share.
     - A multi-label document splits its disease tokens equally across its labels.
   - **Overlap.** A node concept is "common" if it is in the top 500 of the
     Hugging Face mass. About a third of node concepts are, by construction where
     needed. This is a fixed world.
   - **One swept knob.** The shared layer's share is swept {15%, 30%, 45%} in phase 3,
     so the result's sensitivity to the main realism lever is measured, not tuned.
2. **Unlabelled documents and what the fit sees.**
   - 50% of documents are unlabelled (background only), matching a whole-population
     background.
   - The fit gets the true labels: no noise, no leakage strip. This simulator is about
     the schedule, not label quality.
   - Interior-only documents carry their interior labels only.
3. **Verdicts.**
   - **Win condition.** A variant wins if leak or shared-layer capture improves by more
     than 2 paired standard deviations, *and* the other does not worsen by more than 1
     paired standard deviation, *and* leaf specific capture does not fall by more than 1
     paired standard deviation, *and* starved blocks do not rise.
   - **Phase 2 baseline.** The baseline is `balanced` within the same timing.
   - **Still in contention after phase 1:**
     - `start`, as the baseline;
     - any timing that wins;
     - any timing within 1 paired standard deviation of the best timing on both scores.

     At most two timings go on.
   - **Multiplicity.** None is applied beyond the 2-sd bar and the requirement to hold on
     the other scores. It is a ranking device, not a hypothesis test, and the doc says
     so.
4. **Which spark-vi.** Until PR #30 is merged and vendored, the simulator runs against
   the spark-vi clone on branch `claude/gate-schedule-options` (PYTHONPATH). After
   vendoring it runs against `spark-vi/` unchanged; the API is the same.
5. **Intersection seed as an in-fit hook.**
   - **Mechanism.** A CHARMPheno subclass overrides the opening step's seeding for newly
     opened node rows.
   - **Seed row.** For each newly opened block: the per-word minimum, over its
     children, of their normalised data rows (λ − η), renormalised.
   - **Mass.** The same mass every open-time seed gets today: the mean mass of the open
     node rows. Only the shape differs from balanced, so seed strength is not confounded.
   - **Children.** A multi-parent child contributes its row to each parent. Children
     always open before their parents (height ordering), so none is closed.
   - **A single-child parent** opens as a copy of its child, and that case is recorded.
   - **Leaves and the background** keep their current seeds.
6. **Vocabulary coverage.**
   - Every planted node concept is in the vocabulary regardless of Hugging Face mass, so
     "real mapped codes" always hold.
   - Padding applies only to nodes with fewer than 3 mapped concepts. They take the
     concepts that co-load most with their family on Hugging Face topics.
   - Branches are chosen among those with good coverage.
   - The experiment doc reports the share of node concepts that also carry Hugging Face
     mass.
7. **Support threshold at laptop scale.**
   - The corpus is about 30,000 documents.
   - The threshold is chosen so the chosen branches keep about 200–400 nodes after the
     real prune and splice (expect about 15–30 documents).
   - It is stated in the experiment doc and fixed across variants.

## Left to the builder

- Package layout and module split. Generator, world calibration and scoring should be
  separable and unit-tested on tiny worlds.
- How branches are chosen to match the real height shape; the exact laptop scale (nodes,
  documents, V, n_bg). Report the per-fit wall time and keep within budget.
- The Dirichlet concentrations for the background mixture and for node vs background
  share per document. Choose values that give a plausible share of disease-specific
  tokens, state them, and keep them fixed across variants.
- How "nodes whose codes load on the same Hugging Face topics" is turned into
  co-occurrence probabilities.
- The token-attribution pass: `infer_local` or a variant of `local_update` that keeps
  per-token responsibilities.
- Whether phase 3's iterations-per-level arm needs its own pass rule (default: same rule).
