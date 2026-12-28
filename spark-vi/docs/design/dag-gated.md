# DAG-gated LDA

## Context

Some corpora come with labels arranged in a directed acyclic graph: diagnosis codes
over a disease ontology, subject headings over a thesaurus. Each document carries
labels at various depths, and an ancestor's label is implied by its descendants'. One
wants topics tied to the labels, so that a node's topics describe the documents in its
subtree, while a shared background absorbs what all documents have in common.
Labeled and partially labeled LDA (Ramage et al., 2009 and 2011) restrict a
document's topics by its flat label set; the DAG-gated model extends the restriction to
a label hierarchy. The method and its evaluation are the subject of a forthcoming
methods paper; this note records what the implementation does and why it is built the
way it is.

## Decision

**The model.** A layout gives every kept non-root node a block of `gateTpn` topics,
plus a background block of `gateNBg` topics. A training document's *frontier* is its
most specific labels; its allowed topics are the background plus the blocks of every
node in the closure of the frontier (the frontier and all its ancestors). Its CAVI runs
over the allowed set only, so every other topic gets zero responsibility and zero
statistics from it. No label enters the likelihood: the supervision is which topics a
document may use. A document with no labels may use only the background. At
deployment, `transform` folds a document in *ungated*, over all $K$ topics, since its
labels are unknown at scoring time. With `gateTpn=0` the model is plain LDA with
$K$ = `gateNBg`. The engine is validated against a collapsed Gibbs sampler of the same
gated model (a test oracle): node placement agrees at every depth.

**One estimator, unsupervised.** `DagGatedLDAEstimator` / `DagGatedLDAModel` wrap the
engine `DagGatedOnlineLDA`. An earlier version co-fitted a supervised head that shaped
the topics toward predicting labels; the shaped topics predicted worse than a head
fitted afterwards on the same document-topic proportions, so the head was removed.
Supervised readouts belong to the application ([two engines](two-engines.md)).

**The user's DAG, the user's ids.** The caller gives the DAG once (`setDag`: a dict,
pandas or Spark DataFrame of `(child, parent)` edges) and an `array<string>` column of
attested labels (`labelsCol`), in their own ids. `fit` learns the node set from the
data (`spark_vi.dag.nodeset`): a node's support is the number of documents whose label
closure contains it; nodes below `minDocsPerNode` are pruned and their labels land on
the nearest kept ancestors; the kept DAG is transitively reduced and single-child
chains are spliced. Dense engine ids and the frontier reduction stay internal, and
every output (`nodeTopics`, `describeNodes`, `nodeStatistics`, ...) is keyed by user id.
Node and term ids are strings: anything else is refused with a hint to cast it, and a
non-string label raises rather than being dropped as unknown. Unknown string labels
are refused or ignored by `unknownLabels`.

**Initialization: random, plus gate seeds.** The gate supplies the identifiability an
anchor-word init gives ungated models, and a DAG variant of
[spectral init](spectral-init.md) was dropped after data-driven seeds matched or beat
it.

**Leaves-first schedule** (`gateWarm`, off by default). In a single round, a parent block can take its
dominant child's vocabulary while a minor child fills with co-occurring material. With
`gateWarm = w`, the gate admits only nodes of height 0 (leaves) for the first $w$
iterations, height $\le 1$ for the next $w$, and so on; height is the longest path
down, so on a multi-parent DAG every child opens before any parent. A closed block's
$\lambda$ is frozen. A block opened onto already sharp competitors starts flat, wins
nothing and decays, so each block is *seeded* when it opens: by default (`balanced`)
an equal-weight mean of its children's normalized subtree term distributions plus a
share for documents labelled at the node itself; optionally leaf blocks start from
their own documents' term counts at iteration 0 (`gateSeedLeaves`). The schedule's
state rides `global_params`, so executors see it and a resumed fit continues it; the
seeds are driver-only. Two experimental options (a simulator comparison found no
gain) change the schedule: `gateClock="block"` runs each block's step size on its own
clock, started when it opens, and `gateBackgroundOpen` delays the background block
(seeded from all documents' counts when it opens) so the node blocks claim their words
before the shared sink exists. A third, `gateBackgroundInit="corpus"`, starts an
iteration-0 background at the corpus average (at the leaves' mean mass), completing
the rule that every block starts at the mean of the documents it serves. The
recommended preset uses it for that consistency; on real data it was a small trade,
not a gain.

**$\alpha$ held fixed by default.** A learned $\alpha$ collapses toward $1/K$, where a
document's words go to its ancestors' and the background's blocks and deep blocks stay
empty. `optimizeDocConcentration=True` learns one $\alpha$ per node block by a Newton
step over the documents' gated sub-simplices (one Dirichlet normalizer per distinct
allowed set; the Hessian in the tied space is small and solved directly). A block no
training document may use has no data and keeps its value.

**Block updates in the M-step.** $\lambda$ takes the plain natural-gradient step. A
node block with no documents in the minibatch gets a rescaled statistic of zero, which
is a legitimate unbiased sample of its target, so it decays toward the prior like any
unsampled topic in SVI; no lazy rule is applied. This differs from the
[STM](stm.md), whose $\Gamma$ and $\Sigma$ targets are ratios that are undefined
without documents and are therefore kept. Blocks closed by the schedule are frozen,
because their zero statistics are structural, not sampled.

**Engineering for large DAGs.**
- A partition's statistics touch only the topics its documents may use, so
  `local_update` returns row-sparse statistics; `combine_stats` takes the row union and
  densifies once it covers more than half of $K$. Values are identical to the dense
  sum.
- Several feature domains (e.g. codes of different kinds) keep one $\lambda$ per
  domain, each normalized on its own (MixEHR-style; Li et al., 2020); the CAVI sees one
  concatenated $\exp E[\log\beta]$.
- `transform` ships $\exp E[\log\beta]$ as a memory-mapped file
  ([broadcasts](broadcasts.md)).

**Without Spark.** `engine="local"` collects the documents once and fits with
`LocalRunner`; the seed pass accepts an RDD or an in-memory iterable and runs the same
accumulation either way. At the engine level the whole fit needs no SparkContext:
`fit_node_set`, `NodeSet.frontier`, `DagLayout`, `leaves_first_seeds`, then
`LocalRunner` over `DagGatedOnlineLDA`. A test runs that recipe in a fresh interpreter
and checks that no SparkContext was started.

## Alternatives considered

- **Keep the supervised head as an option.** A negative result that kept many Params
  on the API.
- **Open blocks by height without seeds.** Late blocks start flat and die.
- **A public layout with engine ids.** Callers would renumber their DAG and reduce
  frontiers themselves; the user-id accessors make it unnecessary.
- **String or integer ids, kept as given.** `1` and `"1"` would be different nodes, at
  a cost in every layer, for no caller that needed it.
- **Lazy updates for absent node blocks' $\lambda$**, as the STM does for $\Gamma$ and
  $\Sigma$. A rarely sampled block would then sit at the value of its last, rescaled
  visit instead of following the SVI average; the zero statistic is the correct sample.

## Consequences

- `DagGatedLDAEstimator.recommended()` is the working preset for deep DAGs and large
  corpora: a wide background (`gateNBg=200`), $\alpha = 0.5$ fixed, `gateWarm=4` with
  balanced and leaf seeds, faster step schedule. Defaults otherwise follow MLlib's LDA.
- Blocks the data cannot sustain still decay to the prior. `nodeStatistics()` reports
  them and `dropUnsupportedNodes()` returns a model without them; a dropped node may
  keep children, so a kept node's ancestors in the given DAG need not be kept.
- The node set is counted on the documents the fit is given and rides the saved
  result; `resumeFrom` refuses a checkpoint whose node set differs.
- The estimator has no notion of train and test; splitting, label stripping and
  evaluation belong to the caller.
- `Pipeline.save` uses MLlib's executor-side metadata I/O, so on a multi-node cluster
  it needs a shared filesystem; single stages save on any path.
