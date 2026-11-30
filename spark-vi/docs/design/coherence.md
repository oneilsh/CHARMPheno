# Topic coherence

## Context

The ELBO does not compare across numbers of topics or across model classes. Choosing
$K$ or $T$, comparing hyperparameters or comparing LDA with HDP needs a measure of
topic quality on an absolute scale. The documents spark-vi was built for are often
bags of codes (e.g. diagnosis codes per patient), not running text, so
co-occurrence measures defined over sliding windows of text do not apply as they stand.

## Decision

**Metric: NPMI** (Röder, Both and Hinneburg, 2015). For a pair of terms,

$$\mathrm{NPMI}(w_i, w_j) = \frac{\log \dfrac{p(w_i, w_j)}{p(w_i)\,p(w_j)}}{-\log p(w_i, w_j)},$$

bounded in $[-1, 1]$, with the conventions $-1$ for $p(w_i, w_j) = 0$ and $1$ for
$p(w_i, w_j) = 1$. A topic's score is the mean NPMI over the unordered pairs of its
top-$N$ terms (default $N = 20$).

**Co-occurrence is whole-document and binary**: two terms co-occur when both appear in
a document, whatever the counts. A temporal window would be its own design question
for ordered records; the unordered bag is the default.

**Reference corpus: the full corpus** the caller supplies, not a held-out split.
Coherence scores fixed topic-term distributions after the fit, with no predictive
overfitting to guard against, and the full corpus gives several times more documents
per pair. The caller decides what to pass.

**Minimum pair count.** Pairs whose joint document count is below `min_pair_count`
(default 3) are skipped, not scored at $-1$ (the C_NPMI treatment of Aletras and
Stevenson, 2013). Each topic reports its mean NPMI over scored pairs and its coverage,
scored pairs over total pairs. A topic none of whose pairs reaches the threshold gets
NaN and is left out of the summary statistics.

**Layering.** `spark_vi.eval.topic.coherence.compute_npmi_coherence(topic_term,
reference_bow, top_n, topic_mask, min_pair_count)` is generic: a row-stochastic
topic-term matrix and an RDD of documents. It runs three passes over the reference
RDD (count, term document frequencies, pair frequencies for the top terms only), so
the RDD should be cached. `topic_mask` selects the topics to score; for an
[HDP](hdp.md), `top_k_used_topics(u, v, k)` selects the $k$ topics with the largest
expected corpus-stick weight, because the many unused tail topics score near-random
values and would distort the summary. For the [DAG-gated model](dag-gated.md),
`spark_vi.eval.topic.gated_npmi` also scores each node block on the documents its gate
admits.

## Alternatives considered

- **A modified UCI score** with a smoothing constant, z-scored afterwards. The
  constant is arbitrary and the raw values need normalizing to read; NPMI is bounded
  and readable as it is.
- **gensim's `CoherenceModel`.** Its UCI measure assumes sliding windows over
  tokenized text, and its API has changed across major versions; a short in-package
  implementation costs less to maintain.
- **Flooring zero-count pairs at $-1$.** Measured on a clinical corpus: a coherent but
  rare topic scored $-0.53$, not because its terms were unrelated, but because most of
  its top pairs had no joint occurrence in a 20% holdout and were floored. The minimum
  count and the full-corpus reference together remove that bias against rare topics.
- **A held-out split as the default reference.** Fewer documents per pair, for no
  methodological gain.
- **A train/test split as an Estimator Param.** MLlib estimators do not split their
  input; the caller does, at data-preparation time.

## Consequences

- Scores are comparable across $K$, model classes and fits on the same reference.
- Coverage must be read with the score: a high NPMI over few scored pairs is weaker
  evidence than the same NPMI over most pairs.
- `min_pair_count=1` reproduces the no-threshold behaviour, except that a missing
  pair is skipped rather than floored.
- Term relevance rankings and pyLDAvis-style views are out of scope.
