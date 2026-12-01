# Latent Dirichlet allocation

Latent Dirichlet allocation (Blei, Ng and Jordan, 2003), fitted by online variational
Bayes (Hoffman, Blei and Bach, 2010).

## The model

\(K\) topics, each a distribution over the vocabulary; each document mixes them:

\[
\beta_k \sim \mathrm{Dir}(\eta),\qquad
\theta_d \sim \mathrm{Dir}(\alpha),\qquad
z_{dn} \sim \mathrm{Cat}(\theta_d),\qquad
w_{dn} \sim \mathrm{Cat}(\beta_{z_{dn}}).
\]

The variational posterior over the topics is \(q(\beta_k) = \mathrm{Dir}(\lambda_k)\).
The E-step fits each document's \(q(\theta_d)\) by coordinate ascent, carrying only the
per-document Dirichlet parameter and a per-word normalizer, never a full topic
assignment matrix. The M-step is the SVI step on \(\lambda\). \(\alpha\) can be
asymmetric and learned by empirical Bayes (a Newton step per iteration); \(\eta\) can
be learned too. Design: the [LDA design note](../design/lda.md).

## Using it

- **MLlib stage:** `spark_vi.mllib.OnlineLDAEstimator` / `OnlineLDAModel`. Param names
  and defaults follow `pyspark.ml.clustering.LDA`:
  - `k`, `maxIter`, `seed`;
  - `docConcentration` (\(\alpha\)), `topicConcentration` (\(\eta\));
  - `learningOffset` (\(\tau_0\), default 1024), `learningDecay` (\(\kappa\), default
    0.51), `subsamplingRate` (default 0.05);
  - `optimizeDocConcentration`, `optimizeTopicConcentration`;
  - the checkpoint Params (`saveInterval`, `saveDir`, `resumeFrom`).
- **The model:** `spark_vi.models.topic.OnlineLDA(K, vocab_size, ...)`, over
  `BOWDocument` rows, for `LocalRunner` or `VIRunner`.
- **Outputs:**
  - `describeTopics(n)`, `topicsMatrix()`;
  - `transform` (adds `topicDistribution`);
  - `logLikelihood(df)` and `logPerplexity(df)`, as in MLlib: the variational lower
    bound on the documents' log likelihood with the topics fixed, and its negative
    per token. On held-out documents, a lower log perplexity means topics that
    generalize better;
  - `trainedAlpha()`, `trainedTopicConcentration()`;
  - `result` (the `VIResult`, with the ELBO trace).

  For how interpretable the topics are, use coherence
  (`spark_vi.eval.topic.compute_npmi_coherence`), as in the example below.

## Example: 20 Newsgroups

`examples/lda_newsgroups.py` fits 20 topics to the 11,000 training posts of the 20
Newsgroups corpus (downloaded on first use: `pip install "spark-vi[examples]"`), on
local Spark:

```python
--8<-- "examples/lda_newsgroups.py:fit"
```

and scores each topic's coherence on the held-out test posts:

```python
--8<-- "examples/lda_newsgroups.py:heldout"
```

On a 4-core machine the fit takes about 12 minutes. A selection of the 20 topics:

```text
topic  2: space university nasa research center information data april
topic 11: game team year games season hockey players play
topic 12: god jesus people does believe say christian bible
topic 13: drive scsi card disk dos bit hard drives
topic 14: people said armenian turkish armenians know didn did
topic 16: medical health disease patients soon cancer aids blood
topic 19: price new car sale offer good sell condition
held-out NPMI on 7279 test posts: mean 0.294, median 0.268 over 19 topics
```

A few topics collect fragments of encoded binary posts or e-mail headers. The schedule
matters: with MLlib's defaults (\(\tau_0 = 1024\), \(\kappa = 0.51\), 120 iterations
of 5%) the steps stay small, and about half the topics were dumping grounds for rare
words. Held-out NPMI was higher there (0.34), because NPMI rewards rare words that
always occur together. Read the top words, not only the score.

The helpers `load_newsgroups` and `to_dataframe` are in `examples/data_newsgroups.py`.
`python examples/lda_newsgroups.py --small` runs a four-newsgroup version in about a
minute.
