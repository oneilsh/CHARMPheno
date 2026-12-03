# Hierarchical Dirichlet process

The HDP topic model (Teh, Jordan, Beal and Blei, 2006), fitted by online variational
inference (Wang, Paisley and Blei, 2011). Unlike LDA it does not fix the number of
topics: the data decide how many of up to \(T\) topics carry weight.

!!! note "How many topics the fit uses"
    The paper's algorithm, which is the default, tends to concentrate documents on a
    few broad topics on real corpora: on 20 Newsgroups with 50 topics available, two
    topics hold 95% of documents' topic proportions. The reference implementation
    (Wang et al.'s code, gensim's `HdpModel`) spreads usage further only because its
    per-document convergence test usually stops before the stick-breaking prior takes
    effect; by the paper's own objective the concentrated fit scores higher.
    `caviWarmupExit=True` uses the reference's stopping rule: usage spreads over more
    topics (it then prunes few of the truncation's topics). See the design note's
    "Topic collapse" section and issue
    [#2](https://github.com/oneilsh/spark-vi/issues/2). Check `activeTopicCount` and
    the topics' words either way.

## The model

A corpus-level stick-breaking process over topics, and a document-level one that
reuses the corpus's topics:

\[
\beta_k \sim \mathrm{Dir}(\eta),\quad
\beta'_k \sim \mathrm{Beta}(1, \gamma),\quad
\pi_d' \sim \mathrm{Beta}(1, \alpha),\quad
c_{dj} \sim \mathrm{Cat}(\sigma(\beta')),\quad
z_{dn} \sim \mathrm{Cat}(\sigma(\pi'_d)),\quad
w_{dn} \sim \mathrm{Cat}(\beta_{c_{d z_{dn}}}),
\]

where \(\sigma(\cdot)\) is the stick-breaking construction. The variational family is
truncated at \(T\) corpus-level topics and \(K\) document-level atoms. The corpus-level
stick weights say how much of the corpus each topic holds, and most of the \(T\)
topics end up with almost none. The concentrations \(\gamma\) and \(\alpha\) can be
learned (a closed-form update) and \(\eta\) too (a Newton step). Design: the
[HDP design note](../design/hdp.md).

## Using it

- **MLlib stage:** `spark_vi.mllib.OnlineHDPEstimator` / `OnlineHDPModel`, shaped like
  the [LDA](lda.md) stage:
  - `k` is the corpus-level truncation \(T\), `docTruncation` the document-level \(K\);
  - `docConcentration` (\(\alpha\)), `corpusConcentration` (\(\gamma\)) and
    `topicConcentration` (\(\eta\)), each with an `optimize…` switch;
  - `caviWarmupExit`: the reference implementation's per-document stopping rule
    (default off; see the note above).
- **The model:** `spark_vi.models.topic.OnlineHDP`, over `BOWDocument` rows.
- **Outputs:**
  - `corpusStickWeights()` (the expected corpus-level topic weights);
  - `activeTopicCount(mass_threshold)` (how many topics hold that share of the weight);
  - `describeTopics`, `topicsMatrix`, `transform`;
  - `logLikelihood(df)` and `logPerplexity(df)`: the HDP's variational bound on the
    documents with the topics and corpus sticks fixed, and its negative per token,
    comparable with the LDA model's on the same documents and vocabulary.

  `spark_vi.eval.topic.top_k_used_topics` selects the most-used topics for coherence
  scoring.

## Example: 20 Newsgroups

`examples/hdp_newsgroups.py` fits the HDP with a truncation of 50 topics to the 20
Newsgroups training posts, reports how many topics hold 95% of the corpus weight, and
prints the most-used ones:

```python
--8<-- "examples/hdp_newsgroups.py:fit"
```

`python examples/hdp_newsgroups.py --small` runs a four-newsgroup version.
