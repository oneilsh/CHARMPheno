# Hierarchical Dirichlet process

The HDP topic model (Teh, Jordan, Beal and Blei, 2006) with online variational
inference (Wang, Paisley and Blei, 2011): a corpus-level stick-breaking process over up
to \(T\) topics and a document-level one over up to \(K\), so the data decide how many
topics are used.

- **Model:** `spark_vi.models.topic.OnlineHDP`, rows are `BOWDocument`s.
- **MLlib stage:** `spark_vi.mllib.OnlineHDPEstimator` / `OnlineHDPModel`, shaped like
  the LDA stage (`k` is the corpus-level truncation \(T\), `docTruncation` the
  document-level one), with optional updates of the concentration parameters.
- **Evaluation:** `spark_vi.eval.topic.top_k_used_topics` selects the topics the corpus
  uses.

Design: the [HDP design note](../design/hdp.md).

!!! note "Guide in progress"
    A worked example on a public text corpus is planned for this page.
