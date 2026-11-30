# DAG-gated LDA

LDA whose topics are tied to the nodes of a directed acyclic graph of labels, such as
an ontology. Each node owns a block of topics, plus there are shared background topics.
A document's topics are restricted ("gated") to the blocks of its labels and their
ancestors, so each node's topics learn what its documents share beyond what its
ancestors explain. The method is described in a forthcoming methods paper; this page
covers how to use it.

- **MLlib stages:** `spark_vi.mllib.DagGatedFeaturizer` builds the per-domain count
  vectors and the labels column; `DagGatedLDAEstimator` takes those, the DAG (as a dict
  `{child: parents}` or a DataFrame of `(child, parent)` edges, string ids) and
  `minDocsPerNode`, learns the node set the labelled documents support, and fits.
  The model answers in your node ids: `dag()`, `nodeTopics(node)`, `describeNodes()`,
  `nodeStatistics()`, `transform`.
- **Without Spark:** `spark_vi.dag.fit_node_set` learns the node set from in-memory
  labels, `DagLayout` lays out the topic blocks, `leaves_first_seeds` builds the
  schedule's seeds, and `LocalRunner` fits `spark_vi.models.topic.DagGatedOnlineLDA`.
- **Evaluation:** `spark_vi.eval.topic.gated_npmi` scores node topics on the documents
  their gates admit.

Design: the [DAG-gated design note](../design/dag-gated.md).

!!! note "Guide in progress"
    A worked example (PubMed abstracts labelled with MeSH, and a synthetic recovery
    check) is planned for this page.
