# DAG-gated LDA

LDA whose topics are tied to the nodes of a directed acyclic graph of labels, such as
a thesaurus of subject headings. The method is described in a forthcoming methods
paper; this page covers how to use it.

## What the model does

Each document carries labels: nodes of the DAG, at any depth. The model gives

- every node that enough documents reach a **block** of topics (one topic by default);
- every document the **background** topics, shared by all documents.

A document may use only the background and the blocks of its labels and their
ancestors; every other topic is closed to it ("gated"). A node's block is therefore
trained only on the documents in its subtree. It learns what those documents share
beyond what the node's ancestors and the background already explain. The labels never
enter the likelihood: they only decide which topics a document may use.

So in a corpus of cardiology abstracts labelled with subject headings, the
"Heart Diseases" topic holds what heart-disease abstracts say in general, the
"Heart Failure" topic what heart-failure abstracts add to that, and the background the
vocabulary of any abstract ("risk", "outcome", "trial"). A document with no labels uses
only the background.

At scoring time (`transform`) labels are usually unknown, so a document is folded in
over all topics, ungated: its topic proportions say which nodes' blocks it resembles.

## Inputs

- **The DAG**, in your own node ids, which are strings (cast integer ids with
  `str()`): a dict `{child: parent | [parents] | None}`, or a pandas or Spark DataFrame
  of `(child, parent)` edges. A node may have several parents. Parentless nodes hang
  from a synthetic root.
- **A labels column**: `array<string>`, the nodes each document attests. Ancestors and
  duplicates are allowed; an empty or null array makes a background document. Labels
  that are not DAG nodes are refused, or dropped with `unknownLabels="ignore"`.
- **Count vectors**: one vector column, or one per feature domain (e.g. words and
  codes), each with a fixed vocabulary.

`DagGatedFeaturizer` builds the vectors and the labels column from what you usually
have: per domain, an array column of terms or a long `(doc_id, term[, count])` table;
labels from an array column or a long `(doc_id, node)` table. Its fitted model reports
the `featuresCols()`, the `vocabularies()` and the `labelsCol()` to hand to the
estimator.

## Fitting

`DagGatedLDAEstimator.fit` first learns the **node set**: a node's support is the
number of documents whose labels, or their ancestors, reach it. Nodes with less than
`minDocsPerNode` are pruned and their labels move to their nearest kept ancestors. The
kept DAG is then transitively reduced, and single-child chains are spliced (a node with
one kept child and no documents of its own would train on the same documents as that
child). Then it fits with stochastic variational inference.

`DagGatedLDAEstimator.recommended(...)` sets the working preset; set the corpus-specific
Params alongside it. The key Params:

| Param | What it does |
|---|---|
| `minDocsPerNode` | Support a node needs for a block of its own. Scale it to the corpus: a block needs enough documents to estimate a topic (~100 on large corpora; 30 below). Not part of the preset. |
| `gateNBg`, `gateTpn` | Background topics, and topics per kept node. K = `gateNBg` + kept nodes × `gateTpn`. The preset uses 200 background topics. |
| `gateWarm` | The leaves-first schedule: iterations per level of node height before the next level's blocks open, leaves first and the top-level nodes last. `0` opens every block at once. The preset uses 4. |
| `gateClock` | Experimental; a simulator comparison found no gain. With `gateWarm`: `"global"` (default) steps every block on the runner's one step size; `"block"` starts each block's step-size decay when the block opens, so a late block does not start on an already-decayed step. Uses `learningOffset` and `learningDecay`. |
| `gateBackgroundOpen` | Experimental; a simulator comparison found no gain, and `"last"` let more node-specific terms into the background. With `gateWarm`: when the background topics open: `"start"` (default, iteration 0), `"after_leaves"` (with height 1) or `"last"` (one round after the top node level), so the node blocks claim their words before the shared background exists. A late background is seeded from all documents' term counts. No effect with `gateNBg = 0`. |
| `gateBackgroundInit` | With `gateWarm` and `gateBackgroundOpen="start"`: how the background topics start. `"random"` (the Param default) is the near-flat random init; `"corpus"` (the preset) starts them at all documents' term counts (the corpus average), at the seeded leaf blocks' mean mass with a small per-entry jitter that keeps them apart, so a leaf block seeded from its documents does not claim the terms common to all documents before the background learns them. The preset uses it because it starts the background the way every node block starts, from the documents it serves; measured on a large clinical corpus it is a small trade (fewer starved blocks, a more general background, per-node prediction within 0.002), not a gain. Ignored, with a warning, under a late `gateBackgroundOpen` (that background is already seeded from all documents) or with `gateNBg = 0`. |
| `gateSeedMode` | How a block is seeded when it opens: `"balanced"` (each child subtree weighted equally, plus the node's own documents) or `"subtree"` (the term counts of every document it admits). With `gateSeedLeaves`, leaf blocks start from their own documents' term counts. |
| `topicConcentration` | The prior η on each topic's term distribution; a list sets one per feature domain. Unset, it is 1/K, which moves whenever the node set does; set it to decouple. |
| `docConcentration` | The prior α on each document's topic proportions. The preset holds 0.5 fixed: a learned α tends to 1/K, where deep blocks starve. |
| `engine` | Where the E-step runs: `"spark"` (the executors) or `"local"` (the documents are collected once and fitted in memory on the driver, over `localProcesses` processes). The node set and `transform` stay on Spark. |

Each Param's help text (`explainParams()`) states its default.

## Outputs

The fitted `DagGatedLDAModel` answers in your node ids:

- `dag()`: the kept DAG, `{node: [kept parents]}`; `prunedNodes()`, `splicedNodes()`
  and `nodeSupport()` say what happened to the rest.
- `nodeTopics(node)`: the topic indices of a node's block; `backgroundTopics()` those
  of the background.
- `describeNodes(maxTermsPerTopic)`: a DataFrame, one row per topic: `node` (null for
  the background), the top `termIndices` and `termWeights`, and the `terms` named from
  the vocabularies.
- `nodeStatistics()`: one row per kept node: `depth`, `support`, how sharp its block
  is (`supportFraction`, the effective number of terms over the vocabulary size: near 0
  is sharp, 1 is flat at the prior), its mass, and `flat`. A block the data did not
  sustain decays to the prior and shows as flat.
- `dropUnsupportedNodes()`: a new model without the flat blocks (no refit; their
  labels move up to their nearest kept ancestors), listed in `unsupportedNodes()`.
- `transform(df)`: adds `topicDistribution`, each document's proportions over all K
  topics, ungated.
- `save` / `load`, and use inside a `Pipeline`, as with the other MLlib stages.

**Gated NPMI.** NPMI coherence scores a topic's top words by how much more often they
co-occur than chance. For a node block the natural reference is the documents the
block was trained on, those its gate admits, not the whole corpus: there, the node's
own subject is common, and coherence measures what the block says beyond it.
`spark_vi.eval.topic.gated_npmi` computes both references for every topic in one pass;
its `npmi_from_counts` scores a topic from document counts, as the example below does
for each kept node.

## Example: PubMed abstracts labelled with MeSH

The example fits the model to 4,000 PubMed abstracts on cardiovascular diseases. The DAG
is the "Cardiovascular Diseases" branch (C14) of MeSH, NLM's Medical Subject Headings:
470 descriptors, 92 of them with more than one parent. Each abstract's labels are its
MeSH descriptors in that branch. `examples/data_pubmed_mesh.py` downloads the MeSH tree
file and the abstracts (E-utilities) on first use, into the examples' cache
(`$SPARK_VI_DATA`, else `~/.cache/spark-vi`); the PMID list is committed with the
examples, so the corpus is fixed. Run it from `examples/`:

```bash
python dag_gated_pubmed.py            # 4,000 abstracts: a little over two minutes on a laptop
python dag_gated_pubmed.py --small    # 400 abstracts, a few iterations
```

The data, as a DataFrame of token and label arrays, and the featurizer:

```python
--8<-- "examples/dag_gated_pubmed.py:data"
```

The fit: the recommended preset, with `minDocsPerNode` scaled to the corpus. The local
engine suits a corpus that fits in the driver's memory.

```python
--8<-- "examples/dag_gated_pubmed.py:fit"
```

The node set, the node statistics, and a few nodes' top words:

```python
--8<-- "examples/dag_gated_pubmed.py:nodes"
```

Gated NPMI of every kept node's block, on the abstracts its gate admits:

```python
--8<-- "examples/dag_gated_pubmed.py:npmi"
```

### Results

On the full corpus, 77 of the 470 descriptors have at least 30 abstracts and are kept
(392 pruned, 1 spliced), so K = 200 + 77. No block is flat. An excerpt of the output:

```text
node set: 77 descriptors kept (of 470), 392 pruned below minDocsPerNode=30, 1 spliced; K = 200 background + 77 node topics
+---------------------------+-----+-------+--------------------+-----+
|node                       |depth|support|supportFraction     |flat |
+---------------------------+-----+-------+--------------------+-----+
|Cardiovascular Diseases    |1    |4000   |0.04064547617593032 |false|
|Vascular Diseases          |2    |2664   |0.06759776989083653 |false|
|Heart Diseases             |2    |1789   |0.04888481991195364 |false|
|Cerebrovascular Disorders  |3    |851    |0.05284676801053627 |false|
|Myocardial Ischemia        |3    |568    |0.034010199116549046|false|
|Stroke                     |4    |468    |0.03373647042335045 |false|
|Arterial Occlusive Diseases|3    |458    |0.0523011052771641  |false|
|Arteriosclerosis           |4    |379    |0.03968842940436649 |false|
+---------------------------+-----+-------+--------------------+-----+
only showing top 8 rows

0 of 77 node blocks are flat (the data did not sustain them)
Heart Diseases (under Cardiovascular Diseases): cardiac left ventricular heart myocardial echocardiography right fraction
Heart Failure (under Heart Diseases): heart failure therapy crt ejection fraction hfpef mortality
Atrial Fibrillation (under Arrhythmias, Cardiac): atrial fibrillation ablation paroxysmal catheter rhythm follow bleeding
Myocardial Infarction (under Myocardial Ischemia): infarction myocardial ami acute non cardiac shock hospital
Stroke (under Cerebrovascular Disorders): stroke ischemic acute outcome score scale functional clinical
Hypertension (under Vascular Diseases): hypertension blood pressure hypertensive systolic control women antihypertensive
median gated NPMI over the kept nodes' blocks: +0.100
```

Each node's words are its own subject: heart failure brings resynchronization therapy
("crt") and heart failure with preserved ejection fraction ("hfpef"), atrial
fibrillation catheter ablation and bleeding, stroke the outcome scales.
The parent "Heart Diseases" keeps the vocabulary common to its children (ventricular
function, echocardiography).

## Without Spark: a synthetic recovery check

The whole fit also runs in memory, with no SparkContext: `fit_node_set` learns the node
set from in-memory labels, `NodeSet.frontier` maps a document's labels to its gate,
`DagLayout` lays out the blocks, `leaves_first_seeds` builds the schedule's seeds, and
`LocalRunner` fits `spark_vi.models.topic.DagGatedOnlineLDA`.
`examples/dag_gated_synthetic.py` uses that recipe to recover planted node topics. A
DAG of seven nodes, one of them under two parents, owns five signature words per node.
Each document is labelled at one node and draws words from the background and from the
signature words of its node and every ancestor; one in eight has no label.

```python
--8<-- "examples/dag_gated_synthetic.py:simulate"
```

```python
--8<-- "examples/dag_gated_synthetic.py:fit"
```

```python
--8<-- "examples/dag_gated_synthetic.py:recovery"
```

Every block's top five words are its node's planted five, the two-parent node's
included:

```text
node    a: top words [10, 11, 12, 13, 14]  planted [10, 11, 12, 13, 14]  5/5
node    b: top words [15, 16, 17, 18, 19]  planted [15, 16, 17, 18, 19]  5/5
node   a1: top words [20, 21, 22, 23, 24]  planted [20, 21, 22, 23, 24]  5/5
node   a2: top words [25, 26, 27, 28, 29]  planted [25, 26, 27, 28, 29]  5/5
node   b1: top words [30, 31, 32, 33, 34]  planted [30, 31, 32, 33, 34]  5/5
node   b2: top words [35, 36, 37, 38, 39]  planted [35, 36, 37, 38, 39]  5/5
node    c: top words [40, 41, 42, 43, 44]  planted [40, 41, 42, 43, 44]  5/5
recovered 7 of 7 node blocks exactly (top five words = the planted five)
```

The unlabelled documents matter. Without them every document would admit one of the
top-level blocks, and the background words could sit in those blocks as well as in the
background topic; the fit cannot tell the two apart.

Design: the [DAG-gated design note](../design/dag-gated.md). API: the
[MLlib stages](../api/mllib.md) and [`spark_vi.dag`](../api/dag.md).
