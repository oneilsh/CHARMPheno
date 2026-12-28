"""MLlib Estimator/Model shim for the DAG-gated LDA engine (docs/design/dag-gated.md).

Mirrors mllib/topic/lda.py (docs/design/mllib-stages.md): a translation layer over
``spark_vi.models.topic.dag_gated_lda.DagGatedOnlineLDA`` + ``VIRunner``. All SVI
logic lives in the engine; this shim learns the node set, marshals DataFrame columns
into ``GatedBOWDocument`` rows, builds the gate seeds, and wraps the trained
``VIResult`` as an MLlib-shaped Model.

What the user supplies, in their OWN node ids, which are strings (integer
ids are cast by the caller, ``str(id)``):

- the DAG (``setDag``): a dict ``{child: parent | [parents]}``, a pandas or a Spark
  DataFrame ``(child, parent)``; parentless nodes hang from a synthetic root;
- ``labelsCol``: an ``array<string>`` column of the nodes each
  document attests (any nodes; ancestors and duplicates allowed; empty or null =
  a background document);
- the features: ``featuresCol`` (one vector column) or ``featuresCols`` (one vector
  column per domain), each domain's width being its vectors' fixed size; optionally
  ``vocabularies``, the term ids of each feature column (needed only by the seed
  extras ``nodeTerms`` / ``gateSeedProfile``, which name terms).

``fit`` learns the node set from the DataFrame it is given (``spark_vi.dag.nodeset``):
support counted over each document's label closure, nodes with support <
``minDocsPerNode`` pruned (their labels land on their nearest kept ancestors), the
kept DAG transitively reduced and single-child chains spliced. The kept nodes get
dense ENGINE ids (internal; the model holds the map), each document's labels are
reduced to its engine frontier executor-side through a broadcast ``FrontierFn``, and
the E-step restricts the document to the gate ``allowed_set(frontier)``. K is derived
(``gateNBg + kept nodes * gateTpn``). ``transform`` folds documents in UNGATED over
all K topics (labels are unknown at scoring time) and appends
``topicDistributionCol``.

The fitted model answers in user ids: ``dag()``, ``prunedNodes()``,
``splicedNodes()``, ``nodeSupport()``, ``nodeTopics(node)``, ``backgroundTopics()``,
``describeNodes()`` (with the term ids when ``vocabularies`` are set), and
``nodeStatistics()``, how well the data sustains each node's block. Dropping
the flat blocks is explicit: ``dropUnsupportedNodes()`` returns a new model without
them, reported in ``unsupportedNodes()``. The node set
rides the VIResult's metadata (``dag_node_set``), so ``save`` / ``load`` (MLlib
persistence: Params metadata + the VIResult, ``Pipeline`` too) keep it, and
``resumeFrom`` refuses a checkpoint whose node set differs from the one learned from
the data it is given. Where a save may go: single stages save / load on any path, a
driver-local one included (their metadata is written and read on the driver);
``Pipeline.save`` / ``PipelineModel.load`` use MLlib's own executor-side metadata I/O,
so on a multi-node cluster a Pipeline needs a shared filesystem (HDFS, GCS), not a
driver-local path.

Defaults are MLlib LDA's where a Param has an analogue; ``RECOMMENDED_PARAMS`` /
``DagGatedLDAEstimator.recommended(...)`` is the documented working preset (see the
estimator's docstring).
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Callable

import numpy as np
from pyspark import StorageLevel, keyword_only
from pyspark.ml.base import Estimator, Model
from pyspark.ml.param import Param, Params, TypeConverters
from pyspark.ml.param.shared import HasFeaturesCol, HasMaxIter, HasSeed

from spark_vi.core.config import VIConfig
from spark_vi.dag.layout import DagLayout
from spark_vi.dag.nodeset import (
    ROOT,
    UNKNOWN_LABEL_POLICIES,
    NodeSet,
    _coerce_id,
    count_support_spark,
    drop_nodes,
    learn_node_set,
    node_sort_key,
    parse_dag,
)

from spark_vi.mllib._common import (
    DriverParamsWritable,
    _PersistenceParams,
    _ResultStagePersistence,
    apply_persistence_params,
)
from spark_vi.mllib.topic._common import _concat_domain_features, _vector_to_bow_document
from spark_vi.models.topic.dag_gated_lda import (
    DagGatedOnlineLDA,
    expElogbeta_from_lambda,
)
from spark_vi.models.topic.types import GatedBOWDocument

_LOG = "[dag-gated-lda]"
# Where the fit's E-step runs (the `engine` Param).
FIT_ENGINES = ("spark", "local")
_NODE_SET_KEY = "dag_node_set"
_ETA_KEY = "topic_concentration"    # the fit's resolved eta (one value, or per domain)
# The Params that decide what "continue this fit" means beyond the node set and eta:
# a resume with any of them changed would continue a different model. Recorded in the
# checkpoint's metadata and compared by `_check_resume_node_set`.
_FIT_KEY = "fit_identity"
_FIT_IDENTITY_PARAMS = ("docConcentration", "optimizeDocConcentration", "gateWarm",
                        "gateOpenSeed", "gateSeedMode", "gateSeedLeaves", "nodeTerms",
                        "gateSeedProfile", "gateClock", "gateBackgroundOpen",
                        "gateBackgroundInit")


def _row_to_gated_document(row, features_cols, domain_sizes, frontier_fn,
                           labels_col) -> GatedBOWDocument:
    """A Spark row -> GatedBOWDocument: the per-domain vectors concatenated into the
    engine's one token-id space (each validated against its fixed width), and the
    row's labels (user ids) reduced to the engine-id frontier by `frontier_fn`."""
    indices, counts = _concat_domain_features([row[c] for c in features_cols],
                                              domain_sizes)
    return GatedBOWDocument(indices=indices, counts=counts, length=int(counts.sum()),
                            frontier=frontier_fn(row[labels_col]))


# --------------------------------------------------------------------------------
# JSON codecs for the structured Params. Every structure is a list of pairs (not an
# object), sorted, so the stored JSON is deterministic. Node and term ids are
# strings.
# --------------------------------------------------------------------------------

def _to_float_list(v):
    """A scalar or a list of numbers -> a list of floats (topicConcentration)."""
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return [float(v)]
    return TypeConverters.toListFloat(v)


def _encode_dag(dag) -> str:
    """Any accepted DAG input -> validated -> a JSON edge list
    `[[child, parent], ...]`, `[child, null]` for a parentless node."""
    parsed = parse_dag(dag)
    edges = []
    for c in parsed.nodes:
        for p in parsed.parents[c]:
            edges.append([c, None if p is ROOT else p])
    return json.dumps(edges)


def _decode_dag(raw: str):
    out: dict = {}
    for c, p in json.loads(raw):
        ps = out.setdefault(_coerce_id(c, what="child"), [])
        if p is not None:
            ps.append(_coerce_id(p, what="parent"))
    return parse_dag(out)


def _coerce_term(x, *, what="term"):
    """A term id: a `str` (a numpy `str_` is unwrapped to a plain `str`). Anything
    else is refused: term ids are strings, like node ids, so an
    integer term id must be cast by the caller (`str(id)`); vectorizer vocabularies
    hold strings already."""
    if isinstance(x, str):
        return x if type(x) is str else str(x)
    raise TypeError(f"{what} {x!r} has type {type(x).__name__}; term ids must be str "
                    f"(cast integer ids with str())")


def _term_ref(t):
    """A term reference: a bare term id (`str`) or a qualified
    `(featureColumn, term)` pair (list or tuple), returned as a tuple."""
    if isinstance(t, (list, tuple)):
        if len(t) != 2 or not isinstance(t[0], str):
            raise TypeError(f"a qualified term must be a (featureColumn, term) pair; "
                            f"got {t!r}")
        return (t[0], _coerce_term(t[1]))
    return _coerce_term(t)


def _ref_json(r):
    return list(r) if isinstance(r, tuple) else r


def _sort_refs(refs):
    return sorted(refs, key=lambda r: (1, r[0], r[1]) if isinstance(r, tuple)
                  else (0, "", r))


def check_labels_column(dataset, labels_col):
    """Up front, before any Spark job: `labelsCol` exists and is an
    `array<string>` column (node ids are strings). Public so a readout built on
    this model's node set can apply the same check."""
    from pyspark.sql.types import ArrayType, StringType
    if labels_col not in dataset.columns:
        raise ValueError(f"labelsCol={labels_col!r} is not a column of the input "
                         f"(columns: {dataset.columns})")
    dt = dataset.schema[labels_col].dataType
    if not (isinstance(dt, ArrayType) and isinstance(dt.elementType, StringType)):
        raise ValueError(
            f"labelsCol={labels_col!r} must be an array<string> column of node ids; "
            f"it is {dt.simpleString()}. Node ids are strings: cast integer labels, "
            f"e.g. F.col({labels_col!r}).cast('array<string>')")


class _DagGatedLDAParams(HasFeaturesCol, HasMaxIter, HasSeed, _PersistenceParams):
    """Shared Param surface for DagGatedLDAEstimator and DagGatedLDAModel.

    The SVI schedule, Dirichlet and CAVI knobs mirror ``_OnlineLDAParams``; on top
    sit the DAG and labels (``dagEdges``, set with ``setDag``; ``labelsCol``,
    ``minDocsPerNode``, ``unknownLabels``), the layout (``gateNBg``, ``gateTpn``),
    the leaves-first schedule and its seeds, and the multi-domain columns.
    Persistence Params (saveInterval, saveDir, resumeFrom) come from
    ``_PersistenceParams``.

    The DAG Param is ``dagEdges``, not ``dag``: the fitted model's ``dag()`` method
    (the KEPT DAG) owns that name. The constructor / ``setParams`` keyword is
    ``dag`` (routed through ``setDag``).

    Every plain Param has MLlib's ``setX`` / ``getX`` pair (``setLabelsCol``,
    ``setFeaturesCols``, ``setGateNBg``, ...); the structured ones are set through
    ``setDag``, ``setVocabularies``, ``setNodeTerms`` and ``setGateSeedProfile``.
    Each Param's help text states its default."""

    # The shared Params (featuresCol, maxIter, seed) are re-declared so their help
    # text states this shim's defaults; the names and semantics are MLlib's.
    featuresCol = Param(
        Params._dummy(), "featuresCol",
        "the one vector column of term counts, used when featuresCols is empty. "
        "Default 'features'.",
        typeConverter=TypeConverters.toString,
    )
    maxIter = Param(
        Params._dummy(), "maxIter",
        "number of SVI iterations (>= 0); a resumed fit runs this many more. "
        "Default 20 (MLlib LDA).",
        typeConverter=TypeConverters.toInt,
    )
    seed = Param(
        Params._dummy(), "seed",
        "random seed for the initialization and the mini-batch sampling. Default "
        "unset: an UNSET seed makes the fit nondeterministic. getSeed() on an unset "
        "seed reports pyspark's class-hash default, which the fit ignores: only an "
        "explicitly set seed reaches it.",
        typeConverter=TypeConverters.toInt,
    )
    topicDistributionCol = Param(
        Params._dummy(), "topicDistributionCol",
        "output column of transform: each document's topic mixture theta (length K). "
        "Default 'topicDistribution'.",
        typeConverter=TypeConverters.toString,
    )
    learningOffset = Param(
        Params._dummy(), "learningOffset",
        "tau0 in the Robbins-Monro step rho_t = (tau0 + t)^-kappa; larger damps the "
        "early iterations. Default 1024 (MLlib LDA); the recommended preset uses 64.",
        typeConverter=TypeConverters.toFloat,
    )
    learningDecay = Param(
        Params._dummy(), "learningDecay",
        "kappa in the Robbins-Monro step rho_t = (tau0 + t)^-kappa, in (0.5, 1]. "
        "Default 0.51 (MLlib LDA).",
        typeConverter=TypeConverters.toFloat,
    )
    subsamplingRate = Param(
        Params._dummy(), "subsamplingRate",
        "fraction of the documents sampled per mini-batch (<= 0 or >= 1 = full "
        "batch). Default 0.05 (MLlib LDA); the recommended preset uses 0.1.",
        typeConverter=TypeConverters.toFloat,
    )
    docConcentration = Param(
        Params._dummy(), "docConcentration",
        "Dirichlet concentration alpha on each document's theta: a scalar "
        "(symmetric) or a length-K vector. Default unset = 1/K (MLlib LDA), which "
        "is very small when K is in the thousands; the recommended preset uses 0.5.",
        typeConverter=TypeConverters.toListFloat,
    )
    topicConcentration = Param(
        Params._dummy(), "topicConcentration",
        "Dirichlet concentration eta on each topic's term distribution (the prior on "
        "lambda), > 0: a scalar (or a 1-list) for every domain, or a list with one "
        "value per feature column (featuresCols) for a per-domain eta (e.g. 1/V_m). "
        "Default unset = 1/K (MLlib LDA, after Hoffman et al. 2010's demo code; the "
        "paper fixed eta = 0.01 at K = 100 without justification). Note the coupling: K is derived from the "
        "kept node set, so the unset eta moves whenever the node set does "
        "(minDocsPerNode, more data), and one value serves domains of different "
        "vocabulary sizes; set it explicitly to decouple. eta_m * V_m is each "
        "topic row's total prior mass (tokens' worth of prior): 1/V_m gives every "
        "row a mass of 1, which can be a weaker prior than 1/K (when V_m > K), "
        "leaving weakly fed blocks more prone to starve.",
        typeConverter=_to_float_list,
    )
    optimizeDocConcentration = Param(
        Params._dummy(), "optimizeDocConcentration",
        "learn alpha by empirical Bayes during the fit: one Newton step per "
        "iteration, alpha tied within each node's block, from the histogram of the "
        "documents' gates. Default False, unlike MLlib LDA (True): on deep DAGs "
        "learned alpha tends to 1/K and can leave deep nodes' blocks without "
        "words, so alpha is held fixed unless asked.",
        typeConverter=TypeConverters.toBoolean,
    )
    gammaShape = Param(
        Params._dummy(), "gammaShape",
        "shape of the Gamma(shape, 1/shape) draw that initializes the per-document "
        "gamma and the topics' lambda. Default 100.",
        typeConverter=TypeConverters.toFloat,
    )
    caviMaxIter = Param(
        Params._dummy(), "caviMaxIter",
        "maximum iterations of the per-document coordinate-ascent (CAVI) loop, at "
        "fit and at transform. Default 100.",
        typeConverter=TypeConverters.toInt,
    )
    caviTol = Param(
        Params._dummy(), "caviTol",
        "relative tolerance on gamma that stops the per-document CAVI loop early. "
        "Default 0.001.",
        typeConverter=TypeConverters.toFloat,
    )
    dagEdges = Param(
        Params._dummy(), "dagEdges",
        "the label DAG, set with setDag (a dict {child: parent | [parents]}, or a "
        "pandas / Spark DataFrame (child, parent)); stored validated as a JSON edge "
        "list [[child, parent | null], ...] in the user's ids. Parentless nodes hang "
        "from a synthetic root. Required: no default.",
        typeConverter=TypeConverters.toString,
    )
    labelsCol = Param(
        Params._dummy(), "labelsCol",
        "array<string> column of the DAG nodes each document attests (any nodes: "
        "ancestors and duplicates allowed; empty or null = a background document). "
        "Default 'labels'.",
        typeConverter=TypeConverters.toString,
    )
    minDocsPerNode = Param(
        Params._dummy(), "minDocsPerNode",
        "a node gets a topic block only if at least this many training documents' "
        "label closures reach it; a pruned node's labels land on its nearest kept "
        "ancestors. Default 1 (only nodes no document reaches are pruned).",
        typeConverter=TypeConverters.toInt,
    )
    unknownLabels = Param(
        Params._dummy(), "unknownLabels",
        "a label that is not a DAG node: 'error' (refused by name) or 'ignore' "
        "(dropped; a document left with no label is background). Default 'error'.",
        typeConverter=TypeConverters.toString,
    )
    engine = Param(
        Params._dummy(), "engine",
        "where the fit's E-step runs: 'spark' (the executors: VIRunner) or 'local' "
        "(the training documents are collected to the driver once and the fit runs "
        "in memory: LocalRunner, over localProcesses forked processes; the seed pass "
        "reads the collected documents too). The node set and transform stay on "
        "Spark. 'local' pays off when the corpus fits the driver's memory and a Spark "
        "iteration is mostly overhead (shipping the topic matrix, scheduling, "
        "merging); with many executor cores the E-step's compute usually wins on "
        "Spark. Default 'spark'.",
        typeConverter=TypeConverters.toString,
    )
    localProcesses = Param(
        Params._dummy(), "localProcesses",
        "with engine 'local': worker processes for the E-step (0 = one per CPU of "
        "the driver). Default 0.",
        typeConverter=TypeConverters.toInt,
    )
    gateNBg = Param(
        Params._dummy(), "gateNBg",
        "number of shared background topics, open to every document; "
        "K = gateNBg + kept nodes * gateTpn. Default 10 (with gateTpn=0 the model is "
        "plain LDA with MLlib's default k=10); the recommended preset uses 200.",
        typeConverter=TypeConverters.toInt,
    )
    gateTpn = Param(
        Params._dummy(), "gateTpn",
        "topics per kept DAG node (0 = a flat layout: K = gateNBg, plain LDA). "
        "Default 1.",
        typeConverter=TypeConverters.toInt,
    )
    gateWarm = Param(
        Params._dummy(), "gateWarm",
        "leaves-first gate schedule: iterations per node-height level before the "
        "next level's blocks open (leaves first, the top-level nodes last); 0 = the "
        "single-round gate (every block open from iteration 0). Default 0; the "
        "recommended preset uses 2.",
        typeConverter=TypeConverters.toInt,
    )
    gateOpenSeed = Param(
        Params._dummy(), "gateOpenSeed",
        "with gateWarm > 0: seed each block, the moment it opens, from the term "
        "counts of the documents its gate admits (one pass before the fit); False "
        "leaves late blocks at their random init, where they tend to stay empty. "
        "Default True.",
        typeConverter=TypeConverters.toBoolean,
    )
    gateSeedMode = Param(
        Params._dummy(), "gateSeedMode",
        "with gateWarm > 0 and gateOpenSeed: the open-time seed. 'balanced': each "
        "child subtree's documents weighted equally, plus the documents labelled at "
        "the node itself, with the descendants' nodeTerms removed; 'subtree': the "
        "term counts of every document the block admits. Default 'balanced'.",
        typeConverter=TypeConverters.toString,
    )
    gateSeedLeaves = Param(
        Params._dummy(), "gateSeedLeaves",
        "with gateWarm > 0 and gateOpenSeed: also seed every LEAF block at iteration "
        "0 from the term counts of its own documents (otherwise leaves start from the "
        "random init). Default False; the recommended preset uses True.",
        typeConverter=TypeConverters.toBoolean,
    )
    gateClock = Param(
        Params._dummy(), "gateClock",
        "with gateWarm > 0: 'global' steps every block on the one iteration clock; "
        "'block' starts each block's step-size decay at the iteration it opens, so a "
        "late block is not frozen by a decay it never used (uses learningOffset and "
        "learningDecay). Experimental. Default 'global'.",
        typeConverter=TypeConverters.toString,
    )
    gateBackgroundOpen = Param(
        Params._dummy(), "gateBackgroundOpen",
        "with gateWarm > 0: when the background topics open: 'start' (iteration 0), "
        "'after_leaves' (with the first non-leaf level) or 'last' (one level after "
        "the top), so the node blocks claim their words before the shared background "
        "sink exists. Experimental. Default 'start'.",
        typeConverter=TypeConverters.toString,
    )
    gateBackgroundInit = Param(
        Params._dummy(), "gateBackgroundInit",
        "with gateWarm > 0 and gateBackgroundOpen='start': how the background topics "
        "start. 'random': the near-flat random init; 'corpus': every document's "
        "term counts (the corpus average) at the seeded leaves' mass, so a leaf "
        "seeded from its documents cannot claim the terms common to all documents "
        "before the background learns them. Experimental. Default 'random'.",
        typeConverter=TypeConverters.toString,
    )
    featuresCols = Param(
        Params._dummy(), "featuresCols",
        "ordered list of per-domain vector columns. When set, each row's per-domain "
        "vectors are concatenated into the engine's single term-index space and the "
        "engine carries a per-domain lambda {m: (K, V_m)}; a domain's width is its "
        "vectors' size (the column's ML attribute size when present, else the first "
        "row's), and every row is checked against it. Default [] (use the single "
        "featuresCol).",
        typeConverter=TypeConverters.toListString,
    )
    vocabularies = Param(
        Params._dummy(), "vocabularies",
        "set with setVocabularies: one list of term ids (strings) per feature "
        "column (featuresCols, else [featuresCol]), aligned with the vector indices "
        "(length = that column's vector size). Only needed to NAME terms: by nodeTerms "
        "/ gateSeedProfile and by describeNodes' terms column. Terms are strings and "
        "matched exactly (vectorizer vocabularies hold strings; cast integer ids with "
        "str()). Stored as JSON. Default unset.",
        typeConverter=TypeConverters.toString,
    )
    nodeTerms = Param(
        Params._dummy(), "nodeTerms",
        "set with setNodeTerms: {node: [term]}, the terms that attest each node, for "
        "models whose labels are DERIVED FROM the features (e.g. a node attested by "
        "codes that are also tokens). With gateWarm > 0, gateOpenSeed and "
        "gateSeedMode='balanced', every proper descendant's terms are removed from a "
        "node's open-time seed, so a parent does not open as a collage of its "
        "children's own terms; ignored otherwise (the fit logs it). Leave unset when "
        "the labels come from outside the features. It shapes seeds only; stripping "
        "a document's own terms from its features is the caller's data preparation. "
        "User node ids, term ids of the vocabularies. A term in two "
        "vocabularies must be qualified as (featureColumn, term). Entries of nodes "
        "not kept by the fit, and terms in no vocabulary, are dropped (counted in the "
        "log). Stored as JSON. Default unset.",
        typeConverter=TypeConverters.toString,
    )
    gateSeedProfile = Param(
        Params._dummy(), "gateSeedProfile",
        "set with setGateSeedProfile: {node: {term: weight}}, external prior "
        "knowledge of what a node looks like (any kind of model, e.g. a disease's "
        "phenotype profile mapped to terms). With gateWarm > 0 it REPLACES a "
        "profiled node's seed in the domains its terms belong to (leaves at "
        "iteration 0, later blocks when they open; with or without gateOpenSeed); "
        "other domains and unprofiled nodes keep the count seed. Ignored with "
        "gateWarm = 0 (the fit logs it). Same id, "
        "qualification and dropping rules as nodeTerms. Stored as JSON. Default "
        "unset.",
        typeConverter=TypeConverters.toString,
    )

    # ---- structured setters / getters (JSON in the Param, Python out) ----------

    def setDag(self, dag):
        """Set the label DAG: a dict ``{child: parent | [parents] | None}``, a pandas
        or Spark DataFrame with columns ``(child, parent)`` (a Spark frame is
        collected once: a label DAG is small), or the JSON this Param stores. It is
        validated now (acyclic, ids ``str``: cast integer ids with ``str()``)."""
        if isinstance(dag, str):
            return self._set(dagEdges=_encode_dag(_decode_dag(dag)))
        return self._set(dagEdges=_encode_dag(dag))

    def getDag(self) -> dict:
        """The DAG as given (validated): ``{node: [parents]}``, ``[]`` for a
        top-level node; ``{}`` when unset."""
        raw = str(self.getOrDefault(self.dagEdges))
        if not raw:
            return {}
        parsed = _decode_dag(raw)
        return {n: [p for p in parsed.parents[n] if p is not ROOT] for n in parsed.nodes}

    def _parsed_dag(self):
        raw = str(self.getOrDefault(self.dagEdges))
        if not raw:
            raise ValueError("the DAG-gated LDA needs a label DAG: call setDag(...) (a "
                             "depth-1 DAG {node: None, ...} is a flat labelled-LDA gate)")
        return _decode_dag(raw)

    def setVocabularies(self, vocabularies):
        """One list of term ids per feature column (aligned with the vector indices),
        or the JSON this Param stores; None / [] clears it."""
        if vocabularies is None or vocabularies == "" or vocabularies == []:
            return self._set(vocabularies="")
        if isinstance(vocabularies, str):
            vocabularies = json.loads(vocabularies)
        out = []
        for m, vocab in enumerate(vocabularies):
            ids = [_coerce_term(t, what=f"term of vocabulary {m}") for t in vocab]
            if len(set(ids)) != len(ids):
                dup = sorted({t for t in ids if ids.count(t) > 1}, )
                raise ValueError(f"vocabulary {m} repeats term(s) {dup[:10]}")
            out.append(ids)
        return self._set(vocabularies=json.dumps(out))

    def getVocabularies(self) -> list:
        raw = str(self.getOrDefault(self.vocabularies))
        return [list(v) for v in json.loads(raw)] if raw else []

    def setNodeTerms(self, node_terms):
        """``{node: [term]}`` (a term is an id or a ``(featureColumn, term)`` pair), or
        the JSON this Param stores; None / {} clears it."""
        if node_terms is None or node_terms == "" or node_terms == {}:
            return self._set(nodeTerms="")
        if isinstance(node_terms, str):
            node_terms = {_coerce_id(n): ts for n, ts in json.loads(node_terms)}
        for n, ts in node_terms.items():
            if isinstance(ts, (str, bytes)):
                raise TypeError(f"nodeTerms[{n!r}] is a bare string {ts!r}; give a list "
                                f"of terms (e.g. [{ts!r}]), not one string")
        enc = []
        for n in sorted((_coerce_id(n) for n in node_terms), key=node_sort_key):
            refs = {_term_ref(t) for t in node_terms[n]}
            if refs:
                enc.append([n, [_ref_json(r) for r in _sort_refs(refs)]])
        return self._set(nodeTerms=json.dumps(enc))

    def getNodeTerms(self) -> dict:
        """``{node: [term]}``; a qualified term comes back as a tuple."""
        raw = str(self.getOrDefault(self.nodeTerms))
        if not raw:
            return {}
        return {_coerce_id(n): [_term_ref(t) for t in ts] for n, ts in json.loads(raw)}

    def setGateSeedProfile(self, profile):
        """``{node: {term: weight}}`` (a term is an id or a ``(featureColumn, term)``
        tuple), or the JSON this Param stores; None / {} clears it. Weights <= 0 are
        dropped."""
        if profile is None or profile == "" or profile == {}:
            return self._set(gateSeedProfile="")
        if isinstance(profile, str):
            profile = {_coerce_id(n): {_term_ref(t): w for t, w in tw}
                       for n, tw in json.loads(profile)}
        for n, tw in profile.items():
            if not isinstance(tw, Mapping):
                raise TypeError(f"gateSeedProfile[{n!r}] is a {type(tw).__name__} "
                                f"({tw!r}); give a {{term: weight}} mapping")
        enc = []
        for n in sorted((_coerce_id(n) for n in profile), key=node_sort_key):
            tw = {}
            for t, w in profile[n].items():
                if float(w) > 0:
                    tw[_term_ref(t)] = float(w)
            if tw:
                enc.append([n, [[_ref_json(r), tw[r]] for r in _sort_refs(tw)]])
        return self._set(gateSeedProfile=json.dumps(enc))

    def getGateSeedProfile(self) -> dict:
        """``{node: {term: weight}}``; a qualified term comes back as a tuple."""
        raw = str(self.getOrDefault(self.gateSeedProfile))
        if not raw:
            return {}
        return {_coerce_id(n): {_term_ref(t): float(w) for t, w in tw}
                for n, tw in json.loads(raw)}

    def _feature_columns(self) -> tuple[list, bool]:
        """(the feature columns, multi-domain?): featuresCols, else [featuresCol]."""
        fcols = list(self.getOrDefault("featuresCols") or [])
        if fcols:
            return fcols, True
        return [self.getOrDefault("featuresCol")], False


# Plain Params get MLlib's setX / getX pair (generated below; a getter the shared
# mixins already define is kept). The structured Params have hand-written ones
# (setDag / setVocabularies / setNodeTerms / setGateSeedProfile), and there is no
# setDagEdges: the DAG is only ever set through setDag's validation.
_PLAIN_PARAMS = (
    "featuresCol", "maxIter", "seed", "topicDistributionCol", "learningOffset",
    "learningDecay", "subsamplingRate", "docConcentration", "topicConcentration",
    "optimizeDocConcentration", "gammaShape", "caviMaxIter", "caviTol", "labelsCol",
    "minDocsPerNode", "unknownLabels", "gateNBg", "gateTpn", "gateWarm",
    "gateOpenSeed", "gateSeedMode", "gateSeedLeaves", "gateClock",
    "gateBackgroundOpen", "gateBackgroundInit", "featuresCols", "engine",
    "localProcesses",
)


def _add_plain_accessors(cls, names):
    for name in names:
        cap = name[0].upper() + name[1:]

        def setter(self, value, _n=name):
            return self._set(**{_n: value})

        def getter(self, _n=name):
            return self.getOrDefault(_n)

        setter.__name__, getter.__name__ = f"set{cap}", f"get{cap}"
        setter.__doc__ = f"Set {name}: see the Param's help text (explainParam)."
        getter.__doc__ = f"The value (or default) of {name}."
        if f"set{cap}" not in vars(cls):
            setattr(cls, f"set{cap}", setter)
        if not hasattr(cls, f"get{cap}"):
            setattr(cls, f"get{cap}", getter)


_add_plain_accessors(_DagGatedLDAParams, _PLAIN_PARAMS)


# MLlib-like defaults: every Param with an analogue on
# pyspark.ml.clustering.LDA takes LDA's default (maxIter 20, learningOffset 1024,
# learningDecay 0.51, subsamplingRate 0.05, docConcentration / topicConcentration
# unset = 1/K) except optimizeDocConcentration, False here (True in MLlib: learned
# alpha starves deep blocks on deep DAGs); gateNBg = 10 makes the flat layout
# (gateTpn = 0) LDA's k = 10; the other gate Params are the simplest working ones
# (one topic per node, the single-round gate).
_DAG_GATED_LDA_DEFAULTS = dict(
    maxIter=20,
    featuresCol="features", topicDistributionCol="topicDistribution",
    learningOffset=1024.0, learningDecay=0.51, subsamplingRate=0.05,
    optimizeDocConcentration=False,
    gammaShape=100.0, caviMaxIter=100, caviTol=1e-3,
    dagEdges="", labelsCol="labels", minDocsPerNode=1, unknownLabels="error",
    gateNBg=10, gateTpn=1,
    gateWarm=0, gateOpenSeed=True, gateSeedMode="balanced", gateSeedLeaves=False,
    gateClock="global", gateBackgroundOpen="start", gateBackgroundInit="random",
    featuresCols=[], vocabularies="", nodeTerms="", gateSeedProfile="",
    engine="spark", localProcesses=0,
    # docConcentration / topicConcentration / seed: no default (isSet; unset = 1/K,
    # 1/K, nondeterministic).
)

# The working preset: the configuration that trains every
# block of a deep DAG on a large corpus. Departures from the defaults, and why:
# - gateNBg 200: a wide shared background soaks up the words common to all
#   documents, so node blocks learn what distinguishes their documents;
# - learningOffset 64, subsamplingRate 0.1, maxIter 60: the topics move within a
#   few dozen mini-batch iterations rather than hundreds;
# - docConcentration 0.5 held fixed (optimizeDocConcentration False): learned alpha
#   collapses towards 1/K, where a document's words go to its ancestors' and the
#   background's blocks and deep blocks stay empty;
# - gateWarm 4 with the balanced open-time seed and leaf seeds: blocks open leaves
#   first, each starting from the term counts of the documents it admits, so a
#   deep block does not start flat against sharp ancestor topics (4 rather than 2:
#   a little less starvation; measured on a clinical corpus with ~2,800 node
#   blocks: 168 vs 205 blocks starved after 150 iterations);
# - gateBackgroundInit "corpus": the background starts at the corpus average, as
#   every node block starts at the term counts of the documents it serves, so a
#   leaf seeded from its documents cannot claim the terms common to all documents
#   before the background learns them. Chosen for that consistency; measured, it is
#   a small trade rather than a gain (same clinical corpus: 30 vs 42 flat blocks,
#   a more general background, per-node prediction within 0.002).
# Blocks the data cannot sustain still starve (decay to the flat prior):
# nodeStatistics() reports them and dropUnsupportedNodes() removes them.
# Not in the preset: minDocsPerNode (scale it to the corpus: a block needs enough
# documents to estimate a topic; ~100 on large corpora), seed, and the column /
# DAG Params.
RECOMMENDED_PARAMS = dict(
    gateNBg=200, gateTpn=1,
    maxIter=60, learningOffset=64.0, learningDecay=0.51, subsamplingRate=0.1,
    docConcentration=[0.5], optimizeDocConcentration=False,
    gammaShape=100.0, caviMaxIter=100, caviTol=1e-3,
    gateWarm=4, gateOpenSeed=True, gateSeedMode="balanced", gateSeedLeaves=True,
    gateBackgroundInit="corpus",
)

# Params whose setter encodes structured input; routed through it from kwargs.
_STRUCTURED = {"dag": "setDag", "vocabularies": "setVocabularies",
               "nodeTerms": "setNodeTerms", "gateSeedProfile": "setGateSeedProfile"}
# A keyword whose Param has another name (the DAG is stored as `dagEdges`).
_PARAM_OF = {"dag": "dagEdges"}


def _doc_alpha(doc_conc, K: int) -> np.ndarray:
    """docConcentration -> a length-K alpha (unset -> 1/K; length 1 -> scalar)."""
    if doc_conc is None:
        return np.full(K, 1.0 / K, dtype=np.float64)
    if len(doc_conc) == 1:
        return np.full(K, float(doc_conc[0]), dtype=np.float64)
    if len(doc_conc) != K:
        raise ValueError(
            f"docConcentration vector must have length K={K} (gate layout), "
            f"got {len(doc_conc)}.")
    return np.asarray(doc_conc, dtype=np.float64)


class _TermIndex:
    """Term id -> index in the CONCATENATED vocabulary, over the feature columns'
    vocabularies.

    The ambiguity rule: a bare term id resolves only if exactly one vocabulary holds
    it. A term held by two or more vocabularies must be written as a
    ``(featureColumn, term)`` pair, else ``resolve`` raises naming the term and the
    columns; a pair resolves in that column's vocabulary only. A term in no
    vocabulary (or a pair whose column lacks it) resolves to None (dropped and
    counted by the caller); a pair naming a column that is not a feature column
    raises.

    Terms are strings and matched exactly."""

    def __init__(self, fcols, vocabs, sizes):
        self.fcols = list(fcols)
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int).tolist()
        self.bounds = offsets
        self.by_col = {}
        self.where: dict = {}
        for m, (c, vocab) in enumerate(zip(fcols, vocabs)):
            self.by_col[c] = {t: offsets[m] + i for i, t in enumerate(vocab)}
            for t in vocab:
                self.where.setdefault(t, []).append(c)

    def resolve(self, ref):
        if isinstance(ref, tuple):
            col, t = ref
            if col not in self.by_col:
                raise ValueError(f"term {ref!r} names column {col!r}, which is not a "
                                 f"feature column ({self.fcols})")
            return self.by_col[col].get(t)
        cols = self.where.get(ref)
        if not cols:
            return None
        if len(cols) > 1:
            raise ValueError(
                f"term {ref!r} is in the vocabularies of {cols}; write it as a "
                f"(featureColumn, term) pair, e.g. ({cols[0]!r}, {ref!r})")
        return self.by_col[cols[0]][ref]


class DagGatedLDAEstimator(_DagGatedLDAParams, Estimator, DriverParamsWritable):
    """MLlib-shaped Estimator wrapping ``DagGatedOnlineLDA``.

    Required: a DAG (``setDag``) and, on the fit DataFrame, ``labelsCol`` plus the
    feature column(s). The node set (which nodes get a topic block) is learned from
    that DataFrame; there is no train/test notion here (split before ``fit``).

    Defaults are MLlib's where a Param has an analogue on
    ``pyspark.ml.clustering.LDA`` (maxIter 20, learningOffset 1024, learningDecay
    0.51, subsamplingRate 0.05, docConcentration and topicConcentration 1/K,
    but optimizeDocConcentration False: MLlib's True starves deep blocks on deep
    DAGs); the gate's are simple: 10 background topics (the
    flat layout, ``gateTpn=0``, is then LDA's k=10), one topic per node, every block
    open from the first iteration. Each Param's help text (``explainParams()``)
    states its default.

    The **recommended preset** (``RECOMMENDED_PARAMS``; build with
    ``DagGatedLDAEstimator.recommended(dag=..., **overrides)``) is the working
    configuration for a deep DAG on a large corpus::

        gateNBg=200, gateTpn=1, maxIter=60, learningOffset=64, learningDecay=0.51,
        subsamplingRate=0.1, docConcentration=[0.5], optimizeDocConcentration=False,
        gammaShape=100, caviMaxIter=100, caviTol=1e-3,
        gateWarm=4, gateOpenSeed=True, gateSeedMode='balanced', gateSeedLeaves=True,
        gateBackgroundInit='corpus'

    i.e. a wide background, a short Robbins-Monro warm-up, a fixed alpha, and the
    leaves-first schedule with every block seeded from its documents' term counts
    when it opens, the background from all documents' counts at iteration 0. Set ``minDocsPerNode`` for the corpus alongside it (a block needs
    enough documents to estimate a topic; ~100 on large corpora). Blocks the data
    cannot sustain still starve: ``nodeStatistics()`` reports them and
    ``dropUnsupportedNodes()`` removes them.

    ``resumeFrom`` continues a checkpoint only when the node set learned from the
    given DataFrame is the checkpoint's (same kept nodes, kept DAG and layout);
    otherwise ``fit`` refuses before training, naming the difference.

    Persistence: ``save`` / ``load`` (MLlib's Params metadata, written and read on
    the driver: ``spark_vi.mllib._common.DriverParamsWritable``) keep every Param, the structured ones (the DAG,
    vocabularies, nodeTerms, gateSeedProfile) as the JSON they are stored as; the
    ``setOnIteration`` callback is not persisted."""

    @classmethod
    def recommended(cls, **overrides) -> "DagGatedLDAEstimator":
        """An estimator with the recommended preset (``RECOMMENDED_PARAMS``) set, then
        ``overrides`` on top (any constructor keyword: ``dag``, ``labelsCol``,
        ``minDocsPerNode``, ``seed``, a preset value to change, ...). An override of
        None CLEARS that Param, so its default / unset meaning returns (e.g.
        ``docConcentration=None``: 1/K)."""
        kw = {k: (list(v) if isinstance(v, list) else v)
              for k, v in RECOMMENDED_PARAMS.items()}
        kw.update(overrides)
        est = cls(**{k: v for k, v in kw.items() if v is not None})
        cleared = [k for k, v in overrides.items() if v is None]
        return est.setParams(**{k: None for k in cleared}) if cleared else est

    @keyword_only
    def __init__(
        self,
        *,
        maxIter: int = 20,
        seed: int | None = None,
        featuresCol: str = "features",
        topicDistributionCol: str = "topicDistribution",
        learningOffset: float = 1024.0,
        learningDecay: float = 0.51,
        subsamplingRate: float = 0.05,
        docConcentration: list[float] | None = None,
        topicConcentration: float | list[float] | None = None,
        optimizeDocConcentration: bool = False,
        gammaShape: float = 100.0,
        caviMaxIter: int = 100,
        caviTol: float = 1e-3,
        dag=None,
        labelsCol: str = "labels",
        minDocsPerNode: int = 1,
        unknownLabels: str = "error",
        gateNBg: int = 10,
        gateTpn: int = 1,
        gateWarm: int = 0,
        gateOpenSeed: bool = True,
        gateSeedMode: str = "balanced",
        gateSeedLeaves: bool = False,
        gateClock: str = "global",
        gateBackgroundOpen: str = "start",
        gateBackgroundInit: str = "random",
        featuresCols: list[str] | None = None,
        vocabularies=None,
        nodeTerms=None,
        gateSeedProfile=None,
        engine: str = "spark",
        localProcesses: int = 0,
        # _PersistenceParams kwargs — see that mixin's docstring; these MUST
        # appear here explicitly (not just on the mixin) for kwarg-style
        # construction.
        saveInterval: int = -1,
        saveDir: str = "",
        resumeFrom: str = "",
    ) -> None:
        super().__init__()
        self._setDefault(**_DAG_GATED_LDA_DEFAULTS)
        self._set_persistence_defaults()
        # Diagnostic-only per-iteration callback (mirrors OnlineLDAEstimator).
        # Stored as an instance attribute — callables aren't MLlib-serializable.
        self._on_iteration = None
        self.setParams(**self._input_kwargs)

    @keyword_only
    def setParams(self, **kwargs) -> "DagGatedLDAEstimator":
        """Set Params by keyword. An explicit None CLEARS that Param (``clear``), so it
        is unset again and its default / unset meaning applies (on a fresh instance:
        stays unset)."""
        for k in [k for k, v in kwargs.items() if v is None]:
            self.clear(self.getParam(_PARAM_OF.get(k, k)))
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        structured = {k: kwargs.pop(k) for k in list(kwargs) if k in _STRUCTURED}
        self._set(**kwargs)
        for k, v in structured.items():
            getattr(self, _STRUCTURED[k])(v)
        return self

    def setOnIteration(
        self, fn: Callable[[int, dict, list[float]], None] | None,
    ) -> "DagGatedLDAEstimator":
        """Register a per-iteration diagnostic callback for the next fit.

        Signature fn(iter_num, global_params, elbo_trace); runs on the driver in
        the fit hot path. Must not mutate global_params. Not persisted."""
        self._on_iteration = fn
        return self

    # ---- input checks -----------------------------------------------------------

    def _domain_sizes(self, dataset, fcols):
        """Each feature column's width: its ML attribute size when the column
        carries one (vectorizer output does), else the first row's vector size.
        Every row is checked against these widths when it is read."""
        for c in fcols:
            if c not in dataset.columns:
                raise ValueError(f"feature column {c!r} is not a column of the input "
                                 f"(columns: {dataset.columns})")
        sizes = []
        for c in fcols:
            md = dataset.schema[c].metadata or {}
            n = (md.get("ml_attr") or {}).get("num_attrs")
            sizes.append(int(n) if n is not None else None)
        if any(s is None for s in sizes):
            first = dataset.select(*fcols).head(1)
            if not first:
                raise ValueError("Cannot fit on an empty DataFrame.")
            sizes = [s if s is not None else int(first[0][i].size)
                     for i, s in enumerate(sizes)]
        return sizes

    def _checked_vocabularies(self, fcols, sizes):
        vocabs = self.getVocabularies()
        if not vocabs:
            return None
        if len(vocabs) != len(fcols):
            raise ValueError(f"vocabularies has {len(vocabs)} list(s) for "
                             f"{len(fcols)} feature column(s) {fcols}")
        for c, v, n in zip(fcols, vocabs, sizes):
            if len(v) != n:
                raise ValueError(f"the vocabulary of {c!r} has {len(v)} terms but its "
                                 f"vectors have size {n}")
        return vocabs

    # ---- seed extras: user ids -> engine ids and concatenated vocab indices ------

    def _ignored_seed_extras(self) -> list:
        """Messages for seed extras and gate options that are set but have no
        effect under the current schedule Params (the fit logs each): all need
        gateWarm > 0; nodeTerms is read only by the balanced open-time seed
        (gateOpenSeed and gateSeedMode='balanced'). gateSeedProfile does not need
        gateOpenSeed: it seeds leaves at iteration 0 and later blocks when they open
        either way. gateBackgroundOpen needs background topics (gateNBg > 0);
        gateBackgroundInit needs them too, and gateBackgroundOpen='start'."""
        nt, prof = self.getNodeTerms(), self.getGateSeedProfile()
        out = []
        if int(self.getOrDefault("gateWarm")) <= 0:
            for name, dflt in (("gateClock", "global"),
                               ("gateBackgroundOpen", "start"),
                               ("gateBackgroundInit", "random")):
                if self.getOrDefault(name) != dflt:
                    out.append(f"{name} is set but ignored: it applies only with the "
                               f"leaves-first schedule (gateWarm > 0; it is 0)")
            for name, v in (("nodeTerms", nt), ("gateSeedProfile", prof)):
                if v:
                    out.append(f"{name} is set but ignored: seeds apply only with the "
                               f"leaves-first schedule (gateWarm > 0; it is 0)")
            return out
        if (int(self.getOrDefault("gateNBg")) <= 0
                and self.getOrDefault("gateBackgroundOpen") != "start"):
            out.append("gateBackgroundOpen is set but ignored: there are no background "
                       "topics (gateNBg is 0)")
        if self.getOrDefault("gateBackgroundInit") != "random":
            if int(self.getOrDefault("gateNBg")) <= 0:
                out.append("gateBackgroundInit is set but ignored: there are no "
                           "background topics (gateNBg is 0)")
            elif self.getOrDefault("gateBackgroundOpen") != "start":
                out.append("gateBackgroundInit is set but ignored: it applies only "
                           "with gateBackgroundOpen='start' (it is "
                           f"{self.getOrDefault('gateBackgroundOpen')!r}; a late "
                           "background is seeded from all documents when it opens)")
        if nt:
            if not bool(self.getOrDefault("gateOpenSeed")):
                out.append("nodeTerms is set but ignored: it is read only by the "
                           "open-time seed, and gateOpenSeed is False")
            elif str(self.getOrDefault("gateSeedMode")) != "balanced":
                out.append("nodeTerms is set but ignored: it is read only by "
                           "gateSeedMode='balanced' (it is "
                           f"{self.getOrDefault('gateSeedMode')!r})")
        return out

    def _translate_seed_extras(self, ns: NodeSet, fcols, sizes, vocabs):
        """(own, profile, summary): `nodeTerms` -> `{engine id: [concat idx]}` and
        `gateSeedProfile` -> `{engine id: {concat idx: weight}}`, the forms the engine's
        seeding reads.

        A node that is not kept (pruned, spliced, or not a DAG node) has its entries
        DROPPED rather than moved to where its labels land: its documents now count
        as its landing nodes' own documents, so its terms belong in their seeds
        rather than being removed from them (nodeTerms), and a profile describes the
        node it names, not its ancestor (gateSeedProfile). Terms in no vocabulary are
        dropped too; both are counted in the summary."""
        nt, prof = self.getNodeTerms(), self.getGateSeedProfile()
        if not nt and not prof:
            return {}, {}, ""
        if vocabs is None:
            raise ValueError("nodeTerms / gateSeedProfile name terms: set vocabularies "
                             "(one list of term ids per feature column)")
        ti = _TermIndex(fcols, vocabs, sizes)
        parts = []

        def resolve_nodes(extra, name, terms_of):
            out, n_unkept, n_terms_dropped = {}, 0, 0
            for node, entry in extra.items():
                e = ns.engine_id.get(node)
                if e is None:
                    n_unkept += 1
                    continue
                got = {}
                for ref, w in terms_of(entry):
                    i = ti.resolve(ref)
                    if i is None:
                        n_terms_dropped += 1
                    else:
                        got[i] = w
                if got:
                    out[e] = got
            parts.append(f"{name}: {len(out)} node(s) used, {n_unkept} not kept "
                         f"dropped, {n_terms_dropped} term(s) in no vocabulary dropped")
            return out

        own = {e: sorted(d) for e, d in resolve_nodes(
            nt, "nodeTerms", lambda ts: ((t, 1.0) for t in ts)).items()} if nt else {}
        pro = resolve_nodes(prof, "gateSeedProfile",
                            lambda tw: tw.items()) if prof else {}
        return own, pro, "; ".join(parts)

    def _gate_seeds(self, docs, lay, vocab_size, bounds, own, prof):
        """(open_seed, init_seed, summary) for the leaves-first schedule.

        The open-time seed is one pass over the documents, the cached RDD or (engine
        'local') the collected list (`gated_init.leaves_first_seeds`), with the
        balanced mode reading `own` (`{engine id: [concat idx]}`); with
        gateSeedLeaves the leaf rows move to the iteration-0 seed. A profile (`{engine id: {concat idx: weight}}`) replaces a
        profiled node's seed in each domain (`bounds` slice) its terms touch: leaves
        at iteration 0, later blocks when they open; other domains keep the count
        seed / init. Under a late gateBackgroundOpen the background rows of the
        open-time seed hold all documents' counts: from the seed pass with
        gateOpenSeed, or, when the seed comes from a profile alone, from one
        all-documents pass (`gated_init.all_documents_counts`), since the engine
        refuses a late background whose seed rows are empty. With an effective
        gateBackgroundInit='corpus' (`_background_init`) the iteration-0 seed's
        background rows hold all documents' counts: from the seed pass, or without
        gateOpenSeed from one all-documents pass."""
        seed = None
        late_bg = (str(self.getOrDefault("gateBackgroundOpen")) != "start"
                   and lay.n_bg > 0)
        corpus_bg = self._background_init(lay.n_bg) == "corpus"
        mode = str(self.getOrDefault("gateSeedMode"))
        leaves = bool(self.getOrDefault("gateSeedLeaves"))
        init = None
        if bool(self.getOrDefault("gateOpenSeed")):
            # Leaf rows go in at iteration 0 (init); the open-time seed keeps the rest.
            from spark_vi.models.topic.gated_init import leaves_first_seeds
            seed, init = leaves_first_seeds(
                docs, lay, vocab_size, mode=mode,
                own_idx=(own if mode == "balanced" else None), leaves=leaves,
                background=str(self.getOrDefault("gateBackgroundOpen")) != "start",
                background_init=corpus_bg)
        n_leaf = n_late = 0
        if prof:
            if init is None:
                init = np.zeros((lay.K, vocab_size), dtype=np.float64)
            for u, w in prof.items():
                row = np.zeros(vocab_size)
                for i, x in w.items():
                    row[i] = x
                doms = sorted({int(np.searchsorted(bounds, i, side="right")) - 1
                               for i in w})
                for k in lay.block[u]:
                    if lay.height(u) == 0:
                        tgt = init
                        n_leaf += 1
                    else:
                        if seed is None:
                            seed = np.zeros((lay.K, vocab_size), dtype=np.float64)
                        tgt = seed
                        n_late += 1
                    for m in doms:
                        lo, hi = bounds[m], bounds[m + 1]
                        tgt[k, lo:hi] = row[lo:hi]
            if not n_leaf and not leaves and not (corpus_bg and init[:lay.n_bg].any()):
                init = None
        bg_note = ""
        if late_bg and seed is not None and not bool(self.getOrDefault("gateOpenSeed")):
            # The profile made the open-time seed: seed the background from every
            # document's counts, as the seed pass does with background=True.
            from spark_vi.models.topic.gated_init import all_documents_counts
            seed[:lay.n_bg] = all_documents_counts(docs, lay, vocab_size)
            bg_note = "; late background seeded from all documents' counts"
        if corpus_bg:
            if init is None:
                init = np.zeros((lay.K, vocab_size), dtype=np.float64)
            if not init[:lay.n_bg].any():
                # No seed pass (gateOpenSeed False): one all-documents pass.
                from spark_vi.models.topic.gated_init import all_documents_counts
                init[:lay.n_bg] = all_documents_counts(docs, lay, vocab_size)
            bg_note += "; background starts at all documents' counts (corpus average)"
        summary = (f"open-time seed "
                   f"{'ON (' + mode + ')' if seed is not None else 'off'}"
                   + ("; leaf blocks seeded at iteration 0 from their own documents"
                      if leaves else "")
                   + (f"; profile seed on {n_leaf} leaf + {n_late} later topic(s), "
                      "count seed elsewhere" if prof else "") + bg_note)
        return seed, init, summary

    # ---- resume -------------------------------------------------------------------

    def _resolve_eta(self, K: int, n_domains: int):
        """topicConcentration -> the engine's eta: unset -> 1/K (a float); one value
        -> that float; one value per domain (n_domains > 1) -> a list."""
        if not self.isSet("topicConcentration"):
            return 1.0 / K
        vals = [float(x) for x in self.getOrDefault("topicConcentration")]
        if not vals or any(not v > 0 for v in vals):
            raise ValueError(f"topicConcentration must be > 0; got {vals}")
        if len(vals) == 1:
            return vals[0]
        if len(vals) != n_domains or n_domains < 2:
            raise ValueError(
                f"topicConcentration has {len(vals)} values; give one, or one per "
                f"feature column ({n_domains} here)")
        return vals

    def _fit_identity(self) -> dict:
        """The `_FIT_IDENTITY_PARAMS` as JSON-ready values (an unset Param is None;
        the seed extras as the canonical JSON they are stored as)."""
        out = {}
        for name in _FIT_IDENTITY_PARAMS:
            p = self.getParam(name)
            v = self.getOrDefault(p) if (self.isSet(p) or self.hasDefault(p)) else None
            out[name] = list(v) if isinstance(v, (list, tuple)) else v
        return out

    def _identity_default(self, name):
        """A fit-identity Param's default as `_fit_identity` stores it (None when the
        Param has no default)."""
        p = self.getParam(name)
        if not self.hasDefault(p):
            return None
        v = self._defaultParamMap[p]
        return list(v) if isinstance(v, (list, tuple)) else v

    def _check_resume_node_set(self, ns: NodeSet, n_bg: int, tpn: int,
                               eta=None) -> None:
        """With ``resumeFrom`` set: refuse, before any training, a checkpoint whose
        node set is not the one just learned from the data.

        The checkpoint's lambda rows are topic blocks of ITS kept nodes, in its
        engine-id order; continuing them on another node set would train each block
        on another node's documents (or fail on a shape inside the engine). So the
        kept nodes, their engine order and kept parents, and the layout (gateNBg,
        gateTpn) must all match. Only the manifest is read (no arrays). A missing
        manifest is left to ``apply_persistence_params``, which names it."""
        resume = str(self.getOrDefault("resumeFrom") or "")
        if not resume:
            return
        from spark_vi.io import fs
        mpath = fs.join(resume, "manifest.json")
        if not fs.exists(mpath):
            return
        md = (json.loads(fs.read_text(mpath)).get("metadata") or {})
        saved = md.get(_NODE_SET_KEY)
        where = f"resumeFrom={resume!r}"
        if not saved:
            raise ValueError(f"{where}: the checkpoint carries no node set "
                             f"(metadata {_NODE_SET_KEY!r}); it was not written by "
                             f"DagGatedLDAEstimator, so it cannot be resumed here")
        old = NodeSet.from_dict(saved)
        old_ids, new_ids = old.user_ids[1:], ns.user_ids[1:]
        fix = ("resume on the data, DAG, minDocsPerNode and unknownLabels the "
               "checkpoint was fitted with, or fit without resumeFrom")
        if set(old_ids) != set(new_ids):
            added = sorted(set(new_ids) - set(old_ids), key=node_sort_key)
            removed = sorted(set(old_ids) - set(new_ids), key=node_sort_key)
            raise ValueError(
                f"{where}: the node set learned from this data is not the "
                f"checkpoint's: {len(added)} kept node(s) added (e.g. {added[:5]}), "
                f"{len(removed)} removed (e.g. {removed[:5]}); the checkpoint keeps "
                f"{len(old_ids)}, this data {len(new_ids)}. Its topic blocks belong to "
                f"its nodes: {fix}")
        if old_ids != new_ids or old.engine_parents != ns.engine_parents:
            moved = [n for n in new_ids
                     if tuple(old.parents.get(n, ())) != tuple(ns.parents[n])]
            raise ValueError(
                f"{where}: the same {len(new_ids)} nodes are kept, but the kept DAG "
                f"differs from the checkpoint's ({len(moved)} node(s) with other kept "
                f"parents, e.g. {moved[:5]}): {fix}")
        lay_old = (int(saved.get("n_bg", -1)), int(saved.get("tpn", -1)))
        if lay_old != (n_bg, tpn):
            raise ValueError(
                f"{where}: the checkpoint's layout is gateNBg={lay_old[0]}, "
                f"gateTpn={lay_old[1]}; this estimator has gateNBg={n_bg}, "
                f"gateTpn={tpn}. Set them to the checkpoint's to resume.")
        saved_eta = md.get(_ETA_KEY)
        if saved_eta is not None and eta is not None:
            new_eta = list(eta) if isinstance(eta, list) else [float(eta)]
            if len(saved_eta) != len(new_eta) \
                    or not np.allclose(saved_eta, new_eta, rtol=1e-12, atol=0.0):
                raise ValueError(
                    f"{where}: the checkpoint was fitted with topicConcentration "
                    f"(eta) {saved_eta}; this estimator resolves it to {new_eta}. "
                    f"A resumed fit keeps the checkpoint's eta: set "
                    f"topicConcentration to it to resume.")
        saved_fit = md.get(_FIT_KEY)
        if saved_fit is not None:
            now = self._fit_identity()
            # A key absent from the checkpoint names a Param added after it was
            # written: read it as the Param's default, the behaviour before the
            # Param existed (a Param with no default reads as None, as unset). A
            # key that is present is compared as stored.
            then = {k: (saved_fit[k] if k in saved_fit else self._identity_default(k))
                    for k in _FIT_IDENTITY_PARAMS}
            diff = [f"{k}: checkpoint {then[k]!r}, this estimator {now[k]!r}"
                    for k in _FIT_IDENTITY_PARAMS if then[k] != now[k]]
            if diff:
                raise ValueError(
                    f"{where}: the checkpoint was fitted with other settings, so "
                    f"continuing it would continue a different model ("
                    + "; ".join(diff) + "). Set them to the checkpoint's to resume.")

    # ---- fit --------------------------------------------------------------------

    def _background_init(self, n_bg: int) -> str:
        """The gateBackgroundInit the engine gets: the Param, except 'random' where
        it is reported ignored (`_ignored_seed_extras`: no background topics, or a
        late gateBackgroundOpen; gateWarm 0 never reaches the engine's schedule)."""
        bi = str(self.getOrDefault("gateBackgroundInit"))
        if n_bg <= 0 or str(self.getOrDefault("gateBackgroundOpen")) != "start":
            return "random"
        return bi

    def _check_gate_options(self) -> None:
        """Refuse a bad gate-schedule option before the node set, the document
        cache and the seed pass (the engine's `set_gate_schedule` would refuse it
        only after them). The enums are checked whatever
        gateWarm is; the step-size Params only when the per-block clock will use
        them (gateClock='block', gateWarm > 0)."""
        clock = self.getOrDefault("gateClock")
        if clock not in DagGatedOnlineLDA._GATE_CLOCKS:
            raise ValueError(f"gateClock must be one of "
                             f"{DagGatedOnlineLDA._GATE_CLOCKS}; got {clock!r}")
        bg_open = self.getOrDefault("gateBackgroundOpen")
        if bg_open not in DagGatedOnlineLDA._BACKGROUND_OPEN:
            raise ValueError(f"gateBackgroundOpen must be one of "
                             f"{DagGatedOnlineLDA._BACKGROUND_OPEN}; got {bg_open!r}")
        bg_init = self.getOrDefault("gateBackgroundInit")
        if bg_init not in DagGatedOnlineLDA._BACKGROUND_INIT:
            raise ValueError(f"gateBackgroundInit must be one of "
                             f"{DagGatedOnlineLDA._BACKGROUND_INIT}; got {bg_init!r}")
        if clock == "block" and int(self.getOrDefault("gateWarm")) > 0:
            kappa = float(self.getOrDefault("learningDecay"))
            tau0 = float(self.getOrDefault("learningOffset"))
            if not 0 < kappa <= 1:
                raise ValueError(f"gateClock='block' needs learningDecay in (0, 1]; "
                                 f"got {kappa!r}")
            if not tau0 > 0:
                raise ValueError(f"gateClock='block' needs learningOffset > 0; "
                                 f"got {tau0!r}")

    @staticmethod
    def _collect_local(rdd):
        """The documents in the driver's memory for engine 'local', collected once
        (``toLocalIterator``: a partition at a time, so ``spark.driver.maxResultSize``
        does not apply). The seed pass and the alpha histogram then read this list,
        so a local fit makes no further pass over Spark."""
        import time
        t0 = time.perf_counter()
        rows = list(rdd.toLocalIterator())
        print(f"{_LOG} local engine: {len(rows)} documents collected to the driver in "
              f"{time.perf_counter() - t0:.1f}s", flush=True)
        return rows

    def _fit_local(self, engine, config, rows, resume_path):
        """The SVI loop in the driver's memory (engine 'local'): ``LocalRunner`` over
        ``localProcesses`` forked workers on the collected documents. The same model,
        schedule, seeds and loop as the Spark engine; the mini-batches are drawn by
        NumPy instead of ``RDD.sample``, so the fit agrees in distribution, not bit
        for bit."""
        from spark_vi.core.local_runner import LocalRunner
        runner = LocalRunner(engine, config=config,
                             processes=int(self.getOrDefault("localProcesses")))
        print(f"{_LOG} local engine: E-step over {runner.processes} process(es)",
              flush=True)
        return runner.fit(rows, resume_from=resume_path,
                          on_iteration=self._on_iteration)

    def _fit(self, dataset) -> "DagGatedLDAModel":
        from spark_vi.core.runner import VIRunner

        fit_engine = str(self.getOrDefault("engine"))
        if fit_engine not in FIT_ENGINES:
            raise ValueError(f"engine must be one of {FIT_ENGINES}; got {fit_engine!r}")
        self._check_gate_options()
        parsed = self._parsed_dag()
        policy = str(self.getOrDefault("unknownLabels"))
        if policy not in UNKNOWN_LABEL_POLICIES:
            raise ValueError(f"unknownLabels must be one of {UNKNOWN_LABEL_POLICIES}; "
                             f"got {policy!r}")
        labels_col = str(self.getOrDefault("labelsCol"))
        check_labels_column(dataset, labels_col)
        fcols, multi = self._feature_columns()
        sizes = self._domain_sizes(dataset, fcols)
        vocabs = self._checked_vocabularies(fcols, sizes)
        vocab_size = int(sum(sizes))
        bounds = np.concatenate([[0], np.cumsum(sizes)]).astype(int).tolist()

        # Support over the fit DataFrame, then prune / land / reduce / splice.
        support, n_docs = count_support_spark(dataset, labels_col, parsed,
                                              unknown_labels=policy)
        if n_docs == 0:
            raise ValueError("Cannot fit on an empty DataFrame.")
        ns = learn_node_set(parsed, support, n_docs=n_docs,
                            min_docs_per_node=int(self.getOrDefault("minDocsPerNode")),
                            unknown_labels=policy)
        print(f"{_LOG} node set: {n_docs} docs; nodes given {len(parsed)} / kept "
              f"{len(ns.nodes)} / pruned {len(ns.pruned)} / spliced {len(ns.spliced)} "
              f"(minDocsPerNode={ns.min_docs_per_node})", flush=True)

        n_bg, tpn = int(self.getOrDefault("gateNBg")), int(self.getOrDefault("gateTpn"))
        lay = DagLayout(ns.engine_parents, n_bg=n_bg, tpn=tpn)
        doc_conc = (self.getOrDefault("docConcentration")
                    if self.isSet("docConcentration") else None)
        eta = self._resolve_eta(lay.K, len(fcols) if multi else 1)
        self._check_resume_node_set(ns, n_bg, tpn, eta=eta)
        seed = self.getOrDefault("seed") if self.isSet("seed") else None
        engine = DagGatedOnlineLDA(
            lay, vocab_size,
            alpha=_doc_alpha(doc_conc, lay.K), eta=eta,
            domains=(sizes if multi else None),      # None = single fused vocab
            gamma_shape=self.getOrDefault("gammaShape"),
            cavi_max_iter=self.getOrDefault("caviMaxIter"),
            cavi_tol=self.getOrDefault("caviTol"), random_seed=seed)
        engine.extra_metadata = {_NODE_SET_KEY: {**ns.to_dict(), "n_bg": n_bg,
                                                 "tpn": tpn},
                                 _ETA_KEY: (list(eta) if isinstance(eta, list)
                                            else [float(eta)]),
                                 _FIT_KEY: self._fit_identity()}
        mbf = float(self.getOrDefault("subsamplingRate"))
        config = VIConfig(
            max_iterations=self.getOrDefault("maxIter"),
            learning_rate_tau0=self.getOrDefault("learningOffset"),
            learning_rate_kappa=self.getOrDefault("learningDecay"),
            mini_batch_fraction=(mbf if 0.0 < mbf < 1.0 else None),
            random_seed=seed,
        )
        # Validate persistence Params and splice checkpoint_dir/interval into
        # VIConfig; resume_path is a Path or None (continues the RM counter).
        config, resume_path = apply_persistence_params(self, config)

        # The labels -> engine frontier map rides a BROADCAST (docs/design/broadcasts.md: no
        # structure in the task closure; the closure holds only the handle).
        sc = dataset.sparkSession.sparkContext
        frontier_bc = sc.broadcast(ns.frontier)

        def _to_doc(row, _fcs=tuple(fcols), _ds=tuple(sizes), _bc=frontier_bc,
                    _lc=labels_col):
            return _row_to_gated_document(row, _fcs, _ds, _bc.value, _lc)

        rdd = (dataset.select(*fcols, labels_col).rdd.map(_to_doc)
               .persist(StorageLevel.MEMORY_AND_DISK))
        try:
            rdd.count()  # materialize for VIRunner's strict cache precondition
            # Engine 'local': the documents the seed pass, the alpha histogram and
            # the fit read, in driver memory; engine 'spark': the cached RDD.
            docs = self._collect_local(rdd) if fit_engine == "local" else rdd
            for msg in self._ignored_seed_extras():
                print(f"{_LOG} WARNING: {msg}", flush=True)
            # Leaves-first gate schedule.
            gw = int(self.getOrDefault("gateWarm"))
            if gw > 0:
                own, prof, extras = self._translate_seed_extras(ns, fcols, sizes, vocabs)
                if extras:
                    print(f"{_LOG} seed extras: {extras}", flush=True)
                open_seed, init_seed, summary = self._gate_seeds(
                    docs, lay, vocab_size, bounds, own, prof)
                engine.set_gate_schedule(
                    gw, open_seed=open_seed, init_seed=init_seed,
                    clock=str(self.getOrDefault("gateClock")),
                    background_open=str(self.getOrDefault("gateBackgroundOpen")),
                    background_init=self._background_init(lay.n_bg),
                    tau0=float(self.getOrDefault("learningOffset")),
                    kappa=float(self.getOrDefault("learningDecay")))
                th = engine._topic_height
                node_H = int(th[lay.n_bg:].max()) if lay.nodes else 0
                bg_at = (f"; background opens at iter {gw * int(th[0])}"
                         if lay.n_bg and th[0] >= 0 else "")
                print(f"{_LOG} leaves-first gate: {gw} iters/level over "
                      f"node heights 0..{node_H}{bg_at} (full gate from iter "
                      f"{gw * engine._gate_H}); {summary}", flush=True)
            # Per-node tied empirical-Bayes alpha: needs the static
            # frontier histogram, which only exists once the document RDD does.
            if bool(self.getOrDefault("optimizeDocConcentration")):
                if fit_engine == "local":
                    from collections import Counter
                    hist = dict(Counter(d.frontier for d in docs))
                else:
                    hist = {fr: int(n) for fr, n in
                            rdd.map(lambda d: d.frontier).countByValue().items()}
                engine.set_alpha_policy(hist, optimize=True)
                print(f"{_LOG} empirical-Bayes alpha on ({len(hist)} "
                      f"frontier groups)", flush=True)
            if fit_engine == "local":
                result = self._fit_local(engine, config, docs, resume_path)
            else:
                result = VIRunner(engine, config=config).fit(
                    rdd, resume_from=resume_path, on_iteration=self._on_iteration)
        finally:
            rdd.unpersist(blocking=False)
            frontier_bc.destroy()

        out_model = DagGatedLDAModel(result)
        for param in self.params:
            if self.isSet(param):
                out_model._set(**{param.name: self.getOrDefault(param)})
            elif self.hasDefault(param):
                out_model._setDefault(**{param.name: self.getOrDefault(param)})
        return out_model


class DagGatedLDAModel(_DagGatedLDAParams, _ResultStagePersistence, Model):
    """MLlib-shaped Model wrapping a trained DagGatedOnlineLDA VIResult.

    ``transform`` appends ``topicDistributionCol`` (theta) by folding each
    document in UNGATED over all K topics with the same CAVI the engine uses at
    train time. The node-keyed accessors (``dag``, ``prunedNodes``, ``splicedNodes``,
    ``unsupportedNodes``, ``nodeSupport``, ``nodeTopics``, ``backgroundTopics``,
    ``describeNodes``, ``nodeStatistics``) answer in the user's node ids; engine ids
    stay internal. ``dropUnsupportedNodes`` returns a new model without the nodes
    whose blocks are flat.

    Persistence (MLlib's): ``save`` / ``write().overwrite().save`` /
    ``load`` and inside a ``PipelineModel``. The stage alone saves / loads on any
    Hadoop-filesystem URI or local path (its metadata goes through the driver); a
    ``Pipeline`` / ``PipelineModel`` save uses MLlib's executor-side metadata I/O and
    needs a shared filesystem (HDFS, GCS) on a multi-node cluster. Layout::

        <path>/metadata/   Params (MLlib's metadata layout), written last
        <path>/result/     the VIResult, in the fit checkpoints' format
                           (spark_vi.io.export.save_result: manifest.json and
                           the params directory it names); the node set rides its
                           metadata (dag_node_set)

    ``load`` refuses a result stamped with another model class. A fit checkpoint
    (``saveDir``) holds only the VIResult: ``DagGatedLDAModel(load_result(saveDir))``
    wraps it (Params at their defaults)."""

    _expected_model_class = "DagGatedOnlineLDA"

    def __init__(self, result) -> None:  # result: VIResult
        super().__init__()
        self._result = result
        self._setDefault(**_DAG_GATED_LDA_DEFAULTS)
        self._set_persistence_defaults()
        md = (result.metadata or {}).get(_NODE_SET_KEY)
        self._node_set = NodeSet.from_dict(md) if md else None
        self._n_bg = int(md["n_bg"]) if md else None
        self._tpn = int(md["tpn"]) if md else None

    @property
    def result(self):
        """The trained VIResult (global_params, elbo_trace, n_iterations, ...)."""
        return self._result

    # ---- node-keyed outputs, user ids throughout ---------------------------

    def _ns(self) -> NodeSet:
        if self._node_set is None:
            raise ValueError("this model carries no node set (its VIResult metadata "
                             f"has no {_NODE_SET_KEY!r}); it was not fitted by "
                             "DagGatedLDAEstimator")
        return self._node_set

    def _frontier_fn(self):
        """The fit's labels -> engine-frontier policy (landing of pruned / spliced
        labels, frontier reduction, unknownLabels): for a readout built on this model's node set."""
        return self._ns().frontier

    def _layout(self) -> DagLayout:
        """The engine layout (engine ids): internal."""
        return DagLayout(self._ns().engine_parents, n_bg=self._n_bg, tpn=self._tpn)

    def dag(self) -> dict:
        """The kept DAG, transitively reduced after pruning and splicing:
        ``{node: [parents]}``, ``[]`` for a top-level node."""
        return {n: [p for p in ps if p is not ROOT]
                for n, ps in self._ns().parents.items()}

    def prunedNodes(self) -> dict:
        """``{dropped node: [landing nodes]}`` for the nodes pruned by
        ``minDocsPerNode``: their labels landed on their nearest kept ancestors. ``[]``
        means no kept ancestor: that label was dropped, and a document whose only
        labels land nowhere is background. (A dropped TOP-level node can still have
        documents through a kept descendant; those documents are not background.)"""
        return {n: list(ls) for n, ls in self._ns().pruned.items()}

    def splicedNodes(self) -> list:
        """The nodes removed as single-child chain links (each admitted exactly its
        one kept child's documents, so its block would have trained on identical
        data); their labels land on their nearest kept ancestors."""
        return list(self._ns().spliced)

    def unsupportedNodes(self) -> dict:
        """``{dropped node: [landing nodes]}`` for the nodes removed by
        ``dropUnsupportedNodes`` (their blocks were flat: the data did not sustain
        them); their labels land on their nearest kept ancestors, ``[]`` = nowhere.
        Empty on a model never cleaned."""
        return {n: list(ls) for n, ls in self._ns().unsupported.items()}

    def nodeSupport(self) -> dict:
        """``{kept node: number of training documents whose label closure reaches
        it}``."""
        return dict(self._ns().support)

    def nodeTopics(self, node) -> list:
        """The topic indices (into the K of ``describeTopics`` / ``transform``) of a
        kept node's block. KeyError names a node that is not kept."""
        ns = self._ns()
        e = ns.engine_id.get(node)
        if e is None:
            why = ("was pruned" if node in ns.pruned else
                   "was spliced" if node in ns.spliced else
                   "was dropped as unsupported" if node in ns.unsupported else
                   "is not a DAG node")
            raise KeyError(f"node {node!r} has no topic block: it {why}")
        lo = self._n_bg + (e - 1) * self._tpn
        return list(range(lo, lo + self._tpn))

    def backgroundTopics(self) -> list:
        """The shared background topics' indices (``0 .. gateNBg-1``)."""
        self._ns()
        return list(range(self._n_bg))

    def describeNodes(self, maxTermsPerTopic: int = 10):
        """DataFrame ``(node, topic, termIndices, termWeights, terms)``: one row per
        topic (background topics have a null node), top terms as in
        ``describeTopics``.

        ``node`` is a STRING column (node ids are strings).

        ``terms`` (``array<string>``, aligned with ``termIndices``) names each term
        from ``vocabularies``: the term id as a string with one feature column, and
        ``"<featureColumn>:<term>"`` with several (``termIndices`` index the
        concatenated vocabulary, so the column says which domain a term is from;
        split at the first ``:`` when column names have none). Null on every row
        when ``vocabularies`` is not set."""
        from pyspark.sql import SparkSession
        from pyspark.sql.types import (ArrayType, DoubleType, IntegerType, StringType,
                                       StructField, StructType)
        ns = self._ns()
        owner = {}
        for n in ns.nodes:
            for k in self.nodeTopics(n):
                owner[k] = n
        names = self._term_names()
        rows = [(owner.get(k),) + r
                + ((None,) if names is None else ([names[i] for i in r[1]],))
                for k, r in enumerate(self._top_terms(maxTermsPerTopic))]
        schema = StructType([
            StructField("node", StringType(), True),
            StructField("topic", IntegerType(), False),
            StructField("termIndices", ArrayType(IntegerType(), False), False),
            StructField("termWeights", ArrayType(DoubleType(), False), False),
            StructField("terms", ArrayType(StringType(), False), True),
        ])
        return SparkSession.builder.getOrCreate().createDataFrame(rows, schema=schema)

    # ---- node statistics and dropping unsupported nodes -------------------

    def _node_stat_rows(self, flatThreshold, supportDomains=None) -> list:
        """One tuple per kept node, in engine order: ``(node, depth, support,
        supportFraction, supportFractionByDomain, mass, dataMassByDomain,
        massToParent, flat)`` (see ``nodeStatistics``). ``supportDomains`` limits which
        domains the ``supportFraction`` minimum reads (None = all)."""
        from spark_vi.eval.topic.sharpness import support_fraction_by_domain
        thr = float(flatThreshold)
        ns, lay = self._ns(), self._layout()
        gp = self._result.global_params
        frac, mass, data = support_fraction_by_domain(gp["lambda"], gp.get("eta"))
        if supportDomains is None:
            dom_idx = None
        else:
            n_dom = frac.shape[1]
            dom_idx = [int(i) for i in supportDomains]
            bad = [i for i in dom_idx if not 0 <= i < n_dom]
            if bad or not dom_idx:
                raise ValueError(f"supportDomains {list(supportDomains)} must be a "
                                 f"non-empty list of domain indices in [0, {n_dom})")
        tmass = mass.sum(axis=1)
        bmass = {e: float(sum(tmass[t] for t in lay.block[e])) for e in lay.nodes}
        rows = []
        for e, u in enumerate(ns.nodes, start=1):
            blk = list(lay.block[e])
            if blk:
                by_dom = [float(x) for x in frac[blk].min(axis=0)]
                dmass = ([float(x) for x in data[blk].sum(axis=0)]
                         if data is not None else None)
                sfrac = min(by_dom if dom_idx is None else [by_dom[i] for i in dom_idx])
            else:
                by_dom, dmass, sfrac = None, None, None
            par = [p for p in ns.engine_parents[e] if p != 0]
            heaviest = max((bmass[p] for p in par), default=None)
            m2p = (bmass[e] / heaviest if heaviest else None)
            rows.append((u, int(lay.depth(e)), int(ns.support[u]), sfrac, by_dom,
                         bmass[e], dmass, m2p,
                         bool(sfrac is not None and sfrac > thr)))
        return rows

    def nodeStatistics(self, flatThreshold: float = 0.5, supportDomains=None):
        """DataFrame, one row per kept node in engine order: how well the
        data sustains each node's topic block. Reporting only: the model is
        unchanged (``dropUnsupportedNodes`` acts on it).

        - ``node`` (string): the node id;
        - ``depth`` (int): the longest path from the synthetic root (top level = 1);
        - ``support`` (long): training documents whose labels' closure reaches the
          node (``nodeSupport()``);
        - ``supportFractionByDomain`` (array<double>, one per domain): the block's
          effective support exp(H(β)) / V_m in each domain
          (``spark_vi.eval.topic.sharpness``): about 0 = sharp, 1 = flat at the
          topicConcentration prior; with ``gateTpn > 1`` the minimum over the block's
          topics;
        - ``supportFraction`` (double): the block's SHARPEST row, the minimum of
          ``supportFractionByDomain``. The rule (walkthrough 2026-11-23): a block is
          flat only when every domain of every one of its topics is flat. Null when
          the layout gives nodes no topics (``gateTpn`` 0);
        - ``mass`` (double): the block's λ mass, all domains (pseudo-counts plus prior);
        - ``dataMassByDomain`` (array<double>): per domain, the block's λ mass minus
          the prior, i.e. the expected tokens assigned to it (what backs a sharp row);
        - ``massToParent`` (double): ``mass`` over its heaviest kept parent's; null
          for a top-level node;
        - ``flat`` (boolean): ``supportFraction > flatThreshold``.

        ``supportDomains`` (sequence of domain indices, default None = all): the
        domains ``supportFraction`` (hence ``flat``) takes its minimum over. A domain
        that only attaches to nodes (rather than carrying their evidence) can let one
        memorized token read as sharp; leaving it out stops it rescuing a block the
        other domains show flat. ``supportFractionByDomain`` and ``dataMassByDomain``
        still report every domain. An index outside the domains raises ValueError.

        A flat block is one the data did not renew: under SVI an unrenewed block
        decays to the prior, whatever it was seeded with."""
        from pyspark.sql import SparkSession
        from pyspark.sql.types import (ArrayType, BooleanType, DoubleType, IntegerType,
                                       LongType, StringType, StructField, StructType)
        rows = list(self._node_stat_rows(flatThreshold, supportDomains))
        schema = StructType([
            StructField("node", StringType(), False),
            StructField("depth", IntegerType(), False),
            StructField("support", LongType(), False),
            StructField("supportFraction", DoubleType(), True),
            StructField("supportFractionByDomain", ArrayType(DoubleType(), False), True),
            StructField("mass", DoubleType(), False),
            StructField("dataMassByDomain", ArrayType(DoubleType(), False), True),
            StructField("massToParent", DoubleType(), True),
            StructField("flat", BooleanType(), False),
        ])
        return SparkSession.builder.getOrCreate().createDataFrame(rows, schema=schema)

    def dropUnsupportedNodes(self, maxSupportFraction: float = 0.5,
                             supportDomains=None) -> "DagGatedLDAModel":
        """A NEW model without the nodes whose block is flat (``nodeStatistics(
        flatThreshold=maxSupportFraction, supportDomains=supportDomains)``'s ``flat``); this
        model is unchanged.

        The node set loses them as pruning would have removed them
        (``spark_vi.dag.nodeset.drop_nodes``): their labels land on their nearest kept
        ancestors (nowhere when none), their kept children re-attach to their nearest
        kept ancestors and the kept DAG is re-reduced, pruned / spliced nodes that
        landed on them land further up, and the engine ids are renumbered. Every
        K-sized fitted array keeps only the surviving topics, background first, then
        the surviving blocks in the NEW engine order: λ (per domain), α, the gate's
        ``gate_open_at`` (and the α trace). Scalars (η, ``gate_iter``) are kept. No
        refit and no re-splice: a surviving block is exactly as fitted, so the
        cleaned model scores documents with the surviving topics' λ unchanged.

        Reported by ``unsupportedNodes()`` and persisted with the node set; a dropped
        node gets no topic block and no gate (and a readout built on this model's
        node set gives it no head). With nothing flat, an
        equivalent copy."""
        flat = [r[0] for r in self._node_stat_rows(maxSupportFraction, supportDomains) if r[-1]]
        return self._without_nodes(flat)

    def _without_nodes(self, nodes) -> "DagGatedLDAModel":
        """The model with the kept nodes `nodes` dropped (see
        ``dropUnsupportedNodes``); any kept nodes, flat or not."""
        from spark_vi.core.result import VIResult
        ns = self._ns()
        n_bg, tpn = self._n_bg, self._tpn
        new_ns = drop_nodes(ns, nodes)
        K_old = n_bg + len(ns.nodes) * tpn
        keep = list(range(n_bg))
        for u in new_ns.nodes:
            lo = n_bg + (ns.engine_id[u] - 1) * tpn
            keep.extend(range(lo, lo + tpn))
        idx = np.asarray(keep, dtype=np.int64)

        def topics(arr, what):
            a = np.asarray(arr)
            if a.ndim == 0:
                return a.copy()
            if a.shape[0] != K_old:
                raise ValueError(f"{what} has leading size {a.shape[0]}, not the "
                                 f"model's K={K_old}")
            return a[idx]

        gp = {}
        for key, v in self._result.global_params.items():
            if key == "lambda":
                gp[key] = ({m: topics(lam, f"lambda[{m}]") for m, lam in v.items()}
                           if isinstance(v, dict) else topics(v, "lambda"))
            elif key in ("alpha", "gate_open_at"):
                gp[key] = topics(v, key)
            elif key == "eta" or np.ndim(v) == 0:
                # eta is per DOMAIN (shape (M,)) or a scalar, never per topic;
                # gate_iter is a scalar. Kept as fitted.
                gp[key] = np.array(v)
            else:
                raise ValueError(f"global parameter {key!r} has shape {np.shape(v)}; "
                                 "dropping nodes knows only lambda, alpha, "
                                 "gate_open_at, eta and scalars")
        traces = dict(self._result.diagnostic_traces or {})
        if "alpha" in traces:
            traces["alpha"] = [topics(a, "the alpha trace")
                               if np.ndim(a) == 1 and np.shape(a)[0] == K_old else a
                               for a in traces["alpha"]]
        md = dict(self._result.metadata or {})
        md[_NODE_SET_KEY] = {**new_ns.to_dict(), "n_bg": n_bg, "tpn": tpn}
        if "K" in md:
            md["K"] = int(idx.size)
        res = VIResult(global_params=gp, elbo_trace=list(self._result.elbo_trace),
                       n_iterations=self._result.n_iterations,
                       converged=self._result.converged, metadata=md,
                       diagnostic_traces=traces)
        return self._copyValues(DagGatedLDAModel(res))

    def _term_names(self):
        """The concatenated vocabulary as display strings (see ``describeNodes``), or
        None without ``vocabularies``. Checked against the trained widths."""
        vocabs = self.getVocabularies()
        if not vocabs:
            return None
        fcols, _ = self._feature_columns()
        if len(vocabs) != len(fcols):
            raise ValueError(f"vocabularies has {len(vocabs)} list(s) for "
                             f"{len(fcols)} feature column(s) {fcols}")
        lam = self._result.global_params["lambda"]
        widths = ([int(lam[k].shape[1]) for k in sorted(lam)] if isinstance(lam, dict)
                  else [int(lam.shape[1])])
        if len(widths) != len(vocabs):
            raise ValueError(f"vocabularies has {len(vocabs)} list(s) but the model "
                             f"has {len(widths)} domain(s)")
        for m, (c, v, w) in enumerate(zip(fcols, vocabs, widths)):
            if len(v) != w:
                raise ValueError(f"vocabulary {m} ({c!r}) holds {len(v)} terms but the "
                                 f"model's domain {m} has width {w}")
        multi = len(fcols) > 1
        return [f"{c}:{t}" if multi else str(t)
                for c, v in zip(fcols, vocabs) for t in v]

    # ---- topic-indexed outputs ---------------------------------------------------

    def vocabSize(self) -> int:
        """V of the trained lambda (summed over domains when multi-domain)."""
        lam = self._result.global_params["lambda"]
        if isinstance(lam, dict):
            return int(sum(v.shape[1] for v in lam.values()))
        return int(lam.shape[1])

    def _beta(self) -> np.ndarray:
        """(K, V) row-normalized topic-word mean, per domain when multi-domain
        (each domain block normalized on its own row, then concatenated)."""
        lam = self._result.global_params["lambda"]
        if isinstance(lam, dict):
            return np.concatenate(
                [lam[m] / lam[m].sum(axis=1, keepdims=True) for m in sorted(lam)],
                axis=1)
        return lam / lam.sum(axis=1, keepdims=True)

    def topicsMatrix(self):
        """Topic-word distribution as an MLlib DenseMatrix of shape (V, K)."""
        from pyspark.ml.linalg import DenseMatrix
        beta = self._beta()
        K, V = beta.shape
        return DenseMatrix(numRows=V, numCols=K, values=beta.T.flatten("F").tolist())

    def trainedAlpha(self) -> np.ndarray:
        """Trained α vector (length K). Method, not @property, to avoid colliding
        with the ``docConcentration`` Param descriptor (docs/design/mllib-stages.md)."""
        return self._result.global_params["alpha"]

    def _top_terms(self, maxTermsPerTopic):
        if maxTermsPerTopic < 1:
            raise ValueError(f"maxTermsPerTopic must be >= 1, got {maxTermsPerTopic}")
        beta = self._beta()
        K, V = beta.shape
        m = min(maxTermsPerTopic, V)
        rows = []
        for k in range(K):
            order = np.argsort(beta[k])[::-1][:m]
            rows.append((int(k), [int(i) for i in order],
                         [float(beta[k, i]) for i in order]))
        return rows

    def describeTopics(self, maxTermsPerTopic: int = 10):
        """DataFrame of (topic, termIndices, termWeights) — top terms per topic
        (term indices in the concatenated vocabulary when multi-domain)."""
        from pyspark.sql import SparkSession
        from pyspark.sql.types import (
            ArrayType, DoubleType, IntegerType, StructField, StructType,
        )
        schema = StructType([
            StructField("topic", IntegerType(), False),
            StructField("termIndices", ArrayType(IntegerType(), False), False),
            StructField("termWeights", ArrayType(DoubleType(), False), False),
        ])
        return SparkSession.builder.getOrCreate().createDataFrame(
            self._top_terms(maxTermsPerTopic), schema=schema)

    def _transform(self, dataset):

        from pyspark.ml.linalg import DenseVector, VectorUDT
        from pyspark.sql import functions as F

        from spark_vi.models.topic.lda import _cavi_doc_inference, _hashed_gamma_init

        lam = self._result.global_params["lambda"]
        # Multi-domain: λ is a per-domain dict {m:(K,V_m)}; the CAVI reads the
        # concatenated (K, V) expElogbeta (each domain normalized on its own row).
        domain_sizes = ([int(lam[m].shape[1]) for m in sorted(lam)]
                        if isinstance(lam, dict) else None)
        expElogbeta = expElogbeta_from_lambda(lam)
        K = expElogbeta.shape[0]

        sc = dataset.sparkSession.sparkContext
        # The (K, V) table goes as a memory-mapped file, one copy per executor rather
        # than one per Python worker (spark_vi.core.broadcast.ship_array); the small
        # parameters still broadcast.
        from spark_vi.core.broadcast import load_shipped, ship_array
        eb_token = ship_array(sc, expElogbeta, "expElogbeta")
        del expElogbeta
        bcast = sc.broadcast({
            "eb_token": eb_token, "alpha": self._result.global_params["alpha"],
            "gamma_shape": float(self.getOrDefault("gammaShape")),
            "cavi_max_iter": int(self.getOrDefault("caviMaxIter")),
            "cavi_tol": float(self.getOrDefault("caviTol")), "K": K,
            "domain_sizes": domain_sizes,
        })

        def _infer(*features):
            p = bcast.value
            if p["domain_sizes"] is not None:
                indices, counts = _concat_domain_features(features, p["domain_sizes"])
            else:
                doc = _vector_to_bow_document(features[0])
                indices, counts = doc.indices, doc.counts
            # Content-deterministic gamma_init: identical docs get identical init on
            # every run, so scoring is reproducible and independent of Spark
            # partition/executor order.
            gamma_init = _hashed_gamma_init(indices, counts, p["K"], p["gamma_shape"])
            gamma, _, _, _ = _cavi_doc_inference(
                indices=indices, counts=counts,
                expElogbeta=load_shipped(p["eb_token"]), alpha=p["alpha"],
                gamma_init=gamma_init,
                max_iter=p["cavi_max_iter"], tol=p["cavi_tol"],
            )
            return DenseVector(gamma / gamma.sum())

        infer_udf = F.udf(_infer, returnType=VectorUDT())
        out_col = self.getOrDefault("topicDistributionCol")
        fcols, _ = self._feature_columns()
        # Broadcast lifetime is the returned DataFrame's (its UDF closure holds
        # bcast); ContextCleaner reclaims it on GC — do NOT eagerly unpersist. The
        # shipped file lives as long as the application (ship_array).
        return dataset.withColumn(out_col, infer_udf(*[F.col(c) for c in fcols]))
