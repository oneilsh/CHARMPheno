"""A DAG-gated leaves-first fit with no Spark at all (scoping report WP6).

The pieces a user needs, all pure Python: `fit_node_set` learns the node set from the
DAG and the documents' labels, `NodeSet.frontier` maps a document's labels to its
gate, `leaves_first_seeds` builds the schedule's seeds from an in-memory list, and
`LocalRunner` fits `DagGatedOnlineLDA`. The test runs that recipe in a fresh
interpreter (the test session has a SparkContext of its own) and checks that no
SparkContext, and so no JVM, was ever started, then that each leaf's topic block
learned words of its own lineage (a structured fit, not noise; recovery itself is
pinned by the estimator and Gibbs-agreement tests: on this toy corpus a parent and
its only child share their words, which the subtree seed does not separate). `pyspark` is still imported (a declared dependency:
`spark_vi.core` exports VIRunner), which needs no Java and starts nothing.
"""
import json
import os
import subprocess
import sys

import pytest

_RECIPE = r"""
import json, sys
import numpy as np
from spark_vi.core import LocalRunner, VIConfig
from spark_vi.dag.layout import DagLayout
from spark_vi.dag.nodeset import fit_node_set
from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
from spark_vi.models.topic.gated_init import leaves_first_seeds
from spark_vi.models.topic.types import GatedBOWDocument

# a -> {b, c}, b -> d. Each node owns 4 signature words; words 0-9 are shared.
dag = {"a": None, "b": "a", "c": "a", "d": "b"}
sig = {"a": range(10, 14), "b": range(14, 18), "c": range(18, 22), "d": range(22, 26)}
V = 26
lineage = {"d": ["a", "b", "d"], "c": ["a", "c"], "b": ["a", "b"]}
rng = np.random.default_rng(0)
labels, docs_words = [], []
for i in range(600):
    lab = ["d", "c", "b"][i % 3]
    words = list(rng.integers(0, 10, size=10))
    for u in lineage[lab]:
        words += list(rng.choice(list(sig[u]), size=6))
    labels.append([lab]); docs_words.append(words)

ns = fit_node_set(dag, labels, min_docs_per_node=20)
lay = DagLayout(ns.engine_parents, n_bg=1, tpn=1)
docs = []
for lab, words in zip(labels, docs_words):
    idx, cnt = np.unique(words, return_counts=True)
    docs.append(GatedBOWDocument(idx.astype(np.int32), cnt.astype(np.float64),
                                 int(cnt.sum()), frontier=ns.frontier(lab)))
open_seed, init_seed = leaves_first_seeds(docs, lay, V, leaves=True)
model = DagGatedOnlineLDA(lay, V, alpha=0.5, eta=0.05, random_seed=0)
model.set_gate_schedule(2, open_seed=open_seed, init_seed=init_seed)
res = LocalRunner(model, VIConfig(max_iterations=30, random_seed=0),
                  processes=2).fit(docs)
lam = res.global_params["lambda"]
top = {}
for u in ("c", "d"):
    (eid,) = ns.frontier([u])
    top[u] = sorted(int(w) for w in np.argsort(lam[lay.block[eid][0]])[-4:])
started = False
if "pyspark" in sys.modules:
    from pyspark import SparkContext
    started = (SparkContext._active_spark_context is not None
               or SparkContext._gateway is not None)
print(json.dumps({"spark_started": started, "top": top,
                  "lineage_words": {u: sorted(w for v in lineage[u] for w in sig[v])
                                    for u in ("c", "d")}}))
"""


@pytest.mark.slow
def test_leaves_first_fit_runs_without_spark():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, "-c", _RECIPE], env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["spark_started"] is False
    for u, words in out["top"].items():
        assert set(words) <= set(out["lineage_words"][u]), (u, words)
