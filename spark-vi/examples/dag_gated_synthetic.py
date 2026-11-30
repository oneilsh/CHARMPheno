"""DAG-gated LDA without Spark: recover planted node topics from a simulated corpus.

A planted DAG of seven nodes (two top-level nodes with two children each, and one
node under two of those children) owns one topic per node, five signature words each;
ten background words are used by every document. A document is labelled at one node,
at any depth, and draws its words from the background and from the signature words of
its node and of every ancestor (a "Heart Failure" abstract also says what any "Heart
Diseases" abstract says). One document in eight has no label and only background
words: without them, every document would admit a top-level block, and the background
could hide in those blocks as well as in its own topic.

The fit is the in-memory recipe, pure Python and numpy:

1. ``fit_node_set`` learns the node set from the DAG and the documents' labels;
2. ``NodeSet.frontier`` maps each document's labels to its gate;
3. ``DagLayout`` lays out the topic blocks, ``leaves_first_seeds`` builds the
   leaves-first schedule's seeds;
4. ``LocalRunner`` fits ``DagGatedOnlineLDA``.

Each node block's top five words are compared with the node's planted words.
"""
import numpy as np

from spark_vi.core import LocalRunner, VIConfig
from spark_vi.dag.layout import DagLayout
from spark_vi.dag.nodeset import fit_node_set
from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
from spark_vi.models.topic.gated_init import leaves_first_seeds
from spark_vi.models.topic.types import GatedBOWDocument

# --8<-- [start:simulate]
dag = {"a": None, "b": None,                     # two top-level nodes
       "a1": "a", "a2": "a", "b1": "b", "b2": "b",
       "c": ["a2", "b1"]}                          # a node with two parents
nodes = list(dag)
N_BG, N_SIG = 10, 5                      # background words; signature words per node
V = N_BG + N_SIG * len(nodes)
planted = {u: list(range(N_BG + N_SIG * i, N_BG + N_SIG * (i + 1)))
           for i, u in enumerate(nodes)}


def ancestors(u):
    ps = dag[u] or []
    ps = [ps] if isinstance(ps, str) else ps
    return {u}.union(*(ancestors(p) for p in ps))


rng = np.random.default_rng(0)
labels, words = [], []
for d in range(3000):
    u = (nodes + [None])[rng.integers(len(nodes) + 1)]  # any depth, or no label
    w = list(rng.integers(0, N_BG, size=12))            # the shared background
    for v in (sorted(ancestors(u)) if u else []):
        w += list(rng.choice(planted[v], size=8))
    labels.append([u] if u else [])                     # [] = a background document
    words.append(w)
# --8<-- [end:simulate]

# --8<-- [start:fit]
ns = fit_node_set(dag, labels, min_docs_per_node=20)
lay = DagLayout(ns.engine_parents, n_bg=1, tpn=1)
docs = []
for lab, w in zip(labels, words):
    idx, cnt = np.unique(w, return_counts=True)
    docs.append(GatedBOWDocument(idx.astype(np.int32), cnt.astype(np.float64),
                                 int(cnt.sum()), frontier=ns.frontier(lab)))
open_seed, init_seed = leaves_first_seeds(docs, lay, V, mode="balanced", leaves=True)
model = DagGatedOnlineLDA(lay, V, alpha=0.5, eta=0.05, random_seed=0)
model.set_gate_schedule(3, open_seed=open_seed, init_seed=init_seed)
config = VIConfig(max_iterations=40, random_seed=0)   # full batch: variational EM
result = LocalRunner(model, config, processes=1).fit(docs)
# --8<-- [end:fit]

# --8<-- [start:recovery]
lam = result.global_params["lambda"]             # (K, V): background, then the blocks
recovered = 0
for u in nodes:
    (e,) = ns.frontier([u])                      # the node's engine id
    top = sorted(int(w) for w in np.argsort(lam[lay.block[e][0]])[-N_SIG:])
    hit = len(set(top) & set(planted[u]))
    recovered += hit == N_SIG
    print(f"node {u:>4}: top words {top}  planted {planted[u]}  {hit}/{N_SIG}")
print(f"recovered {recovered} of {len(nodes)} node blocks exactly "
      f"(top five words = the planted five)")
# --8<-- [end:recovery]
