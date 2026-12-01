"""How many CAVI sweeps does the reference run per document?

    python ref_sweeps.py

gensim's doc_e_step calls expect_log_sticks once per sweep; counting the calls gives
the sweep count. Measured on the first 500 posts, at the reference's initial state
and at the end of a 150-step reference fit. If a document stops at sweep 2 or 3, its
corpus-stick and document-stick terms (switched on from sweep 4) never entered.
"""
import collections

import numpy as np

import gensim.models.hdpmodel as gh
from common import load_corpus
from gensim_toggles import fit

X, vocab, labels, docs = load_corpus(2000)
corpus = [list(zip(X[d].indices.tolist(), X[d].data.astype(float).tolist()))
          for d in range(X.shape[0])]
id2word = {i: w for i, w in enumerate(vocab)}
orig = gh.expect_log_sticks
calls = [0]


def counting(sticks):
    calls[0] += 1
    return orig(sticks)


for label, chunks in (("initial state", 0), ("after 150 steps", 150)):
    h = fit("ref", corpus, id2word, chunks, 194, seed=0)
    gh.expect_log_sticks = counting
    hist = collections.Counter()
    Elsc = orig(h.m_var_sticks)
    for d in range(500):
        ids = X[d].indices.tolist()
        cts = X[d].data.astype(float).tolist()
        ss = gh.SuffStats(h.m_T, len(ids), 1)
        calls[0] = 0
        h.doc_e_step(ss, Elsc, {w: i for i, w in enumerate(ids)}, ids, cts, h.m_var_converge)
        hist[calls[0]] += 1
    gh.expect_log_sticks = orig
    n = sum(hist.values())
    early = sum(c for k, c in hist.items() if k <= 3)
    print(f"{label}: sweeps per document {dict(sorted(hist.items()))}; "
          f"stopped within the 3-sweep warm-up: {early}/{n} ({100 * early / n:.0f}%)")
