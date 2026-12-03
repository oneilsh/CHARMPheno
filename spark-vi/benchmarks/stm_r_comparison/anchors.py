"""Anchor-candidate rules on the planted corpora of spark-vi's STM tests.

    python anchors.py planted

For each planted corpus used by tests/test_spectral_init.py, test_stm_hardening.py
and test_stm_blockwise_integration.py, the spectral init under three candidate rules:
"mean" (words at or above the mean marginal: spark-vi's dense default), "df5" (words
in at least 5 documents: the scalable path's rule) and "any" (every word with
co-occurrence mass: R's stm, which has no floor). Reports the planted topics the init
recovers (planted_recovery at 0.5 and 0.4), and what the anchors are: their document
frequencies, and how many are "noise words": words with no planted role, carrying
only the planted rows' floor mass (synthetic_ehr_corpus's background words, which
are not a planted row, are not counted).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

from _stm_synth import (gated_ln_corpus, planted_recovery,  # noqa: E402
                        synthetic_ehr_corpus, synthetic_gated_corpus)
from spark_vi.models.topic.partition import TopicBlockPartition  # noqa: E402
from spark_vi.models.topic.spectral_init import (  # noqa: E402
    document_frequency, find_anchors, spectral_init_beta, word_cooccurrence)

RULES = {"mean": None, "df5": 5, "any": 1}


def _floor_only(planted):
    """Words no planted topic uses beyond the rows' floor mass."""
    return planted.max(axis=0) < 10 * planted.min()


def _ehr_noise(planted):
    # synthetic_ehr_corpus draws 50-70% of each document from a background
    # distribution over the first V // 2 words, which is not a planted row; those
    # words are not noise.
    V = planted.shape[1]
    return _floor_only(planted) & (np.arange(V) >= V // 2)


def corpora():
    d, p = synthetic_ehr_corpus(K_rare=6, V=120, D=800, doc_len=30, bg_frac=0.5, seed=2)
    yield "ehr K_rare=6 V=120 (test_spectral_init), K=12", d, p, \
        TopicBlockPartition(group_var="", background_k=12, foreground=()), _ehr_noise(p)
    d, p = synthetic_ehr_corpus(K_rare=8, V=300, D=1500, doc_len=30, bg_frac=0.7, seed=0)
    yield "ehr K_rare=8 V=300 (test_stm_hardening), K=40", d, p, \
        TopicBlockPartition(group_var="", background_k=40, foreground=()), _ehr_noise(p)
    d, part, _S, beta = gated_ln_corpus(group_weights={"A": 0.92, "B": 0.08},
                                        fg_per_group=4, bg_k=6, V=200, D=2000,
                                        doc_len=80, seed=0)
    yield ("gated_ln V=200 (test_stm_blockwise_integration), K=14", d, beta, part,
           _floor_only(beta))
    ug = TopicBlockPartition(group_var="", background_k=part.K, foreground=())
    d2 = [type(x)(indices=x.indices, counts=x.counts, length=x.length, x=x.x,
                  groups=frozenset()) for x in d]
    yield "gated_ln V=200, ungated init, K=14", d2, beta, ug, _floor_only(beta)
    # the same corpus with its vocabulary pruned as R's prepDocuments or a min_df
    # would: words in fewer than 1% of the documents (20) dropped
    df = document_frequency(d2, beta.shape[1])
    keep = np.nonzero(df >= 20)[0]
    remap = -np.ones(beta.shape[1], dtype=np.int64)
    remap[keep] = np.arange(keep.size)
    d3 = []
    for x in d2:
        m = remap[x.indices] >= 0
        if m.sum():
            d3.append(type(x)(indices=remap[x.indices[m]], counts=x.counts[m],
                              length=int(x.counts[m].sum()), x=x.x, groups=frozenset()))
    b3 = beta[:, keep] / beta[:, keep].sum(axis=1, keepdims=True)
    yield (f"gated_ln, ungated init, vocabulary pruned to df >= 20 ({keep.size} words)",
           d3, b3, ug, _floor_only(beta)[keep])


def main():
    print("| corpus | rule | recovered (0.5) | (0.4) | candidates | anchor df min / median "
          "| noise-word anchors | noise words (df median) |")
    print("|---|---|---|---|---|---|---|---|")
    for name, docs, planted, part, noise in corpora():
        V = planted.shape[1]
        df = document_frequency(docs, V)
        Q = word_cooccurrence(docs, V)
        for rule, mdf in RULES.items():
            beta0 = spectral_init_beta(docs, part, V, min_doc_freq=mdf)
            anchors = find_anchors(Q, part.background_k,
                                   **({} if mdf is None else
                                      {"doc_freq": df, "min_doc_freq": mdf}))
            if mdf is None:
                m = Q.sum(axis=1)
                n_cand = int((m >= m[m > 0].mean()).sum())
            else:
                n_cand = int((df >= mdf).sum())
            a_df = df[anchors]
            print(f"| {name} | {rule} | {planted_recovery(beta0, planted)} of "
                  f"{planted.shape[0]} | {planted_recovery(beta0, planted, thresh=0.4)} "
                  f"| {n_cand} of {V} | {a_df.min():.0f} / {np.median(a_df):.0f} | "
                  f"{int(noise[anchors].sum())} of {len(anchors)} | "
                  f"{int(noise.sum())} ({np.median(df[noise]) if noise.any() else 0:.0f}) |",
                  flush=True)


if __name__ == "__main__":
    main()
