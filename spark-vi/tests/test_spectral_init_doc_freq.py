"""The dense spectral init's opt-in document-frequency anchor floor.

The default candidate floor admits only words at or above the mean marginal; a
topic's anchor, a word only that topic uses, is often rarer than that (on
poliblog5k it excluded 15 of the 20 anchors R's stm picks). ``min_doc_freq``
admits any word seen in that many documents, as the scalable path does.
"""
import numpy as np
import pytest

from spark_vi.models.topic.partition import TopicBlockPartition
from spark_vi.models.topic.spectral_init import (
    document_frequency, find_anchors, spectral_init_beta, word_cooccurrence)
from spark_vi.models.topic.types import STMDocument

K, V = 4, 60


def _corpus(D=1500, seed=0):
    """Topic k owns block [10k, 10k+10); every block word but the first is shared
    with the next topic, so word 10k is topic k's only pure word, and it is rare
    (2% of the topic, below the mean marginal); words 40.. are common to all."""
    rng = np.random.default_rng(seed)
    beta = np.zeros((K, V))
    for k in range(K):
        beta[k, 10 * k:10 * k + 10] = rng.random(10) + 0.5
        beta[k, 40:] = rng.random(20) * 0.3
        beta[k, 10 * k] = 0.02 * beta[k].sum()
    for k in range(K):
        beta[(k + 1) % K, 10 * k + 1:10 * k + 10] += beta[k, 10 * k + 1:10 * k + 10]
    beta /= beta.sum(axis=1, keepdims=True)
    docs = []
    for _ in range(D):
        w = rng.multinomial(40, rng.dirichlet(np.full(K, 0.2)) @ beta)
        i = np.nonzero(w)[0]
        docs.append(STMDocument(indices=i, counts=w[i].astype(float), length=40,
                                x=np.ones(1)))
    return docs


def test_doc_freq_floor_finds_the_rare_pure_anchors():
    docs = _corpus()
    Q = word_cooccurrence(docs, V)
    df = document_frequency(docs, V)
    planted = [0, 10, 20, 30]
    assert all(Q.sum(axis=1)[planted] < Q.sum(axis=1).mean())    # below the mean floor
    assert sorted(find_anchors(Q, K)) != planted                  # the default misses them
    assert sorted(find_anchors(Q, K, doc_freq=df, min_doc_freq=5)) == planted


def test_spectral_init_beta_threads_min_doc_freq():
    docs = _corpus()
    part = TopicBlockPartition(group_var="", background_k=K, foreground=())
    beta = spectral_init_beta(docs, part, V, min_doc_freq=5)
    # each recovered topic carries its own anchor word, which no other topic does
    owner = beta[:, [0, 10, 20, 30]].argmax(axis=0)
    assert sorted(owner.tolist()) == list(range(K))
    default = spectral_init_beta(docs, part, V)
    assert not np.allclose(beta, default)


def test_min_doc_freq_needs_doc_freq():
    Q = np.full((5, 5), 0.04)
    with pytest.raises(ValueError, match="doc_freq"):
        find_anchors(Q, 2, min_doc_freq=5)
