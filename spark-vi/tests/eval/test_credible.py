import numpy as np
import pytest
from spark_vi.eval.topic.credible import credible_words

ETA = 0.01

def _lam(rows):
    return np.asarray(rows, dtype=float) + ETA

def test_thin_row_hidden_whole():
    # topic 0: 3 tokens on word 0 (below 20); topic 1: 400 tokens spread
    lam = _lam([[3, 0, 0, 0], [100, 100, 100, 100]])
    rb, = credible_words(lam, ETA)
    assert rb.thin[0] and not rb.shown[0].any()
    assert rb.row_data[0] == pytest.approx(3.0)

def test_word_floor_is_per_word_not_per_row():
    # row has 60 tokens, but word 1 holds only 5 of them
    lam = _lam([[55, 5, 0, 0], [10, 10, 300, 300]])
    rb, = credible_words(lam, ETA)
    assert rb.shown[0, 0] and not rb.shown[0, 1]

def test_sharp_word_with_enough_data_shown():
    # 2,500 tokens on word 0; corpus rate of word 0 is 3000/4500 (word 0 carries
    # 2500 + 500 tokens of 4500), the topic's ~1.0
    lam = _lam([[2500, 0, 0, 0], [500, 500, 500, 500]])
    assert credible_words(lam, ETA)[0].shown[0, 0]

def test_word_over_floor_but_at_corpus_rate_is_hidden():
    # every word has 100 tokens (over the floor) but sits exactly at its corpus rate
    lam = _lam([[100, 100, 100, 100], [100, 100, 100, 100]])
    rb, = credible_words(lam, ETA)
    assert not rb.shown.any()

def test_corpus_rate_from_lambda_and_per_domain_eta():
    lam = {0: _lam([[30, 10], [10, 30]]), 1: np.array([[21.5, 0.5], [0.5, 0.5]])}
    rb0, rb1 = credible_words(lam, [ETA, 0.5])
    assert rb0.corpus_rate == pytest.approx([0.5, 0.5])
    assert rb1.word_data[0, 0] == pytest.approx(21.0)

def test_missing_eta_raises():
    with pytest.raises(ValueError, match="eta"):
        credible_words(_lam([[30, 0]]), None)

def test_eta_length_mismatch_raises():
    with pytest.raises(ValueError, match="eta"):
        credible_words(_lam([[30, 0]]), [ETA, ETA])
