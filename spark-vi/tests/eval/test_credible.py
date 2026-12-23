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
    assert not rb.no_credible[0]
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
    # enough data, nothing distinctive: not thin, but no_credible
    assert not rb.thin.any() and rb.no_credible.all()

def test_corpus_rate_from_lambda_and_per_domain_eta():
    lam = {0: _lam([[30, 10], [10, 30]]), 1: np.array([[21.5, 0.5], [0.5, 0.5]])}
    rb0, rb1 = credible_words(lam, [ETA, 0.5])
    assert rb0.corpus_rate == pytest.approx([0.5, 0.5])
    assert rb1.word_data[0, 0] == pytest.approx(21.0)
    # domain 1's data is 21 + 0 on word 0 only, so its corpus rate is [1, 0]
    assert rb1.corpus_rate == pytest.approx([1.0, 0.0])

def test_missing_eta_raises():
    with pytest.raises(ValueError, match="eta"):
        credible_words(_lam([[30, 0]]), None)

def test_eta_length_mismatch_raises():
    with pytest.raises(ValueError, match="eta"):
        credible_words(_lam([[30, 0]]), [ETA, ETA])

def test_every_row_is_thin_no_credible_or_shown_exactly_once():
    # row 0 thin (3 tokens); row 1 holds most of the corpus, so it sits at the corpus
    # rates (0.25 against 0.24-0.27, inside its credible band): no_credible; row 2 is
    # small and sharp on word 0 (shown)
    lam = _lam([[3, 0, 0, 0], [1000, 1000, 1000, 1000], [100, 0, 0, 0]])
    rb, = credible_words(lam, ETA)
    has_shown = rb.shown.any(axis=1)
    assert rb.thin.tolist() == [True, False, False]
    assert rb.no_credible.tolist() == [False, True, False]
    assert has_shown.tolist() == [False, False, True]
    states = rb.thin.astype(int) + rb.no_credible.astype(int) + has_shown.astype(int)
    assert (states == 1).all()

def test_thin_is_about_data_not_about_the_row_total():
    # 60 tokens spread as 15 per word: the row has data, but no single word reaches
    # the per-word floor of 20, so the row is thin (not no_credible)
    lam = _lam([[15, 15, 15, 15], [0, 0, 500, 500]])
    rb, = credible_words(lam, ETA)
    assert rb.thin[0] and not rb.no_credible[0]

@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_min_data_must_be_positive(bad):
    with pytest.raises(ValueError, match="min_data"):
        credible_words(_lam([[30, 0]]), ETA, min_data=bad)
