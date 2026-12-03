import numpy as np
import pytest
from spark_vi.models.topic.stm import OnlineSTM
from spark_vi.models.topic.partition import TopicBlockPartition


def _drive_mstep(m, gp, S, N, lr=1.0):
    """Call update_global with a planted scatter S and support N (the only Sigma
    inputs), returning the new Sigma. Other stats are zero-shaped placeholders."""
    K, V, P = m.K, m.V, m.P
    stats = {
        "residual_outer_stat": S,
        "n_pairs_stat": N,
        "lambda_stats": np.zeros((K, V)),
        "XtX": np.zeros((P, P)),
        "XtX_groups": [np.zeros((P, P)) for _ in m._effective_partition().groups],
        "XtMu": np.zeros((P, K)),
        "MuSq": np.zeros(K),
        "n_docs_per_topic": np.ones(K),
    }
    return m.update_global(gp, stats, learning_rate=lr)["Sigma"]


def test_mstep_output_is_unit_diagonal():
    m = OnlineSTM(K=4, vocab_size=8, P=1, random_seed=0,
                  estimate_sigma_diagonal=False)
    gp = m.initialize_global(None)
    S = np.eye(4) * 3.0 + 0.5          # arbitrary PSD-ish scatter
    N = np.full((4, 4), 100.0)
    Sig = _drive_mstep(m, gp, S, N)
    np.testing.assert_allclose(np.diag(Sig), 1.0, atol=1e-12)


def test_mstep_supported_offdiag_is_standardized_correlation():
    m = OnlineSTM(K=3, vocab_size=8, P=1, random_seed=0,
                  estimate_sigma_diagonal=False)
    gp = m.initialize_global(None)
    S = np.array([[4.0, 1.0, 0.0], [1.0, 9.0, 0.0], [0.0, 0.0, 1.0]])
    N = np.full((3, 3), 50.0)
    Sig = _drive_mstep(m, gp, S, N)          # lr=1 -> full move to target
    # r_01 = (S01/N)/sqrt((S00/N)(S11/N)) = 1/sqrt(4*9) = 1/6
    assert abs(Sig[0, 1] - (1.0 / 6.0)) < 1e-9
    assert abs(Sig[1, 0] - (1.0 / 6.0)) < 1e-9


def test_mstep_unsupported_pair_is_lazy_kept():
    m = OnlineSTM(K=3, vocab_size=8, P=1, min_pair_support=10, random_seed=0)
    gp = m.initialize_global(None)
    gp["Sigma"] = np.array([[1.0, 0.2, 0.3], [0.2, 1.0, 0.4], [0.3, 0.4, 1.0]])
    S = np.eye(3) * 2.0
    N = np.full((3, 3), 50.0)
    N[0, 2] = N[2, 0] = 0.0                   # pair (0,2) unsupported
    Sig = _drive_mstep(m, gp, S, N)
    assert abs(Sig[0, 2] - 0.3) < 1e-9        # kept at previous value, not zeroed


def test_mstep_pins_runaway_variance_to_one():
    # A scatter whose free-variance MLE would inflate topic 1's diagonal to 500;
    # block-wise pins it to 1 regardless.
    m = OnlineSTM(K=2, vocab_size=8, P=1, random_seed=0,
                  estimate_sigma_diagonal=False)
    gp = m.initialize_global(None)
    S = np.array([[1.0, 0.0], [0.0, 500.0]])
    N = np.full((2, 2), 20.0)
    Sig = _drive_mstep(m, gp, S, N)
    assert abs(Sig[1, 1] - 1.0) < 1e-12       # pinned, not 500/20


def test_mstep_clamps_mismatched_support_offdiag_to_valid_correlation():
    # Mismatched per-cell support breaks the Cauchy-Schwarz bound: the pair (0,1)
    # is co-active in few docs (N_01=10) but each topic's variance is averaged over
    # many docs (N_ii=100), so the raw standardized value
    #   R_01 = (S_01/N_01)/sqrt((S_00/N_00)(S_11/N_11)) = (8/10)/sqrt((10/100)(10/100)) = 8.0
    # lands far outside [-1,1]. The M-step must clamp it to a valid correlation.
    m = OnlineSTM(K=2, vocab_size=8, P=1, random_seed=0,
                  estimate_sigma_diagonal=False)
    gp = m.initialize_global(None)
    S = np.array([[10.0, 8.0], [8.0, 10.0]])
    N = np.array([[100.0, 10.0], [10.0, 100.0]])
    Sig = _drive_mstep(m, gp, S, N)
    assert abs(Sig[0, 1]) <= 1.0 + 1e-12      # clamped from 8.0 into range
    assert abs(Sig[0, 1] - 1.0) < 1e-12       # positive overshoot -> +1
    np.testing.assert_allclose(np.diag(Sig), 1.0, atol=1e-12)


def test_mstep_estimate_sigma_diagonal_keeps_estimated_variance():
    # estimate_sigma_diagonal=True: the diagonal should carry the estimated
    # per-topic variance (mle_ii = S_ii/N_ii = 200/50 = 4.0 for both topics)
    # instead of being pinned to 1.0. lr=1 -> full move to target, so
    # Sig_ii == mle_ii.
    m = OnlineSTM(K=2, vocab_size=8, P=1, random_seed=0,
                  estimate_sigma_diagonal=True)
    gp = m.initialize_global(None)
    S = np.array([[200.0, 100.0], [100.0, 200.0]])
    N = np.full((2, 2), 50.0)
    Sig = _drive_mstep(m, gp, S, N)
    np.testing.assert_allclose(np.diag(Sig), 4.0, atol=1e-9)
    # off-diagonal = clipped_corr * std_i * std_j = (2/4) * 2 * 2 = 2.0
    # (r_01 = (S01/N)/sqrt((S00/N)(S11/N)) = (100/50)/sqrt(4*4) = 2/4 = 0.5;
    # std_i = std_j = sqrt(4.0) = 2.0)
    assert abs(Sig[0, 1] - 2.0) < 1e-9
    assert abs(Sig[1, 0] - 2.0) < 1e-9


def test_mstep_default_is_the_free_covariance():
    # Default (estimate_sigma_diagonal=None resolves to True, as R's stm estimates
    # Sigma): the M-step target is the sample covariance S / N itself.
    m = OnlineSTM(K=2, vocab_size=8, P=1, random_seed=0)
    assert m.estimate_sigma_diagonal is True
    gp = m.initialize_global(None)
    S = np.array([[4.0, 2.0], [2.0, 4.0]])
    N = np.full((2, 2), 50.0)
    Sig = _drive_mstep(m, gp, S, N)
    np.testing.assert_allclose(Sig, S / N, atol=1e-12)


def test_mstep_unit_diagonal_option_pins_unit_diagonal():
    # estimate_sigma_diagonal=False: the unit-diagonal correlation, the default
    # before 0.2.0; the diagonal stays exactly 1.0.
    m = OnlineSTM(K=2, vocab_size=8, P=1, random_seed=0,
                  estimate_sigma_diagonal=False)
    gp = m.initialize_global(None)
    S = np.array([[4.0, 2.0], [2.0, 4.0]])
    N = np.full((2, 2), 50.0)
    Sig = _drive_mstep(m, gp, S, N)
    np.testing.assert_allclose(np.diag(Sig), 1.0, atol=1e-12)


def test_default_gives_way_to_a_requested_correlation_model():
    # Left unset, the free covariance gives way to the correlation-based Sigma
    # models a caller asks for; asked for together, they conflict.
    assert OnlineSTM(K=2, vocab_size=8, P=1,
                     estimate_global_scale=True).estimate_sigma_diagonal is False
    assert OnlineSTM(K=2, vocab_size=8, P=1,
                     sigma_diagonal_pin=4.0).estimate_sigma_diagonal is False
    with pytest.raises(ValueError):
        OnlineSTM(K=2, vocab_size=8, P=1, sigma_diagonal_pin=4.0,
                  estimate_sigma_diagonal=True)
    # A gated fit takes the free covariance too, starting at Sigma = I (the start
    # it was measured from), and the unit-diagonal correlation when asked for.
    part = TopicBlockPartition("g", background_k=2, foreground=(("a", 1),))
    gated = OnlineSTM(K=3, vocab_size=8, P=1, topic_blocks=part)
    assert gated.estimate_sigma_diagonal is True
    assert gated.sigma_init == 1.0
    assert OnlineSTM(K=3, vocab_size=8, P=1).sigma_init == 20.0
    assert OnlineSTM(K=3, vocab_size=8, P=1, topic_blocks=part,
                     estimate_sigma_diagonal=False).estimate_sigma_diagonal is False
