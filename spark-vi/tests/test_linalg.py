import pytest
import numpy as np
from spark_vi.models.topic._linalg import safe_inverse, nearest_spd, topic_correlation

def test_safe_inverse_matches_inv_for_spd():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(5, 5)); M = A @ A.T + np.eye(5)
    assert np.allclose(safe_inverse(M), np.linalg.inv(M))

def test_safe_inverse_repairs_indefinite():
    M = np.diag([1.0, -2.0, 3.0])  # indefinite
    inv = safe_inverse(M)
    w = np.linalg.eigvalsh(inv)
    assert np.all(w > 0)  # SPD result despite indefinite input

def test_nearest_spd_floors_eigenvalues_and_symmetrizes():
    M = np.array([[1.0, 0.9, 0.9],
                  [0.9, 1.0, -0.9],
                  [0.9, -0.9, 1.0]])  # symmetric but indefinite
    S = nearest_spd(M, floor=1e-6)
    assert np.allclose(S, S.T)
    assert np.min(np.linalg.eigvalsh(S)) >= 1e-6 - 1e-12

def test_nearest_spd_is_identity_on_spd():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(4, 4)); M = A @ A.T + np.eye(4)
    assert np.allclose(nearest_spd(M), M)

def test_topic_correlation_unit_diagonal_and_values():
    Sigma = np.array([[4.0, 2.0], [2.0, 9.0]])
    R = topic_correlation(Sigma)
    assert np.allclose(np.diag(R), 1.0)
    assert np.isclose(R[0, 1], 2.0 / np.sqrt(4.0 * 9.0))


def test_safe_inverse_repairs_a_singular_matrix_that_passes_cholesky():
    # A gated covariance whose clipped correlation is exactly 1: rank-deficient, yet
    # Cholesky accepts it on rounding and LU rejects it. Seen in a gated STM fit with a
    # free covariance; the eigenvalue-floor repair must take it, not inv.
    # Built as the M-step builds it: R_ij * std_i * std_j with R_ij clipped to 1.
    a, b = 17.2193833934576, 1.154918718456555
    c = np.sqrt(a) * np.sqrt(b)
    M = np.array([[a, 0.0, c], [0.0, 1.0, 0.0], [c, 0.0, b]])
    np.linalg.cholesky(M)                                # passes on rounding
    with pytest.raises(np.linalg.LinAlgError):
        np.linalg.inv(M)                                 # the old path raised here
    P = safe_inverse(M)
    assert np.all(np.isfinite(P))
    np.testing.assert_allclose(P, P.T)
    assert np.linalg.eigvalsh(P).min() > 0
