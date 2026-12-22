"""OnlineSTM: prevalence-only Structural Topic Model as a VIModel.

Generative model:
    For each topic k:  β_k ~ Dirichlet(η)                  # shared, unchanged from LDA
    For each doc d:
        η_d ~ N(Γ x_d, Σ)                                  # logistic-normal prior on logit-θ
        θ_d = softmax(η_d)
        For each token n in d:
            z_dn ~ Categorical(θ_d)
            w_dn ~ Categorical(β_{z_dn})

Variational family:
    q(β_k)  = Dirichlet(λ_k)                               # unchanged from LDA
    q(η_d)  = N(μ_d, ν_d) with full (K,K) ν_d              # Laplace approximation
    q(z_dn) = collapsed via Lee/Seung trick                # unchanged from LDA

Per-doc inference is two-step Laplace (docs/design/stm.md):
    Step (a): L-BFGS finds the MAP point η̂_d.
    Step (b): Analytic Hessian of the negative log joint at η̂_d gives ν_d = H⁻¹.

M-step:
    β:  natural-gradient SVI on λ                          # unchanged from LDA
    Γ:  ridge regression on aggregated XᵀX, Xᵀμ; ρ-blended # stochastic-EM
    Σ:  full (K,K) sample covariance of residuals + ν_d scatter (R's opt.sigma;
        the default), or its unit-diagonal correlation; ρ-blended

References:
    Roberts, Stewart, Airoldi 2016. "A Model of Text for Experimentation in the
        Social Sciences." JASA.
    docs/design/stm.md
"""
from __future__ import annotations

from functools import partial
from typing import Any, Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln

from spark_vi.core.model import VIModel
from spark_vi.models.topic._linalg import safe_inverse
from spark_vi.models.topic.types import STMDocument


def _softmax(eta: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    m = eta.max()
    exp = np.exp(eta - m)
    return exp / exp.sum()


def prior_topic_proportions(Gamma: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Covariate-implied (prior) topic proportions for one document: softmax(Γᵀ x).

    Γᵀx is the prior mean of η_d under the logistic-normal prior
    η_d ~ N(Γᵀ x_d, Σ); pushing it through softmax gives the topic mix the
    document is expected to have from its covariates alone, before any token
    evidence. Averaging this over the corpus yields the α-equivalent
    ``(1/D) Σ_d softmax(Γᵀ x_d)`` the dashboard reports as the default topic
    proportion.

    Γ is (P, K), x is (P,); the result is a length-K probability vector.
    """
    return _softmax(Gamma.T @ x)


def corpus_mean_topic_proportions(Gamma: np.ndarray, X: np.ndarray) -> np.ndarray:
    """α-equivalent: mean over the corpus of per-doc prior proportions.

    Computes ``(1/D) Σ_d softmax(Γᵀ x_d)`` for the design matrix X (D, P).
    Because softmax is nonlinear, this is NOT softmax of the mean covariate
    row — every document's covariates must be pushed through individually and
    then averaged. Returns a length-K probability vector (the mean of
    probability vectors is itself a probability vector).
    """
    eta = X @ Gamma                      # (D, K): row d is Γᵀ x_d
    m = eta.max(axis=1, keepdims=True)
    exp = np.exp(eta - m)
    proportions = exp / exp.sum(axis=1, keepdims=True)
    return proportions.mean(axis=0)


def corpus_mean_topic_proportions_gated(Gamma, X, groups_per_doc, partition):
    """Gating-aware corpus-mean prior proportions: (1/D) Σ_d softmax_allowed(Γᵀ x_d).

    For each document, the softmax is taken over that document's ALLOWED topics
    only (background ∪ its group's foreground, per partition.allowed_indices);
    disallowed topics are exactly 0. So a foreground topic's corpus-mean
    prevalence reflects only its group's share. Γ is (P, K), X is (D, P),
    groups_per_doc is a length-D sequence of frozenset[str].
    """
    import numpy as np
    Gamma = np.asarray(Gamma, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    K = Gamma.shape[1]
    eta = X @ Gamma                                   # (D, K)
    acc = np.zeros(K, dtype=np.float64)
    for d in range(X.shape[0]):
        allowed = partition.allowed_indices(groups_per_doc[d])
        e = eta[d, allowed]
        e = e - e.max()
        p = np.exp(e)
        p = p / p.sum()
        acc[allowed] += p
    return acc / max(X.shape[0], 1)


def _stm_neg_log_joint(
    eta: np.ndarray,
    *,
    indices: np.ndarray,
    counts: np.ndarray,
    expElogbeta: np.ndarray,
    Gamma: np.ndarray,
    Sigma_inv: np.ndarray,
    x: np.ndarray,
) -> float:
    """Negative log joint at η for a single doc.

    f(η) = -Σ_w n_dw · log(p^T expElogβ_·w) + ½(η - Γx)^T Σ⁻¹(η - Γx)
           where p = softmax(η) and Σ⁻¹ is the full (n×n) precision matrix
    """
    # Data term — Jensen lower bound using expElogβ (matches LDA's phi_norm).
    p = _softmax(eta)
    eb_d = expElogbeta[:, indices]                         # (K, n_unique)
    q_w = eb_d.T @ p + 1e-100                              # (n_unique,)
    data_term = -float(np.sum(counts * np.log(q_w)))
    # Prior term — Gaussian with full precision matrix Σ⁻¹.
    diff = eta - Gamma.T @ x                               # (K,)
    prior_term = 0.5 * float(diff @ Sigma_inv @ diff)
    return data_term + prior_term


def _stm_neg_log_joint_grad(
    eta: np.ndarray,
    *,
    indices: np.ndarray,
    counts: np.ndarray,
    expElogbeta: np.ndarray,
    Gamma: np.ndarray,
    Sigma_inv: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    """Gradient of _stm_neg_log_joint at η.

    ∇f(η) = N_d · p - Σ_w n_dw · φ_w + Σ⁻¹(η - Γx)
            where N_d = Σ_w n_dw, φ_w = (p ⊙ β_·w) / (p^T β_·w),
            and Σ⁻¹ is the full (n×n) precision matrix
    """
    p = _softmax(eta)
    eb_d = expElogbeta[:, indices]                         # (K, n_unique)
    q_w = eb_d.T @ p + 1e-100                              # (n_unique,)
    # phi_w (K, n_unique): φ_wk = p_k * expElogβ_kw / q_w. Per-token responsibility.
    phi = (eb_d * p[:, None]) / q_w[None, :]               # (K, n_unique)
    N_d = float(np.sum(counts))
    data_grad = N_d * p - phi @ counts                     # (K,)
    diff = eta - Gamma.T @ x                               # (K,)
    prior_grad = Sigma_inv @ diff                          # (K,)
    return data_grad + prior_grad


def _stm_neg_log_joint_hessian(
    eta: np.ndarray,
    *,
    indices: np.ndarray,
    counts: np.ndarray,
    expElogbeta: np.ndarray,
    Gamma: np.ndarray,
    Sigma_inv: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    """Hessian of _stm_neg_log_joint at η.

    H(η) = N_d · (diag(p) - p p^T) - Σ_w n_dw · (diag(φ_w) - φ_w φ_w^T) + Σ⁻¹
           where Σ⁻¹ is the full (n×n) precision matrix
    """
    p = _softmax(eta)
    eb_d = expElogbeta[:, indices]                         # (K, n_unique)
    q_w = eb_d.T @ p + 1e-100                              # (n_unique,)
    phi = (eb_d * p[:, None]) / q_w[None, :]               # (K, n_unique)
    N_d = float(np.sum(counts))

    # N_d · (diag(p) - p p^T)
    H_data_pos = N_d * (np.diag(p) - np.outer(p, p))
    # Σ_w n_dw · (diag(φ_w) - φ_w φ_w^T) — accumulate weighted by counts.
    # diag part: Σ_w n_dw · diag(φ_w) = diag(φ @ counts)
    diag_term = np.diag(phi @ counts)
    # outer part: Σ_w n_dw · φ_w φ_w^T = (φ * counts) @ φ.T
    outer_term = (phi * counts[None, :]) @ phi.T
    H_data_neg = diag_term - outer_term

    H_prior = Sigma_inv
    return H_data_pos - H_data_neg + H_prior


# Condition-number cap used only when a non-PD Hessian must be repaired and no
# prior precision is given (see _spd_inverse). Caps the inverse's largest
# eigenvalue at 1 / (cap * lambda_max).
_HESSIAN_COND_CAP = 1e-10


def _spd_inverse(H: np.ndarray, prior_precision: np.ndarray | None = None) -> np.ndarray:
    """Inverse of a Hessian that is *meant* to be positive-definite.

    The per-doc neg-log-joint is NOT globally convex — its data term is a
    difference of two log-sum-exp functions — so the Hessian H at the L-BFGS
    point can fail to be positive-definite when the prior is weak (large Σ) or
    L-BFGS stopped short of the true mode. A raw np.linalg.inv would then return
    a non-SPD "covariance" with negative variances, silently corrupting the
    residual_outer_stat scatter (which adds the ν_d sub-block) and the Gaussian
    KL (whose slogdet would flip sign).

    Fast path: if H is PD (Cholesky succeeds) return inv(H), symmetrized — the
    overwhelmingly common case. ``np.linalg.inv`` goes through an LU factorization,
    so its result is symmetric only to rounding (entries of a 4x4 inverse differ
    across the diagonal by ~1e-8 relative); ν_d enters the Σ scatter, and when the
    fitted correlation is close to singular that asymmetry alone pushed Σ's smallest
    eigenvalue to -5e-9 (the nightly failure of 2026-12-04). Averaging with the
    transpose costs nothing and makes every downstream Σ exactly symmetric.

    Repair path: floor H's eigenvalues and rebuild the inverse. The floor is the
    smallest eigenvalue of ``prior_precision`` (the prior's Σ⁻¹ over the same
    coordinates) when it is given. H = (data Hessian) + Σ⁻¹, so wherever the data
    term is locally convex H ⪰ Σ⁻¹ and ν = H⁻¹ ⪯ Σ: the data never leaves a
    document less certain than the prior. When H is not PD the floor restores
    that bound in the directions it repairs, so a repaired ν is at most the
    prior's largest variance (a PD H is inverted as it is, as R does). The
    earlier floor, λ_max(H)·1e-10, let a single document's
    ν reach about 1e10 in such a direction; added into the Σ scatter that one
    document set the scale of the whole M-step, and with a free Σ diagonal the
    variance ran away (on poliblog5k, a median diagonal of 679 after the first
    M-step and 5e8 after six; benchmarks/stm_r_comparison/results.md). R's stm
    bounds ν the same way in spirit, by raising H's diagonal to diagonal
    dominance (hpbcpp in STMCfuns.cpp). Without ``prior_precision`` the old
    condition-number floor is used.
    """
    try:
        np.linalg.cholesky(H)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(0.5 * (H + H.T))
        floor = max(w.max() * _HESSIAN_COND_CAP, 1e-12)
        if prior_precision is not None:
            floor = max(floor, float(np.linalg.eigvalsh(
                0.5 * (prior_precision + prior_precision.T)).min()))
        w = np.maximum(w, floor)
        return (V * (1.0 / w)) @ V.T
    inv = np.linalg.inv(H)
    return 0.5 * (inv + inv.T)


def _factored_gated_sigma(S, N, bg_scatter_groups, Sigma, partition, bfree,
                          min_support, *, ridge=1e-8):
    """Σ M-step target for a gated fit: the factored-likelihood MLE (monotone missing data).

    Why this shape. Under gating a document observes η only on its allowed set
    B ∪ F_g (background plus its group's foreground block), so the η sample is a
    monotone missing-data pattern: every document observes B, a group's documents
    also observe F_g. Its Gaussian likelihood factors (Anderson 1957; Little & Rubin
    2019, §7.2) as

        L = Π_all docs N(η_B; 0, Σ_BB) · Π_g Π_{d in g} N(η_Fg; W_g η_B, Ψ_g),

    whose factors have disjoint parameters, so each is maximized on its own:

        Σ_BB = S_BB / D                        (every document)
        W_g  = S^g_FB (S^g_BB)⁻¹               (regression of F_g on B, group g)
        Ψ_g  = (S^g_FF − W_g S^g_BF) / n_g     (its residual covariance)

    and Σ is reassembled as Σ_FgB = W_g Σ_BB, Σ_FgFg = Ψ_g + W_g Σ_BB W_gᵀ. The
    per-pair estimator (S_ij / N_ij over each pair's own documents) mixes moments of
    different document subsets, which need not form a covariance: on clinical fits
    it left Σ_AA with eigenvalues near −1.8 (issue #19). This one is the MLE of one
    Gaussian, so every Σ_AA is positive definite by construction, and with no groups
    it reduces to S / D, R's opt.sigma.

    Cross-group blocks, which no single-label document observes, are set to
    W_g Σ_BB W_hᵀ: foreground blocks conditionally independent given the
    background. That completes Σ to a positive-definite joint, so a multi-label
    document's allowed set is positive definite too; its scatter enters the
    background and each of its groups' regressions, and its cross-foreground
    product is not used.

    A group with fewer than ``min_support`` documents in the batch keeps the
    (W_g, Ψ_g) implied by the current Σ, recomposed with the new Σ_BB: its
    conditional structure is kept, as the per-pair path lazy-keeps its entries.
    ``ridge`` (relative to the mean background variance) only guards an exactly
    singular S^g_BB; each document's Laplace covariance already makes it PD.

    Returns (target, supported): target is K×K, supported marks the free×free
    entries it sets (the reference row and column are left to the caller).
    """
    K = Sigma.shape[0]
    target = Sigma.copy()
    supported = np.zeros((K, K), dtype=bool)
    nb = len(bfree)
    groups = partition.groups
    blocks = [np.asarray(partition.block_indices(g), dtype=np.int64) for g in groups]
    # Documents seen by the background (every document) and by each group.
    D = float(N[bfree[0], bfree[0]]) if nb else 0.0
    if nb and D < min_support:
        return target, supported                     # no information: lazy-keep all
    if nb:
        Sig_BB = S[np.ix_(bfree, bfree)] / D
        Sig_BB = 0.5 * (Sig_BB + Sig_BB.T)
        old_BB = Sigma[np.ix_(bfree, bfree)]
    W, Psi = [], []
    for gi, F in enumerate(blocks):
        n_g = float(N[F[0], F[0]]) if len(F) else 0.0
        if len(F) == 0:
            W.append(np.zeros((0, nb))); Psi.append(np.zeros((0, 0))); continue
        if n_g >= min_support:
            S_FF = S[np.ix_(F, F)]
            if nb:
                S_BB = bg_scatter_groups[gi]
                S_FB = S[np.ix_(F, bfree)]
                lam = ridge * max(float(np.trace(S_BB)) / nb, 1e-300)
                W_g = np.linalg.solve(S_BB + lam * np.eye(nb), S_FB.T).T
                Psi_g = (S_FF - W_g @ S_FB.T) / n_g
            else:
                W_g = np.zeros((len(F), 0)); Psi_g = S_FF / n_g
        else:                                        # absent: keep the conditional
            if nb:
                W_g = np.linalg.solve(old_BB, Sigma[np.ix_(bfree, F)]).T
                Psi_g = Sigma[np.ix_(F, F)] - W_g @ Sigma[np.ix_(bfree, F)]
            else:
                W_g = np.zeros((len(F), 0)); Psi_g = Sigma[np.ix_(F, F)].copy()
        # Ψ_g is a Schur complement of a PD scatter, so PD; floor its spectrum
        # against rounding.
        w, V = np.linalg.eigh(0.5 * (Psi_g + Psi_g.T))
        w = np.maximum(w, max(float(w.max()), 1e-300) * 1e-10)
        W.append(W_g); Psi.append((V * w) @ V.T)
    if nb:
        target[np.ix_(bfree, bfree)] = Sig_BB
        supported[np.ix_(bfree, bfree)] = True
    for gi, F in enumerate(blocks):
        if len(F) == 0:
            continue
        if nb:
            FB = W[gi] @ Sig_BB
            target[np.ix_(F, bfree)] = FB
            target[np.ix_(bfree, F)] = FB.T
            supported[np.ix_(F, bfree)] = supported[np.ix_(bfree, F)] = True
        for hi in range(gi, len(blocks)):
            H = blocks[hi]
            if len(H) == 0:
                continue
            blk = W[gi] @ Sig_BB @ W[hi].T if nb else np.zeros((len(F), len(H)))
            if hi == gi:
                blk = blk + Psi[gi]
                blk = 0.5 * (blk + blk.T)
            target[np.ix_(F, H)] = blk
            target[np.ix_(H, F)] = blk.T
            supported[np.ix_(F, H)] = supported[np.ix_(H, F)] = True
    return target, supported


def _stm_doc_inference(
    *,
    indices: np.ndarray,
    counts: np.ndarray,
    expElogbeta: np.ndarray,
    Gamma: np.ndarray,
    Sigma_inv_allowed: np.ndarray,
    x: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-4,
    allowed: np.ndarray | None = None,
    reference: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-doc Laplace approximation, optionally restricted to an allowed topic
    set and optionally with one topic pinned to eta=0 (the reference).

    Sigma_inv_allowed is the MARGINAL precision over the allowed set: it equals
    inv(Sigma_{A,A}), the inverse of the sub-block of Sigma restricted to the
    allowed topics A. This is the correct prior for hard gating (inactive topics
    integrated out under the joint Gaussian, per spec Q4). It differs from the
    conditional precision (the sub-block of the inverse) whenever Sigma has
    off-diagonal structure. For a non-gated doc allowed = all topics and both
    coincide. The caller is responsible for computing Sigma_inv_allowed and
    passing it in (see local_update's _marginal_precision cache).

    When allowed is None, optimizes over all K topics. When allowed is a sorted
    index array, L-BFGS runs only on those topics; disallowed topics are filled
    with eta=-inf (theta exactly 0) and nu_d=0.

    When reference is a topic id (which must be in allowed), that topic's eta is
    held at 0 and only the other allowed topics are optimized. softmax([nu, 0])
    removes the translation degeneracy. Fixing a coordinate to a constant makes
    the reduced gradient/Hessian the corresponding sub-block of the full ones,
    so we reuse the existing grad/Hessian and just delete the reference row/col.
    The reference stays a real topic: its exp(0)=1 is in the softmax denominator
    and it still contributes to the data term. In the returned arrays the
    reference has eta_hat=0 (finite) and nu_d row/col exactly 0 (it is pinned, so
    it carries no posterior variance).
    """
    K = expElogbeta.shape[0]
    if allowed is None:
        allowed = np.arange(K, dtype=np.int64)
    sub_expElogbeta = expElogbeta[allowed]
    sub_Gamma = Gamma[:, allowed]
    n_sub = allowed.shape[0]
    common = dict(
        indices=indices, counts=counts, expElogbeta=sub_expElogbeta,
        Gamma=sub_Gamma, Sigma_inv=Sigma_inv_allowed, x=x,
    )

    if reference is None:
        # Canonical path — unchanged from before.
        eta0 = np.zeros(n_sub, dtype=np.float64)
        f = partial(_stm_neg_log_joint, **common)
        g = partial(_stm_neg_log_joint_grad, **common)
        result = minimize(f, x0=eta0, jac=g, method="L-BFGS-B",
                          options={"maxiter": max_iter, "gtol": tol})
        sub_eta = result.x
        H = _stm_neg_log_joint_hessian(sub_eta, **common)
        sub_nu = _spd_inverse(H, Sigma_inv_allowed)
        eta_hat = np.full(K, -np.inf, dtype=np.float64)
        eta_hat[allowed] = sub_eta
        nu_d = np.zeros((K, K), dtype=np.float64)
        nu_d[np.ix_(allowed, allowed)] = sub_nu
        return eta_hat, nu_d, int(result.nit)

    # Reference parameterization: pin `reference` at eta=0, optimize the rest.
    if reference not in allowed:
        raise ValueError(
            f"reference={reference} is not in allowed={list(allowed)}; "
            "the reference topic must be a member of the allowed set"
        )
    ref_pos = int(np.searchsorted(allowed, reference))
    free = np.array([i for i in range(n_sub) if i != ref_pos], dtype=np.int64)

    def _full(nu_free: np.ndarray) -> np.ndarray:
        eta_sub = np.zeros(n_sub, dtype=np.float64)   # reference position stays 0
        eta_sub[free] = nu_free
        return eta_sub

    def f_free(nu_free: np.ndarray) -> float:
        return _stm_neg_log_joint(_full(nu_free), **common)

    def g_free(nu_free: np.ndarray) -> np.ndarray:
        return _stm_neg_log_joint_grad(_full(nu_free), **common)[free]

    result = minimize(f_free, x0=np.zeros(free.shape[0], dtype=np.float64),
                      jac=g_free, method="L-BFGS-B",
                      options={"maxiter": max_iter, "gtol": tol})
    eta_sub = _full(result.x)
    H_full = _stm_neg_log_joint_hessian(eta_sub, **common)   # (n_sub, n_sub)
    H_free = H_full[np.ix_(free, free)]
    sub_nu_free = _spd_inverse(H_free, Sigma_inv_allowed[np.ix_(free, free)])

    eta_hat = np.full(K, -np.inf, dtype=np.float64)
    eta_hat[allowed] = eta_sub                  # reference -> 0, free -> nu
    nu_d = np.zeros((K, K), dtype=np.float64)
    free_topics = allowed[free]
    nu_d[np.ix_(free_topics, free_topics)] = sub_nu_free
    return eta_hat, nu_d, int(result.nit)


# Maximum step-halvings in the _stm_doc_newton_polish backtracking line search.
# The Newton direction -H_free^{-1} g is a guaranteed descent direction (H_free
# is made SPD by _spd_inverse), so a small enough step always decreases the
# objective; 25 halvings (down to ~3e-8 of the raw step) is an ample safety
# margin that in practice trips only for the first step off a dropped
# high-mass topic. This is a stability guard, not a fitted constant.
_NEWTON_POLISH_MAX_BACKTRACK = 25


def _stm_doc_newton_polish(
    *,
    indices: np.ndarray,
    counts: np.ndarray,
    expElogbeta: np.ndarray,
    Gamma: np.ndarray,
    Sigma_inv_allowed: np.ndarray,
    x: np.ndarray,
    allowed: np.ndarray,
    reference: int | None,
    eta_warm: np.ndarray,
    max_steps: int,
    tol: float,
) -> tuple[np.ndarray, int]:
    """Warm-start Newton "downdate" of the per-doc MAP over a reduced allowed set.

    This is the FAST, APPROXIMATE sibling of ``_stm_doc_inference``'s cold
    L-BFGS solve, built for the leave-one-topic-out predictive-gain ablation
    (spark_vi/mllib/topic/predictive_gain.py): given the full-allowed-set mode
    ``eta_warm`` (already solved once, cold), it re-finds the mode over a
    SMALLER allowed set (one topic removed) by taking a few Newton steps
    warm-started at ``eta_warm[allowed]`` instead of re-running L-BFGS from
    η=0. It reuses the SAME analytic primitives and the SAME reference-pinning
    sub-space/free-index structure ``_stm_doc_inference`` documents (pin the
    reference at η=0, delete its row/col so the reduced grad/Hessian are the
    corresponding sub-blocks of the full ones), differing ONLY in optimizer:
    warm-started damped Newton here vs. cold L-BFGS there.

    APPROXIMATION, not oracle. Dropping a topic changes the softmax
    normalization of θ = softmax(η) over the surviving topics; a single Newton
    step from the full mode captures that renormalization only to first order,
    so it is EXACT only in the limit of steps. ``_stm_doc_inference`` (the cold
    solve) therefore remains the correctness oracle this path is validated
    against (see tests/test_predictive_gain.py's fast-vs-cold agreement gate).
    For a low-mass topic one step is essentially exact (removing it barely
    moves the mode); for a high-mass topic the move is large and locally
    non-convex, which is why the caller raises ``max_steps`` for those and why
    the line search below is needed.

    Damping (Armijo backtracking). A raw full Newton step from the full mode
    can OVERSHOOT when the objective is locally non-convex (removing a high-θ
    topic forces a large move). Because ``_spd_inverse`` makes ``H_free`` SPD,
    -H_free^{-1} g is always a descent direction, so halving the step until the
    negative-log-joint actually decreases (Armijo, same spirit as the recorded-
    posterior line search elsewhere in this codebase) guarantees monotone
    progress toward the mode and never diverges. If no decrease is found within
    ``_NEWTON_POLISH_MAX_BACKTRACK`` halvings the point is treated as converged
    (gradient ≈ 0) and the loop stops.

    Returns ``(eta_hat, n_accepted)``: a length-K ``eta_hat`` with the polished
    η on ``allowed`` and -inf off it — the SAME convention as
    ``_stm_doc_inference`` — plus ``n_accepted``, the number of Newton steps
    the line search actually accepted (each strictly reduced the objective).
    ``n_accepted == 0`` is the diagnostic the caller uses to detect a STALL:
    the warm start sits in a region where no damped Newton step descends, which
    empirically coincides with a dropped HIGH-mass topic pushing the objective
    into the non-convex/steep region where the cold L-BFGS oracle itself
    terminates at a start-dependent early point (line-search abort). A warm
    start in a DIFFERENT basin than the oracle's η=0 start cannot reproduce the
    oracle there, so the caller falls back to the exact cold solve on a stall
    (see ``doc_predictive_gain``); when ``n_accepted > 0`` the polish tracks the
    cold oracle to a tight tolerance. ``eta_warm`` is a full-K vector whose
    ``allowed`` entries (a subset of the full mode's allowed set) are finite;
    ``reference`` (if given) MUST be in ``allowed`` (the caller guarantees it,
    exactly as ``_stm_doc_inference`` requires).
    """
    K = expElogbeta.shape[0]
    sub_expElogbeta = expElogbeta[allowed]
    sub_Gamma = Gamma[:, allowed]
    n_sub = allowed.shape[0]
    common = dict(
        indices=indices, counts=counts, expElogbeta=sub_expElogbeta,
        Gamma=sub_Gamma, Sigma_inv=Sigma_inv_allowed, x=x,
    )

    eta_sub = np.array(eta_warm[allowed], dtype=np.float64)   # copy of the warm start
    if reference is None:
        free = np.arange(n_sub, dtype=np.int64)
    else:
        ref_pos = int(np.searchsorted(allowed, reference))
        eta_sub[ref_pos] = 0.0                                # pin the reference at η=0
        free = np.array([i for i in range(n_sub) if i != ref_pos], dtype=np.int64)

    n_accepted = 0
    for _ in range(max_steps):
        g = _stm_neg_log_joint_grad(eta_sub, **common)[free]
        H_free = _stm_neg_log_joint_hessian(eta_sub, **common)[np.ix_(free, free)]
        step = _spd_inverse(H_free, Sigma_inv_allowed[np.ix_(free, free)]) @ g   # descent dir = -step
        f0 = _stm_neg_log_joint(eta_sub, **common)
        t = 1.0
        accepted = False
        for _bt in range(_NEWTON_POLISH_MAX_BACKTRACK + 1):
            eta_try = eta_sub.copy()
            eta_try[free] = eta_sub[free] - t * step
            if _stm_neg_log_joint(eta_try, **common) <= f0:
                accepted = True
                break
            t *= 0.5
        if not accepted:
            break                                             # no descent: stall/converged
        eta_sub = eta_try
        n_accepted += 1
        if np.linalg.norm(t * step) < tol:
            break

    eta_hat = np.full(K, -np.inf, dtype=np.float64)
    eta_hat[allowed] = eta_sub
    return eta_hat, n_accepted


def _pooled_gamma(XtX, XtY, YtY, n, *, max_iter=1000, tol=1e-4, b0=1.0, d0=1.0):
    """Γ's M-step as R's stm does it (``gamma.prior = "Pooled"``, the default):
    per topic, variational Bayesian linear regression of the documents' MAP η̂_·k
    on the covariates, with a hyperprior on the noise precision and on one shared
    precision of the coefficients (``vb.variational.reg`` in ``STMmu.R``, after
    Wand's mean-field linear models). Returns the (P, n_topics) posterior means.

    Why this and not least squares: a design with many columns (a spline basis, a
    factor with many levels) has coefficients the documents identify weakly; the
    shared precision E[a] is learned from how large the coefficients are, so it
    shrinks them toward 0 as much as the data say they can bear, instead of a fixed
    ridge. The first column is not penalized: R builds the design with
    ``model.matrix``, whose first column is the intercept, and so does a spark-vi
    formula. (A design whose first column is not an intercept gets R's treatment
    too: that column is the unpenalized one.)

    The iteration only needs the sufficient statistics XᵀX, Xᵀy, yᵀy and n of
    each topic, which is what lets it run on the aggregated (and, in minibatch
    mode, corpus-scaled) statistics:

        V   = (τ XᵀX + diag(0, E[a], ..., E[a]))⁻¹,  w = τ V Xᵀy
        τ   = (1 + n)/2 / (½ (‖Xw − y‖² + tr(XᵀX V)) + b_a)       noise precision
        b_a = 1 / (τ + b0)
        E[a]= P / (2 d_a + ‖w_{1:}‖² + tr V_{1:,1:}),  d_a = 2 / (E[a] + d0)

    with ‖Xw − y‖² = yᵀy − 2 wᵀXᵀy + wᵀXᵀXw, starting from τ = 1, E[a] = P, b_a = 1,
    and stopping when Σ|w − w_old| ≤ tol (R's 1e-4) or after max_iter rounds (R's
    1000, where R stops with an error; here the last iterate is kept). The constants
    are R's (b0 = d0 = 1, which make the hyperpriors half-Cauchy). A topic seen in
    no document gets Γ = 0.
    """
    XtX = np.asarray(XtX, dtype=np.float64)
    P = XtX.shape[0]
    out = np.zeros((P, XtY.shape[1]), dtype=np.float64)
    pen = np.ones(P, dtype=np.float64)
    pen[0] = 0.0                                   # the intercept is unpenalized
    for k in range(XtY.shape[1]):
        N = float(n[k])
        if N <= 0:
            continue
        xty = XtY[:, k]
        yty = float(YtY[k])
        an = (1.0 + N) / 2.0
        w = np.zeros(P, dtype=np.float64)
        tau, cn, Ea, ba = 1.0, float(P), float(P), 1.0
        for _ in range(int(max_iter)):
            w_old = w
            A = tau * XtX + np.diag(pen * Ea)
            try:
                V = np.linalg.inv(A)
            except np.linalg.LinAlgError:          # only a degenerate X'X (no data)
                V = np.linalg.pinv(A)
            V = 0.5 * (V + V.T)
            w = tau * (V @ xty)
            sse = max(yty - 2.0 * float(w @ xty) + float(w @ XtX @ w), 0.0)
            bn = 0.5 * (sse + float(np.sum(XtX * V))) + ba
            tau = an / bn
            ba = 1.0 / (tau + b0)
            da = 2.0 / (Ea + d0)
            dn = 2.0 * da + float(w[1:] @ w[1:]) + float(np.trace(V)) - float(V[0, 0])
            Ea = cn / dn
            if float(np.sum(np.abs(w - w_old))) <= tol:
                break
        out[:, k] = w
    return out


class OnlineSTM(VIModel):
    """Online STM (prevalence-only) fittable by VIRunner.

    Per-doc inference is two-step Laplace: L-BFGS to find η̂_d,
    analytic Hessian at η̂_d for ν_d. β stays Dirichlet-conjugate; Γ and Σ
    are hyperparameters of the prior on η, learned by closed-form M-step
    ρ-blended in mini-batch (stochastic-EM).

    random_seed controls the λ initialization. Per-doc inference is
    cold-started at η=0 deterministically regardless of seed.

    spectral_scale sets the scale of the spectral initialization: the
    variational topics start at λ_k = η + spectral_scale · β₀_k, i.e.
    spectral_scale pseudo-counts per topic (see initialize_global). None (the
    default) takes it from the corpus when ``data_summary`` carries
    ``"n_tokens"`` (the corpus's total token count: n_tokens / K per topic) and
    falls back to the legacy λ = β₀ · gamma_shape otherwise.

    The Σ model is one of four (update_global; docs/design/stm.md):

    - a free covariance, R's estimator (``estimate_sigma_diagonal=True``; the
      default, which ``None`` resolves to unless one of the next two is asked for);
    - one pooled scale c of Σ = c·R, R a unit-diagonal correlation
      (``estimate_global_scale=True``);
    - Σ = c·R with c given (``sigma_diagonal_pin=c``, c != 1);
    - the unit-diagonal correlation, Σ = R (``estimate_sigma_diagonal=False``), the
      default before 0.2.0.
    """

    def __init__(
        self,
        K: int,
        vocab_size: int,
        P: int,
        eta: float | None = None,
        sigma_init: float | None = None,  # None: 20 under a free covariance (R's start), else 1
        sigma_ridge: float = 1e-6,
        min_pair_support: int = 1,
        lbfgs_max_iter: int = 500,
        lbfgs_tol: float = 1e-4,
        gamma_shape: float = 100.0,
        random_seed: int | None = None,
        topic_blocks=None,
        reference_topic: bool = True,  # default-on (validated); pass False for the legacy full-K path
        estimate_sigma_diagonal: bool | None = None,  # None: a free covariance unless another Σ model is asked for
        estimate_global_scale: bool = False,
        global_scale_step_cap: float = 1.2,
        sigma_diagonal_pin: float = 1.0,  # pin Sigma_ii to this constant scale c (Sigma = c*R); see below
        spectral_scale: float | None = None,  # pseudo-counts per topic of the spectral init; see initialize_global
        gamma_prior: str = "pooled",  # Γ M-step: R's Bayesian regression ("pooled") or "ridge"
        gamma_prior_max_iter: int = 1000,
        reference_index: int | None = None,  # None: the last background topic (R pins topic K)
        # Gated Σ M-step: "factored", the maximum-likelihood covariance of the allowed
        # sets (_factored_gated_sigma; PD on every one), or "pairwise", each entry from
        # the documents sharing its pair (the method before 0.2.0; can be indefinite).
        gated_sigma: str = "factored",
    ) -> None:
        if K < 1:
            raise ValueError(f"K must be >= 1, got {K}")
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        if P < 1:
            raise ValueError(f"P must be >= 1, got {P}")
        if eta is None:
            eta = 1.0 / K
        if eta <= 0:
            raise ValueError(f"eta must be > 0, got {eta}")
        if sigma_init is not None and sigma_init <= 0:
            raise ValueError(f"sigma_init must be > 0, got {sigma_init}")
        if gamma_prior not in ("pooled", "ridge"):
            raise ValueError(f"gamma_prior must be 'pooled' or 'ridge', got {gamma_prior!r}")
        if gated_sigma not in ("factored", "pairwise"):
            raise ValueError(
                f"gated_sigma must be 'factored' or 'pairwise', got {gated_sigma!r}")
        if gamma_prior_max_iter < 1:
            raise ValueError(
                f"gamma_prior_max_iter must be >= 1, got {gamma_prior_max_iter}")
        if sigma_ridge < 0:
            raise ValueError(f"sigma_ridge must be >= 0, got {sigma_ridge}")
        if min_pair_support < 1:
            raise ValueError(f"min_pair_support must be >= 1, got {min_pair_support}")
        if lbfgs_max_iter < 1:
            raise ValueError(f"lbfgs_max_iter must be >= 1, got {lbfgs_max_iter}")
        if lbfgs_tol <= 0:
            raise ValueError(f"lbfgs_tol must be > 0, got {lbfgs_tol}")
        if gamma_shape <= 0:
            raise ValueError(f"gamma_shape must be > 0, got {gamma_shape}")
        if spectral_scale is not None and not spectral_scale > 0:
            raise ValueError(f"spectral_scale must be > 0, got {spectral_scale}")
        if topic_blocks is not None and topic_blocks.K != int(K):
            raise ValueError(
                f"topic_blocks.K ({topic_blocks.K}) != K ({K})")
        if reference_topic and K < 2:
            raise ValueError(
                f"reference_topic requires K >= 2 (need a free topic besides "
                f"the reference), got K={K}")
        self.K = int(K)
        self.V = int(vocab_size)
        self.P = int(P)
        self.eta = float(eta)
        self.sigma_ridge = float(sigma_ridge)
        self.min_pair_support = int(min_pair_support)
        self.lbfgs_max_iter = int(lbfgs_max_iter)
        self.lbfgs_tol = float(lbfgs_tol)
        self.gamma_shape = float(gamma_shape)
        self.spectral_scale = None if spectral_scale is None else float(spectral_scale)
        self.random_seed = None if random_seed is None else int(random_seed)
        self.topic_blocks = topic_blocks
        self.reference_topic = bool(reference_topic)
        self.estimate_global_scale = bool(estimate_global_scale)
        # The Σ model. A free covariance (estimate_sigma_diagonal) is the default, as
        # in R's stm (opt.sigma at its default sigma.prior = 0): None resolves to it
        # unless the caller asked for one of the correlation-based models (a pooled
        # global scale, or a diagonal pinned at c != 1). Gated fits (topic_blocks)
        # included: measured on a gated clinical fit with the prior-floored Hessian
        # repair, the free covariance converges (docs/design/stm.md). False is the
        # unit-diagonal correlation.
        if estimate_sigma_diagonal is None:
            estimate_sigma_diagonal = not (
                self.estimate_global_scale or float(sigma_diagonal_pin) != 1.0)
        self.estimate_sigma_diagonal = bool(estimate_sigma_diagonal)
        # Σ's start. R's stm starts Σ at 20·I (STMinit.R, every init type but LDA's)
        # and estimates it freely; under the free covariance the default is R's.
        # Under the correlation-based models Σ's diagonal is 1 (or c) after the
        # first M-step, and a first E-step under 20·I there sends some fits to an
        # optimum with near-uniform θ (benchmarks/stm_r_comparison/results.md), so
        # their default start stays I. A gated fit also starts at I: that is the start
        # its free covariance was measured from (docs/design/stm.md); 20·I under gating,
        # where each foreground topic is estimated from its group's documents only, has
        # not been measured.
        if sigma_init is None:
            sigma_init = (20.0 if self.estimate_sigma_diagonal and topic_blocks is None
                          else 1.0)
        self.sigma_init = float(sigma_init)
        self.gamma_prior = str(gamma_prior)
        self.gated_sigma = str(gated_sigma)
        self.gamma_prior_max_iter = int(gamma_prior_max_iter)
        # The reference topic (η pinned at 0). R's stm pins topic K, the last
        # anchor of its spectral init; here the last background topic, which is
        # topic K-1 without gating (the spectral init lays its rows out in anchor
        # order, so it is the last anchor, as in R) and is allowed in every document
        # with gating. An explicit index must be a background topic.
        self._reference = None
        if self.reference_topic:
            bg = self._effective_partition().background_indices()
            ref = int(bg[-1]) if reference_index is None else int(reference_index)
            if ref not in set(int(i) for i in bg):
                raise ValueError(
                    f"reference_index={reference_index} must be a background topic "
                    f"(one of {[int(i) for i in bg]}): the reference must be allowed "
                    "in every document")
            self._reference = ref
        elif reference_index is not None:
            raise ValueError("reference_index needs reference_topic=True")
        self.global_scale_step_cap = float(global_scale_step_cap)
        # Pin Sigma_ii to this constant generative scale c (Sigma = c*R, R the
        # block-wise correlation, docs/design/stm.md); default 1.0 = the standard
        # unit-diagonal pin (byte-identical behavior). Set to a calibrated c* to
        # refit at that scale (the generative variance the unit pin discards;
        # docs/design/stm.md). Off-diagonal standardization and clipping are unchanged --
        # only the diagonal target changes.
        self.sigma_diagonal_pin = float(sigma_diagonal_pin)
        if self.sigma_diagonal_pin <= 0:
            raise ValueError(
                f"sigma_diagonal_pin must be > 0, got {self.sigma_diagonal_pin}")
        if self.estimate_sigma_diagonal and self.estimate_global_scale:
            raise ValueError(
                "estimate_sigma_diagonal and estimate_global_scale are mutually "
                "exclusive Σ parameterizations; set at most one."
            )
        if self.sigma_diagonal_pin != 1.0 and \
                (self.estimate_sigma_diagonal or self.estimate_global_scale):
            raise ValueError(
                "sigma_diagonal_pin != 1.0 is mutually exclusive with "
                "estimate_sigma_diagonal and estimate_global_scale; you cannot "
                "both estimate and pin the Σ scale. (sigma_diagonal_pin == 1.0 "
                "is the default and composes with everything.)"
            )

    def _effective_partition(self):
        """The real partition, or an implicit all-background one when None."""
        if self.topic_blocks is not None:
            return self.topic_blocks
        from spark_vi.models.topic.partition import TopicBlockPartition
        return TopicBlockPartition(group_var="", background_k=self.K, foreground=())

    def _reference_index(self) -> int | None:
        """Global topic id held at eta=0 when reference_topic is on, else None.

        The reference must be a background topic (TopicBlockPartition lays
        background out first and enforces background_k >= 1), so it is in EVERY
        document's allowed set — the only place a single global reference can
        live when Gamma/Sigma are shared across docs. By default it is the LAST
        background topic: topic K-1 without gating, the last anchor of the
        spectral init, as R's stm pins topic K (``reference_index`` picks
        another; before 0.2.0 it was topic 0). softmax(eta) is invariant
        to adding a constant to all coordinates; pinning one to 0 removes that
        translation degeneracy, which otherwise lets eta drift to the
        softmax-saturation boundary and Sigma blow up.
        """
        return self._reference

    def _free_background(self) -> np.ndarray:
        """Background topic ids other than the reference, ascending."""
        bg = np.asarray(self._effective_partition().background_indices(), dtype=np.int64)
        ref = self._reference_index()
        return bg if ref is None else bg[bg != ref]

    def initialize_global(self, data_summary: Any | None) -> dict[str, np.ndarray]:
        """Init λ; Γ = 0; Σ = sigma_init.

        Default (data_summary is None): random-gamma λ exactly as LDA.

        Spectral init: when data_summary carries a "spectral_beta" K×V topic-word
        matrix (spark_vi.models.topic.spectral_init), λ starts from it instead of
        random gamma, which cures the sigma_init-dependent collapse/blow-up of the
        random start. Γ and Σ are untouched (Γ = 0, Σ = sigma_init).

        The scale of that start matters, because the first E-step reads the topics
        through E[log β_kw] = ψ(λ_kw) − ψ(Σ_w λ_kw), and ψ(x) ≈ −1/x for x ≪ 1: an
        entry carrying well under one pseudo-count is read as all but impossible,
        however much of the topic's mass such entries hold together. At the legacy
        λ = β₀ · gamma_shape (100 pseudo-counts per topic) most of a realistic
        topic's vocabulary sits there, so the first E-step sees a much sparser set
        of topics than β₀, and the fit settles in a different optimum (on
        poliblog5k: sharper topics, flatter documents, a third of the reference
        implementation's covariate effects; spark-vi/benchmarks/stm_r_comparison).
        The fix is the scale an E-step itself produces: after one full pass λ_k =
        η + (expected token counts of topic k), so the start is λ_k = η + s · β₀_k
        with s = n_tokens / K, a topic's share of the corpus. The first E-step then
        reads β₀ nearly as it is (R's stm, which keeps β as a point estimate, reads
        it exactly), and under minibatch SVI the start weighs like one corpus pass,
        not like a negligible prior. Adding η keeps λ > 0 where β₀ is exactly 0
        (the anchor recovery's NNLS zeros), as every later λ = η + counts is.

        s comes from, in order: ``spectral_scale``; ``data_summary["n_tokens"] / K``;
        else the legacy λ = β₀ · gamma_shape (no η added), kept for callers that
        pass no corpus size.
        """
        if data_summary is not None and "spectral_beta" in data_summary:
            beta0 = np.asarray(data_summary["spectral_beta"], dtype=np.float64)
            scale = self.spectral_scale
            if scale is None and data_summary.get("n_tokens") is not None:
                n_tokens = float(data_summary["n_tokens"])
                if not n_tokens > 0:
                    raise ValueError(f"n_tokens must be > 0, got {n_tokens}")
                scale = n_tokens / self.K
            lam = (beta0 * self.gamma_shape if scale is None
                   else self.eta + beta0 * scale)
            return {
                "lambda": lam,
                "eta": np.array(self.eta),
                "Gamma": np.zeros((self.P, self.K), dtype=np.float64),
                "Sigma": np.eye(self.K, dtype=np.float64) * self.sigma_init,
                "n_pairs": np.zeros((self.K, self.K), dtype=np.float64),
            }
        if self.random_seed is None:
            lam = np.random.gamma(
                shape=self.gamma_shape, scale=1.0 / self.gamma_shape,
                size=(self.K, self.V),
            )
        else:
            rng = np.random.default_rng(self.random_seed)
            lam = rng.gamma(
                shape=self.gamma_shape, scale=1.0 / self.gamma_shape,
                size=(self.K, self.V),
            )
        return {
            "lambda": lam,
            "eta": np.array(self.eta),
            "Gamma": np.zeros((self.P, self.K), dtype=np.float64),
            "Sigma": np.eye(self.K, dtype=np.float64) * self.sigma_init,
            "n_pairs": np.zeros((self.K, self.K), dtype=np.float64),
        }

    def get_metadata(self) -> dict[str, Any]:
        return {"K": self.K, "V": self.V, "P": self.P,
                "min_pair_support": self.min_pair_support,
                "reference_index": self._reference}

    def local_update(
        self,
        rows: Iterable[STMDocument],
        global_params: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """E-step on one Spark partition.

        For each doc: run _stm_doc_inference to get (η̂_d, ν_d). Accumulate:
        - lambda_stats: K×V suff-stats for β SVI step (same shape as LDA)
        - XtX, XtMu: P×P and P×K cross-products for Γ ridge regression
        - residual_outer_stat: (K,K) outer-product scatter for full Σ sample cov
        - n_pairs_stat: (K,K) per-pair support count (docs where both topics free)
        - bg_scatter_groups_stat: (G, nb, nb) the background block of the residual
          scatter, summed over each group's documents (nb = free background topics);
          the factored gated Σ M-step's per-group regression needs it
        - n_docs_per_topic: K-vector per-topic doc count (drives the Γ lazy rule)
        - doc_loglik_sum: data log-lik term at MAP (for ELBO)
        - doc_eta_kl_sum: KL(N(η̂, ν_d) || N(Γx, Σ)) (for ELBO)
        - n_docs scalar
        """
        lam = global_params["lambda"]
        Gamma = global_params["Gamma"]
        Sigma = global_params["Sigma"]

        # Per-allowed-set marginal precision cache.
        # For a gated doc with allowed set A, the correct prior precision is
        # inv(Sigma_{A,A}) — the inverse of the sub-block (MARGINAL form). This
        # differs from slicing the full inverse Sigma^{-1} to rows/cols A
        # (CONDITIONAL form) whenever Sigma has off-diagonal structure. Distinct
        # allowed sets are cached by tuple key so each unique combination of
        # active topics is inverted only once per minibatch.
        _subprec_cache: dict[tuple, np.ndarray] = {}
        def _marginal_precision(idx: np.ndarray) -> np.ndarray:
            key = tuple(idx.tolist())
            P = _subprec_cache.get(key)
            if P is None:
                P = safe_inverse(Sigma[np.ix_(idx, idx)])
                _subprec_cache[key] = P
            return P

        expElogbeta = np.exp(digamma(lam) - digamma(lam.sum(axis=1, keepdims=True)))

        K, V = self.K, self.V
        P = self.P

        part = self._effective_partition()
        G = len(part.foreground)
        group_order = part.groups  # tuple of labels in block order

        lambda_stats = np.zeros((K, V), dtype=np.float64)
        XtX = np.zeros((P, P), dtype=np.float64)            # all-doc cross-product
        XtX_groups = np.zeros((G, P, P), dtype=np.float64)  # per-group cross-product
        XtMu = np.zeros((P, K), dtype=np.float64)
        MuSq = np.zeros(K, dtype=np.float64)                # Σ_d η̂_dk², for the Γ prior
        residual_outer = np.zeros((K, K), dtype=np.float64)
        n_pairs = np.zeros((K, K), dtype=np.float64)
        n_docs_per_topic = np.zeros(K, dtype=np.float64)
        doc_loglik = 0.0
        doc_eta_kl = 0.0
        n_docs = 0

        ref = self._reference_index()
        # Free background topics (the reference excluded), in index order, and each
        # group's background scatter over them (the factored Σ M-step, update_global).
        bfree = self._free_background()
        nb = len(bfree)
        bg_scatter_groups = np.zeros((G, nb, nb), dtype=np.float64)
        group_pos = {g: gi for gi, g in enumerate(group_order)}

        for doc in rows:
            allowed = part.allowed_indices(doc.groups)
            Sigma_inv_allowed = _marginal_precision(allowed)
            eta_hat, nu_d, _ = _stm_doc_inference(
                indices=doc.indices, counts=doc.counts,
                expElogbeta=expElogbeta,
                Gamma=Gamma, Sigma_inv_allowed=Sigma_inv_allowed, x=doc.x,
                max_iter=self.lbfgs_max_iter, tol=self.lbfgs_tol,
                allowed=allowed, reference=ref,
            )
            p = _softmax(eta_hat)  # 0 on disallowed
            eb_d = expElogbeta[:, doc.indices]
            q_w = eb_d.T @ p + 1e-100
            phi = (eb_d * p[:, None]) / q_w[None, :]   # (K, n_unique); 0 on disallowed rows
            sstats_row = phi * doc.counts[None, :]
            lambda_stats[:, doc.indices] += sstats_row

            xxT = np.outer(doc.x, doc.x)
            XtX += xxT
            for gi, g in enumerate(group_order):
                if g in doc.groups:
                    XtX_groups[gi] += xxT

            # Prior-side topics for this doc. With a reference topic, exclude it:
            # it is pinned at eta=0, carries no free Gamma column or Sigma entry,
            # and must stay out of the Gamma-regression targets, the Sigma
            # residual, the per-topic doc counts, and the eta KL. Dropping it
            # from XtMu makes its Gamma solve resolve to 0; dropping it from
            # n_docs_per_topic makes update_global's lazy rule leave Sigma[ref]
            # at sigma_init. When ref is None this is exactly `allowed`, so the
            # canonical path is byte-identical.
            if ref is None:
                allowed_free = allowed
            else:
                allowed_free = allowed[allowed != ref]

            # XtMu / residual scatter / counts only over the free prior topics.
            af = allowed_free
            eta_allowed = eta_hat[af]
            XtMu[:, af] += np.outer(doc.x, eta_allowed)
            MuSq[af] += eta_allowed * eta_allowed
            # resid is the dense over-`af` residual vector (length len(af)).
            resid = eta_allowed - (Gamma.T @ doc.x)[af]
            # Full residual outer-product scatter + the Laplace covariance ν_d
            # sub-block, accumulated into the K×K stat over the free pairs.
            contrib = np.outer(resid, resid) + nu_d[np.ix_(af, af)]
            residual_outer[np.ix_(af, af)] += contrib
            n_pairs[np.ix_(af, af)] += 1.0
            if G and nb and doc.groups:
                # allowed is background-first and sorted, so the free background
                # topics are the first nb entries of af.
                bb = contrib[:nb, :nb]
                for g in doc.groups:
                    gi = group_pos.get(g)      # a label with no foreground block: none
                    if gi is not None:
                        bg_scatter_groups[gi] += bb
            n_docs_per_topic[af] += 1.0

            doc_loglik += float(np.sum(doc.counts * np.log(q_w)))
            # KL(N(η̂, ν_d) || N(Γx, Σ)) over the free prior sub-space only, using
            # the marginal sub-block of Σ over `af` (full-matrix form). Reuse the
            # _marginal_precision cache — af may differ from allowed when a
            # reference topic is present, but the cache covers all idx arrays.
            sub_Sigma = Sigma[np.ix_(af, af)]
            sub_Sigma_inv = _marginal_precision(af)
            sub_nu = nu_d[np.ix_(af, af)]
            tr_term = float(np.trace(sub_Sigma_inv @ sub_nu))
            quad_term = float(resid @ sub_Sigma_inv @ resid)
            # sub_nu is SPD by construction (_spd_inverse), so slogdet sign is +1.
            _s, logdet_nu = np.linalg.slogdet(sub_nu)
            _s2, logdet_Sigma = np.linalg.slogdet(sub_Sigma)
            doc_eta_kl += 0.5 * (tr_term + quad_term - len(af) + logdet_Sigma - logdet_nu)
            n_docs += 1

        return {
            "lambda_stats": lambda_stats,
            "XtX": XtX,
            "XtX_groups": XtX_groups,
            "XtMu": XtMu,
            "MuSq": MuSq,
            "residual_outer_stat": residual_outer,
            "n_pairs_stat": n_pairs,
            "bg_scatter_groups_stat": bg_scatter_groups,
            "n_docs_per_topic": n_docs_per_topic,
            "doc_loglik_sum": np.array(doc_loglik),
            "doc_eta_kl_sum": np.array(doc_eta_kl),
            "n_docs": np.array(float(n_docs)),
        }

    def update_global(
        self,
        global_params: dict[str, np.ndarray],
        target_stats: dict[str, np.ndarray],
        learning_rate: float,
    ) -> dict[str, np.ndarray]:
        """SVI on λ; ρ-blended closed-form M-step on Γ, Σ (docs/design/stm.md).

        λ:  λ_new = (1-ρ)·λ + ρ·(η + lambda_stats)        # natural-gradient SVI
        Γ:  Γ̂_k = R's Bayesian regression of η̂_·k on X    # gamma_prior="pooled" (_pooled_gamma)
               or (XᵀX + ridge·I)⁻¹ XᵀMu                  # gamma_prior="ridge"
            Γ_new = (1-ρ)·Γ + ρ·Γ̂                         # stochastic-EM ρ-blend
        Σ:  supported[i,j] = N_ij >= min_pair_support      # observed vs lazy-kept
            mle_ij          = S_ij / N_ij  on supported     # per-pair sample covariance
                              (gated, gated_sigma="factored": the factored MLE,
                               _factored_gated_sigma, in place of S_ij / N_ij)
            R_ij            = clip(mle_ij / sqrt(mle_ii·mle_jj), -1, 1)  # -> correlation
            R_target[i,j]   = R_ij on supported, else Σ_ij  # unsupported: lazy-keep
            Σ_new           = (1-ρ)·Σ + ρ·R_target, diag pinned to 1 (unconditionally)

        That is the unit-diagonal model; the free covariance (the default) keeps
        mle_ii on the diagonal and mle_ij off it. With topic_blocks, the default
        gated_sigma="factored" takes mle from _factored_gated_sigma, the maximum-
        likelihood covariance of the allowed sets (positive definite on every one;
        issue #19); the rest of this note is the per-pair path (gated_sigma=
        "pairwise").

        The gated per-pair M-step stitches Σ from inconsistent document subsets, so
        cross-group pairs with fewer than min_pair_support co-activating documents
        are unsupported. Rather than completing those entries, the block-wise
        estimator standardizes each supported pair's sample covariance to a
        correlation and pins Σ_ii = 1 exactly every M-step: this removes the
        per-topic variance degree of freedom that previously drove a softmax-
        saturation runaway, and retires the maximum-determinant PD
        completion (Dempster 1972 covariance selection) from the fit path — under
        single-label gating the E-step only ever inverts a fully-observed marginal
        Σ[bg ∪ one-group] (safe_inverse), so the cross-group block is never
        inverted whole and does not need completing.

        Unsupported pairs (including a never-observed cross-group pair, N=0) are
        lazy-kept at their current Σ value rather than decayed toward a floor
        (ADR-0027). The fully-observed special case (no gating: every pair
        supported) reduces to the ρ-blended standardized sample correlation with
        no lazy-kept entries.

        Design: docs/design/stm.md

        Lazy block updates: any block (background or a group's
        foreground) with zero documents in this minibatch is left unchanged —
        its Γ columns and Σ entries skip the ρ-blend. This keeps a rare group's
        parameters from decaying toward (Γ=0, Σ=floor) in minibatches that miss
        the group. Present blocks and the no-gating path are unaffected.
        """
        lam = global_params["lambda"]
        eta = float(global_params["eta"])
        Gamma = global_params["Gamma"]
        Sigma = global_params["Sigma"]

        # β: SVI natural-gradient step. Note: STM's lambda_stats already
        # incorporates expElogbeta (via phi in local_update), so no extra
        # expElogbeta multiplication here — differs from LDA.
        target_lam = eta + target_stats["lambda_stats"]
        new_lam = (1.0 - learning_rate) * lam + learning_rate * target_lam

        # Γ: block-aware ridge regression on aggregated cross-products.
        part = self._effective_partition()
        XtX = target_stats["XtX"]
        XtX_groups = target_stats["XtX_groups"]
        XtMu = target_stats["XtMu"]
        n_docs_per_topic = target_stats["n_docs_per_topic"]
        ridge_eye = self.sigma_ridge * np.eye(self.P)

        # Lazy block updates: a block whose group has NO documents in
        # this minibatch carries zero information about its Γ/Σ, so it is left
        # untouched. Defaulting each block's target to the *current* value makes
        # the ρ-blend a no-op for absent blocks (and skips a would-be-singular
        # solve over a zero XtX_groups). Present-block targets are
        # self-normalizing ratios, so they are unaffected; the canonical
        # no-gating and all-groups-present paths are numerically identical to
        # before. This removes the rare-group decay-toward-(Γ=0, Σ=floor) bias
        # that minibatches missing the group would otherwise inflict.
        MuSq = target_stats.get("MuSq")
        if self.gamma_prior == "pooled" and MuSq is None:
            raise ValueError("gamma_prior='pooled' needs the MuSq statistic "
                             "(local_update provides it)")

        def _solve(XtX_b, cols):
            if self.gamma_prior == "ridge":
                return np.linalg.solve(XtX_b + ridge_eye, XtMu[:, cols])
            return _pooled_gamma(XtX_b, XtMu[:, cols], MuSq[cols],
                                 n_docs_per_topic[cols],
                                 max_iter=self.gamma_prior_max_iter)

        Gamma_target = Gamma.copy()
        bg = part.background_indices()
        if n_docs_per_topic[bg].any():                # background present this batch
            Gamma_target[:, bg] = _solve(XtX, bg)
        for gi, g in enumerate(part.groups):
            cols = part.block_indices(g)
            if n_docs_per_topic[cols].any():          # this group present this batch
                Gamma_target[:, cols] = _solve(XtX_groups[gi], cols)
        new_Gamma = (1.0 - learning_rate) * Gamma + learning_rate * Gamma_target

        # Σ: block-wise unit-diagonal correlation M-step (no completion).
        #
        # Standardize the observed per-pair scatter to correlations and pin the
        # diagonal to 1. Under single-label gating every E-step inverts only a
        # fully-observed marginal Σ[bg ∪ one-group] (safe_inverse), so nothing needs
        # the cross-group block completed; it stays at its 0 init and is never
        # inverted whole. Pinning Σ_ii = 1 removes the variance degree of freedom that
        # drives the softmax-saturation runaway. min_pair_support is the
        # observed/lazy threshold; unsupported pairs (incl. cross-group, N=0) are
        # lazy-kept, so an absent group's entries do not decay.
        S = target_stats["residual_outer_stat"]
        N = target_stats["n_pairs_stat"]
        if self.topic_blocks is not None and self.topic_blocks.foreground \
                and self.gated_sigma == "factored":
            # Gated: the factored-likelihood MLE (_factored_gated_sigma), PD on every
            # allowed set. The models below then read it as they read the per-pair
            # estimate; their clip is a no-op on it.
            bgs = target_stats.get("bg_scatter_groups_stat")
            if bgs is None:
                raise ValueError("gated_sigma='factored' needs the bg_scatter_groups_stat "
                                 "statistic (local_update provides it), or use "
                                 "gated_sigma='pairwise'")
            mle, supported = _factored_gated_sigma(
                S, N, bgs, Sigma, part, self._free_background(), self.min_pair_support)
        else:
            supported = N >= self.min_pair_support
            with np.errstate(invalid="ignore", divide="ignore"):
                mle = np.where(supported, S / np.where(N > 0, N, 1.0), 0.0)
        # empirical std used ONLY to standardize (never stored as the prior variance)
        diag_var = np.diag(mle).copy()
        std = np.sqrt(np.where(diag_var > 0.0, diag_var, 1.0))
        R = mle / np.outer(std, std)
        # Clamp supported off-diagonals to the valid correlation range. The per-cell
        # standardization divides mle_ij (averaged over the N_ij co-active docs) by
        # sqrt(mle_ii·mle_jj) (each averaged over its OWN, generally larger, active-doc
        # set), so the support counts in numerator and denominator need not match and
        # Cauchy-Schwarz does not bound the ratio to [-1,1] across mismatched-support
        # pairs (e.g. a background↔foreground pair: N_ii spans all docs, N_ij only the
        # one group's). Clamping to [-1,1] is the minimal projection onto the correlation
        # range (cf. Higham 2002 nearest-correlation), keeping Σ a valid correlation
        # matrix by construction rather than only empirically.
        R = np.clip(R, -1.0, 1.0)
        if self.estimate_sigma_diagonal:
            # Block-wise COVARIANCE: keep the estimated per-topic variance on the
            # diagonal instead of pinning Σ_ii = 1. Off-diagonals reuse the same
            # clipped correlation, rescaled by the per-topic std, so the estimator
            # is a valid covariance by construction (|Σ_ij| = |R_ij|·std_i·std_j ≤
            # std_i·std_j). Recovers the natural η-scale that the
            # unit-diagonal pin discards — needed for faithful generation.
            # Reference topic (η≡0) has zero residual → diag_var≈0 → std=1 (guarded),
            # so its diagonal blends toward 1, harmless (it is excluded from the
            # correlation export and its η is pinned).
            cov_target = R * np.outer(std, std)               # diag = diag_var on supported
            # A topic whose supported scatter carries no variance (only possible with
            # an empty or artificial scatter: every document adds its SPD ν_d) gives
            # no information on its row; lazy-keep it, as an unsupported pair, so
            # Σ cannot be driven singular.
            has_var = diag_var > 0.0
            supported_cov = supported & has_var[:, None] & has_var[None, :]
            Sigma_target = np.where(supported_cov, cov_target, Sigma)   # lazy-keep unsupported
            new_Sigma = (1.0 - learning_rate) * Sigma + learning_rate * Sigma_target
        elif self.estimate_global_scale:
            # A1 — single POOLED global softmax-temperature. Σ = τ²·R_unitcorr, one
            # scalar τ² = mean per-topic residual variance over FREE OBSERVED topics
            # (self-supported AND non-degenerate variance, which excludes the reference
            # topic whose η≡0 gives diag_var≈0). Pooling is runaway-safe: one
            # document-scarce topic's inflated variance is averaged against every other
            # topic's and cannot drag τ² — contrast estimate_sigma_diagonal, which gives
            # each topic its own free dial and blew up on an ess≈15 topic. A damped (trust-region) update additionally caps the global
            # τ-β sharpening ratchet (τ↑ → docs inferred peakier → β sharper → η̂ modes
            # spread → τ↑); pooling alone does not break this loop because it is driven by
            # the whole corpus, not one topic. The cap is a heuristic stability guard
            # (multiplicative trust region on the pooled scale), tunable, not a fitted
            # constant.
            self_supported = np.diag(supported)
            free = self_supported & (diag_var > 0.0)
            tau2_prev = float(np.mean(np.diag(Sigma)))   # Σ≈τ²·R_unit ⇒ diag≈τ²
            if tau2_prev <= 0.0:
                tau2_prev = 1.0
            tau2_raw = float(np.mean(diag_var[free])) if bool(np.any(free)) else tau2_prev
            cap = self.global_scale_step_cap
            tau2_target = float(np.clip(tau2_raw, tau2_prev / cap, tau2_prev * cap))
            # Correlation part: fresh clipped R where supported, keep the prior correlation
            # (Σ/τ²_prev) where not; force an exact unit diagonal.
            R_unit = np.where(supported, R, Sigma / tau2_prev)
            np.fill_diagonal(R_unit, 1.0)
            Sigma_target = tau2_target * R_unit
            new_Sigma = (1.0 - learning_rate) * Sigma + learning_rate * Sigma_target
        elif self.sigma_diagonal_pin != 1.0:
            # Constant generative-scale pin: Σ = c·R, c = self.sigma_diagonal_pin.
            # Same block-wise clipped correlation R as the unit pin, but
            # the diagonal target is the calibrated scale c instead of 1 --
            # so β re-sharpens under a prior at the faithful concentration. Mirrors the
            # estimate_global_scale (A1) branch, but c is GIVEN (no estimation, no
            # damping), so there is no feedback loop and nothing to run away: the scale
            # is a fixed constant this fit was told to hold. The prior Σ is c·R, so
            # Sigma / c recovers its correlation for the lazy-kept (unsupported) cells.
            # Reference topic (η≡0) is inert: its diagonal becomes c, harmless (excluded
            # from the correlation export, η pinned) -- same as the unit-pin path.
            c = self.sigma_diagonal_pin
            R_unit = np.where(supported, R, Sigma / c)
            np.fill_diagonal(R_unit, 1.0)
            Sigma_target = c * R_unit
            new_Sigma = (1.0 - learning_rate) * Sigma + learning_rate * Sigma_target
            np.fill_diagonal(new_Sigma, c)          # exact c diagonal
        else:
            R_target = np.where(supported, R, Sigma)          # lazy-keep unsupported
            new_Sigma = (1.0 - learning_rate) * Sigma + learning_rate * R_target
            np.fill_diagonal(new_Sigma, 1.0)                  # exact unit diagonal

        return {
            "lambda": new_lam,
            "eta": global_params["eta"],
            "Gamma": new_Gamma,
            "Sigma": new_Sigma,
            "n_pairs": np.asarray(target_stats["n_pairs_stat"], dtype=np.float64),
        }

    def compute_elbo(
        self,
        global_params: dict[str, np.ndarray],
        aggregated_stats: dict[str, np.ndarray],
    ) -> float:
        """ELBO = doc_loglik_sum - doc_eta_kl_sum - global β KL.

        doc_loglik_sum and doc_eta_kl_sum are aggregated in local_update;
        the global β KL is computed here on the driver from λ, η alone
        (same pattern as OnlineLDA).
        """
        lam = global_params["lambda"]
        eta = float(global_params["eta"])
        K, V = lam.shape
        eta_vec = np.full(V, eta, dtype=np.float64)
        global_kl = 0.0
        for k in range(K):
            global_kl += _dirichlet_kl(lam[k], eta_vec)
        return float(
            float(aggregated_stats["doc_loglik_sum"])
            - float(aggregated_stats["doc_eta_kl_sum"])
            - global_kl
        )


    def infer_local(self, row: STMDocument, global_params: dict[str, np.ndarray]):
        """Single-document MAP inference under fixed global params.

        Pure function of (row, global_params). Uses the same cold-start
        L-BFGS as local_update; returns eta (the MAP point) and theta
        (softmax of eta) for downstream consumers.
        """
        lam = global_params["lambda"]
        Gamma = global_params["Gamma"]
        Sigma = global_params["Sigma"]
        expElogbeta = np.exp(digamma(lam) - digamma(lam.sum(axis=1, keepdims=True)))

        part = self._effective_partition()
        allowed = part.allowed_indices(row.groups)
        # Marginal precision over the doc's allowed set: inv(Sigma_{A,A}).
        Sigma_inv_allowed = safe_inverse(Sigma[np.ix_(allowed, allowed)])
        eta_hat, _, _ = _stm_doc_inference(
            indices=row.indices, counts=row.counts,
            expElogbeta=expElogbeta,
            Gamma=Gamma, Sigma_inv_allowed=Sigma_inv_allowed, x=row.x,
            max_iter=self.lbfgs_max_iter, tol=self.lbfgs_tol,
            allowed=allowed, reference=self._reference_index(),
        )
        return {"eta": eta_hat, "theta": _softmax(eta_hat)}

    def topic_correlation_matrix(self, global_params: dict[str, np.ndarray]) -> np.ndarray:
        """Topic correlation R_ij = Sigma_ij / sqrt(Sigma_ii Sigma_jj); unit diagonal.

        Returns the (K, K) correlation matrix derived from the current covariance
        Σ in global_params. This is the Blei & Lafferty 2007 logistic-normal
        correlation (see eq. 4 of that paper). Delegates to _linalg.topic_correlation.

        Σ is stored as a K×K matrix; the reference topic's row and column are
        INERT — its diagonal is pinned to 1 every M-step (like every topic's, via
        the block-wise unit-diagonal M-step, independent of sigma_init), and its
        off-diagonal entries remain zero because the M-step never scatters into
        the reference row/col (its η is pinned at 0). As a result, the reference
        row in R is the unit-self / zero-cross identity row. The reference is NOT
        excluded from the matrix; it is present but inert. Callers inspecting
        cross-topic correlations should treat the reference row/col separately.
        """
        from spark_vi.models.topic._linalg import topic_correlation
        return topic_correlation(global_params["Sigma"])

    def iteration_summary(self, global_params: dict[str, np.ndarray]) -> str:
        """Compact per-iter view of Γ scale, Σ scale, and λ row-mass spread.

        When topic_blocks is set, appends per-block Σλ mass so operators can
        watch foreground vs background vocabulary absorption separately.
        """
        Gamma = global_params["Gamma"]
        Sigma = global_params["Sigma"]
        sigma_var = np.diag(Sigma)  # per-topic variances (Σ is now (K,K))
        eigs = np.linalg.eigvalsh(Sigma)
        eig_min, eig_max = float(eigs.min()), float(eigs.max())
        lam = global_params["lambda"]
        lam_row_sums = lam.sum(axis=1)
        base = (
            f"|Γ|[max={np.abs(Gamma).max():.3g} mean={np.abs(Gamma).mean():.3g}], "
            f"Σ_var[min={sigma_var.min():.3g} max={sigma_var.max():.3g}] "
            f"Σ_eig[min={eig_min:.3g} max={eig_max:.3g}], "
            f"Σλ_k[min={lam_row_sums.min():.3g} max={lam_row_sums.max():.3g}]"
        )
        # Runaway attribution: name the highest-variance topic and its β coherence.
        # A variance blowup is a specific topic's; a LOW peak / HIGH
        # effective support (β near the corpus marginal) marks it diffuse/unidentified
        # — the init/identifiability signature — vs a coherent topic running away.
        kmax = int(np.argmax(sigma_var))
        brow = lam[kmax] / max(float(lam_row_sums[kmax]), 1e-300)
        peak = float(brow.max())
        ess = float(np.exp(-(brow * np.log(brow + 1e-300)).sum()))  # effective # terms
        klabel = ("" if self.topic_blocks is None
                  else " " + str(self.topic_blocks.topic_labels()[kmax]))
        maxvar = f", maxvar[topic={kmax}{klabel} peak={peak:.4f} ess={ess:.0f}]"
        if self.topic_blocks is None:
            return base + maxvar
        part = self.topic_blocks
        bg_mass = float(lam_row_sums[part.background_indices()].sum())
        fg_bits = []
        for g in part.groups:
            fg_bits.append(f"{g}={float(lam_row_sums[part.block_indices(g)].sum()):.3g}")
        return base + maxvar + f", blocks[bg={bg_mass:.3g} " + " ".join(fg_bits) + "]"

    def iteration_diagnostics(
        self, global_params: dict[str, np.ndarray],
    ) -> dict[str, float | np.ndarray]:
        """Per-iter trajectories of Γ and Σ (small; safe to persist every iter).

        Includes the genuine within-fit Σ health signal: eigenvalue range
        (sigma_eig_min / sigma_eig_max).

        When topic_blocks is set, also includes topic_block_labels: a length-K
        object array with one string label per topic ("background" or the group
        name), in topic-index order.
        """
        Sigma = np.asarray(global_params["Sigma"])
        eigs = np.linalg.eigvalsh(Sigma)
        eig_min, eig_max = float(eigs.min()), float(eigs.max())
        diag = {
            "Gamma": np.asarray(global_params["Gamma"]),
            "Sigma": Sigma,
            "sigma_eig_min": eig_min,
            "sigma_eig_max": eig_max,
        }
        if self.topic_blocks is not None:
            diag["topic_block_labels"] = np.asarray(
                self.topic_blocks.topic_labels(), dtype=object)
        return diag


def _dirichlet_kl(q_alpha: np.ndarray, p_alpha: np.ndarray) -> float:
    """KL(Dirichlet(q_alpha) || Dirichlet(p_alpha)). Same as in LDA's stm.py uses."""
    qsum = q_alpha.sum()
    psum = p_alpha.sum()
    return float(
        gammaln(qsum) - gammaln(psum)
        - (gammaln(q_alpha) - gammaln(p_alpha)).sum()
        + ((q_alpha - p_alpha) * (digamma(q_alpha) - digamma(qsum))).sum()
    )
