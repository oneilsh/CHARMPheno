"""Online HDP topic model — Wang/Paisley/Blei 2011, AISTATS.

Implements the algorithm via the spark_vi `VIModel` contract: per-doc CAVI
on workers (`local_update`), natural-gradient SVI step on the driver
(`update_global`).

Notation. We follow Wang's reference-code convention (also used by intel-spark):
  T = corpus-level truncation (paper's K)
  K = doc-level truncation    (paper's T)
The AISTATS paper inverts these letters; see docs/design/hdp.md for the
rationale.

References:
  - Wang, Paisley, Blei (2011). "Online Variational Inference for the
    Hierarchical Dirichlet Process." AISTATS. Eqs 15-18 give doc-CAVI;
    Eqs 22-27 give the natural-gradient SVI step.
  - Wang's reference Python implementation:
    https://github.com/blei-lab/online-hdp (onlinehdp.py).
  - intel-spark TopicModeling Scala port (cited for confirmation only;
    we explicitly diverge from its driver-side `chunk.collect()` E-step).
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from scipy.special import digamma, gammaln

from spark_vi.core.model import VIModel
from spark_vi.inference.concentration_optimization import (
    beta_concentration_closed_form,
    eta_newton_step,
)


# ---------------------------------------------------------------------------
# Module-private math helpers (pure functions, easy to unit-test in isolation).
# ---------------------------------------------------------------------------


def expected_corpus_betas(
    u: np.ndarray, v: np.ndarray, T: int,
) -> np.ndarray:
    """E[β_t] (length T) under the mean-field variational posterior.

    Stick-breaking mean: β_t = W_t · ∏_{l<t}(1 − W_l). With independent
    Beta factors q(W_l) = Beta(u_l, v_l) under the mean-field
    factorization, expectation distributes through the product:
    E_q[β_t] = E[W_t] · ∏_{l<t} E[1 − W_l]. So the formula below is
    *exact* for the variational posterior mean — no Jensen bias at the
    mean (higher moments would require the joint).

    Public because it's consumed across package boundaries: the MLlib
    shim's `corpusStickWeights()`, this module's own `iteration_summary`,
    and any downstream driver that wants HDP-native topic-prevalence
    diagnostics. Single source of truth lives here, with the model.
    """
    E_W = u / (u + v)                                          # (T-1,)
    E_1mW = v / (u + v)                                        # (T-1,)
    E_beta = np.zeros(T, dtype=np.float64)
    E_beta[: T - 1] = E_W * np.concatenate([[1.0], np.cumprod(E_1mW)[:-1]])
    E_beta[T - 1] = 1.0 - E_beta[: T - 1].sum()
    return E_beta


def topic_count_at_mass(
    topic_weights: np.ndarray, mass_threshold: float = 0.95,
) -> int:
    """Smallest count of topics whose top-ranked weights sum to ≥ mass_threshold.

    Generic over any "topic weight" vector — HDP's E[β_t] is the v1
    use-case; an LDA equivalent (e.g., row-normalized λ row-sums) would
    consume the same primitive. Caller provides the weights; this
    function does the ranking + cumulative-sum + threshold lookup.
    Truncation-independent: padding the input with arbitrarily many
    near-zero weights doesn't change the answer.

    Default 0.95 — PCA's "explained-variance" analog.
    """
    if not 0.0 < mass_threshold <= 1.0:
        raise ValueError(
            f"mass_threshold must be in (0, 1], got {mass_threshold}"
        )
    sorted_desc = np.sort(topic_weights)[::-1]
    cumsum = np.cumsum(sorted_desc)
    above = cumsum >= mass_threshold
    if not above.any():                  # fp slop on a perfectly-summing simplex
        return len(topic_weights)
    return int(np.argmax(above)) + 1


def _log_normalize_rows(M: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise log-normalize.

    Returns log(softmax(M, axis=1)). Subtracts the per-row max before
    exponentiating to avoid overflow on large positive entries; for very
    negative entries np.exp underflows to 0, which is benign.
    """
    row_max = M.max(axis=1, keepdims=True)
    shifted = M - row_max
    log_norm = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return shifted - log_norm


def _expect_log_sticks(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sethuraman-style E[log stick] expectation.

    Inputs `a, b` are length (T-1,) for the corpus stick or (K-1,) for a
    doc stick. Returns a length-(len(a)+1) vector — the trailing entry
    handles the truncation: q(stick_last = 1) = 1, so E[log W_last] = 0
    and only the cumulative E[log(1 - W_<last)] contributes.

    For β'_k ~ Beta(a_k, b_k):
      E[log W_k]      = digamma(a_k) - digamma(a_k + b_k)
      E[log(1 - W_k)] = digamma(b_k) - digamma(a_k + b_k)
      E[log β_k]      = E[log W_k] + sum_{l<k} E[log(1 - W_l)]
    """
    dig_sum = digamma(a + b)
    Elog_W = digamma(a) - dig_sum         # length (T-1,)
    Elog_1mW = digamma(b) - dig_sum       # length (T-1,)

    out = np.zeros(len(a) + 1, dtype=np.float64)
    out[:-1] = Elog_W
    out[1:] += np.cumsum(Elog_1mW)
    return out


def _expect_log_topics(lam: np.ndarray) -> np.ndarray:
    """E[log φ_tw] = ψ(λ_tw) − ψ(Σ_w λ_tw) for q(φ_t) = Dirichlet(λ_t), shape (T, V).

    λ here is the Dirichlet parameter itself, prior included: update_global
    sets λ ← (1 − ρ)λ + ρ(η + stats), and compute_elbo's topic KL is
    KL[Dir(λ) ‖ Dir(η)]. The reference code keeps λ without η and adds it
    back here (ψ(η + λ) − ψ(Vη + Σλ)); this module once mixed the two
    conventions, adding η both in the update and here, so the E-step saw a
    topic prior of 2η and the fixed point of the λ update was not the
    maximizer of the reported ELBO. See docs/design/hdp.md.
    """
    return digamma(lam) - digamma(lam.sum(axis=1, keepdims=True))


def _beta_kl(
    a: np.ndarray,
    b: np.ndarray,
    *,
    prior_a: float | np.ndarray,
    prior_b: float | np.ndarray,
) -> np.ndarray:
    """KL[Beta(a, b) ‖ Beta(prior_a, prior_b)], elementwise.

    Closed form:
      KL = log B(α0, β0) - log B(α, β)
         + (α - α0) * (ψ(α) - ψ(α + β))
         + (β - β0) * (ψ(β) - ψ(α + β))
    where B is the Beta function (B(x, y) = Γ(x)Γ(y)/Γ(x+y)).

    Returns a length-len(a) vector; broadcast `prior_a` / `prior_b` from a
    scalar if needed (used for corpus prior Beta(1, gamma) where prior_a is
    scalar and prior_b is scalar gamma).
    """
    pa = np.broadcast_to(np.asarray(prior_a, dtype=np.float64), a.shape)
    pb = np.broadcast_to(np.asarray(prior_b, dtype=np.float64), a.shape)

    log_B_prior = gammaln(pa) + gammaln(pb) - gammaln(pa + pb)
    log_B_post = gammaln(a) + gammaln(b) - gammaln(a + b)

    dig_sum = digamma(a + b)
    return (
        log_B_prior - log_B_post
        + (a - pa) * (digamma(a) - dig_sum)
        + (b - pb) * (digamma(b) - dig_sum)
    )


def _doc_e_step(
    *,
    indices: np.ndarray,
    counts: np.ndarray,
    Elogbeta_doc: np.ndarray,
    Elog_sticks_corpus: np.ndarray,
    alpha: float,
    K: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    warmup: int = 3,
    exit_in_warmup: bool = False,
) -> dict[str, np.ndarray | float]:
    """Per-document coordinate ascent for HDP variational posterior.

    Implements paper Eqs 15-18 (Wang/Paisley/Blei 2011). The inner loop
    rotates through four blocks:
      var_phi   (K, T)   — q(c_jk = t):  doc-atom k → corpus-atom t
      phi       (Wt, K)  — q(z_jn = k):  word n → doc-atom k
      a, b      (K-1,)   — q(π'_jt) = Beta(a, b)  (doc stick params)
    until the per-doc ELBO converges within `tol` (relative).

    Args:
      indices: vocab IDs for the unique words in this document, length Wt.
      counts: integer counts per unique word, length Wt.
      Elogbeta_doc: precomputed E[log φ_t,w] for the words in this doc,
        shape (T, Wt). Caller supplies this from the broadcast Elogbeta.
      Elog_sticks_corpus: E[log β] under the corpus stick variational
        posterior, length T.
      alpha: doc-level stick concentration (paper's α0).
      K: doc-level truncation level.
      max_iter: hard cap on coordinate-ascent iterations.
      tol: relative ELBO convergence threshold.
      warmup: skip the prior-correction terms in var_phi / phi updates for
        this many iterations. Wang's empirical stability trick.
      exit_in_warmup: let the convergence test fire during the warm-up, as the
        reference code's does. From the uniform start φ = 1/K every doc atom
        sees the same words, so the prior-free updates keep the atoms identical
        and reach a fixed point after one sweep; the ELBO then stops changing
        and the test exits before the stick terms ever enter. The document's
        responsibilities are then a single distribution over corpus topics,
        var_phi[k] = softmax_t((1/K) Σ_w n_w E[log φ_tw]) for every atom k: a
        soft, 1/K-tempered assignment without the stick priors. False (the
        default) runs past the warm-up to a local optimum of the document
        ELBO, as the paper specifies. See docs/design/hdp.md.

    Returns:
      Dict with keys: a, b, phi, var_phi, log_phi, log_var_phi, plus the
      four ELBO scalars: doc_loglik, doc_z_term, doc_c_term, doc_stick_kl.
    """
    Wt = len(indices)
    T = Elogbeta_doc.shape[0]
    counts_col = counts[:, None]

    # Initialize per-doc state.
    a = np.ones(K - 1, dtype=np.float64)
    b = alpha * np.ones(K - 1, dtype=np.float64)
    phi = np.full((Wt, K), 1.0 / K, dtype=np.float64)
    Elog_sticks_doc = _expect_log_sticks(a, b)  # (K,)

    # log_phi / log_var_phi populated inside the loop; declared here so the
    # final returned dict can reference them after the loop ends.
    log_phi = np.log(phi)
    log_var_phi = np.zeros((K, T), dtype=np.float64)
    var_phi = np.zeros((K, T), dtype=np.float64)

    # Invariant across the CAVI iters; cached to avoid recomputing per-iter.
    weighted_Elogbeta = Elogbeta_doc * counts_col.T  # (T, Wt)

    prev_elbo = -np.inf
    doc_loglik = doc_z_term = doc_c_term = 0.0
    doc_stick_kl = 0.0

    for it in range(max_iter):
        # 1) var_phi update — paper Eq 17. Shape (K, T).
        # E[log p(c_jk | β')] = Elog_sticks_corpus[t]
        # E[log p(w_jn | φ_k)] · counts contributes via phi.T @ (Elogbeta_doc * counts).T
        log_var_phi = phi.T @ weighted_Elogbeta.T  # (K, T)
        if it >= warmup:
            log_var_phi = log_var_phi + Elog_sticks_corpus[None, :]
        log_var_phi = _log_normalize_rows(log_var_phi)
        var_phi = np.exp(log_var_phi)

        # 2) phi update — paper Eq 18. Shape (Wt, K).
        log_phi = (var_phi @ Elogbeta_doc).T  # (Wt, K)
        if it >= warmup:
            log_phi = log_phi + Elog_sticks_doc[None, :]
        log_phi = _log_normalize_rows(log_phi)
        phi = np.exp(log_phi)

        # 3) a, b update — paper Eqs 15-16.
        phi_w = phi * counts_col  # (Wt, K)
        phi_sum = phi_w.sum(axis=0)  # (K,)
        a = 1.0 + phi_sum[: K - 1]
        # b[t] = α + Σ_{s>t} phi_sum[s]
        b = alpha + np.cumsum(phi_sum[1:][::-1])[::-1]
        Elog_sticks_doc = _expect_log_sticks(a, b)

        # 4) Compute doc ELBO and check convergence.
        # Term naming follows paper Eq 14 decomposition:
        #   doc_c_term = E[log p(c | β')] + H(q(c))    = Σ (Elog_sticks_corpus - log_var_phi) · var_phi
        #   doc_z_term = E[log p(z | π)]  + H(q(z))    = Σ_n count_n · Σ_k (Elog_sticks_doc - log_phi) · phi
        #   doc_loglik = E[log p(w | z, c, φ)]         = Σ phi.T · (var_phi @ (Elogbeta_doc * counts))
        #   doc_stick_kl = KL[q(π') ‖ p(π')]           — subtracted
        #
        # Note: doc_c_term sums over K doc-atoms (no count weighting — one c per atom).
        # doc_z_term sums over N word tokens; phi[n,k] is per-unique-type, so it must
        # be multiplied by counts_col to recover the per-token contribution.
        #
        # DEVIATION FROM REFERENCE: Wang/Paisley/Blei 2011 Eq 14 sums z-term over
        # tokens, but Wang's reference Python (blei-lab/online-hdp onlinehdp.py)
        # and the intel-spark Scala port both omit the count weighting and sum
        # per-unique-type. Without `* counts_col` the per-iter doc-ELBO trace is
        # not monotonic non-decreasing on docs with peaky counts (regression
        # caught by test_doc_e_step_per_iter_elbo_nondecreasing). See docs/design/hdp.md.
        doc_c_term = float(np.sum((Elog_sticks_corpus[None, :] - log_var_phi) * var_phi))
        doc_z_term = float(np.sum((Elog_sticks_doc[None, :] - log_phi) * phi * counts_col))
        data_part = var_phi @ weighted_Elogbeta  # (K, Wt)
        doc_loglik = float(np.sum(phi.T * data_part))
        doc_stick_kl = float(_beta_kl(a, b, prior_a=1.0, prior_b=alpha).sum())

        elbo = doc_loglik + doc_z_term + doc_c_term - doc_stick_kl

        # By default, don't allow early-exit before warmup completes — the
        # iter < warmup branch omits the prior-correction terms, so we need at
        # least one full post-warmup iter (it == warmup) before the relative-ELBO
        # test is meaningful. exit_in_warmup restores the reference's behaviour,
        # whose test runs from the second sweep on (see the docstring).
        first_test = 1 if exit_in_warmup else warmup + 1
        if it >= first_test and abs(elbo - prev_elbo) / max(abs(prev_elbo), 1.0) < tol:
            break
        prev_elbo = elbo

    return {
        "a": a, "b": b,
        "phi": phi, "var_phi": var_phi,
        "log_phi": log_phi, "log_var_phi": log_var_phi,
        "doc_loglik": doc_loglik,
        "doc_z_term": doc_z_term,
        "doc_c_term": doc_c_term,
        "doc_stick_kl": doc_stick_kl,
    }


class OnlineHDP(VIModel):
    """Online Hierarchical Dirichlet Process topic model.

    Implements Wang/Paisley/Blei 2011 stochastic VI for the HDP via the
    spark_vi VIModel contract: per-doc CAVI on workers (`local_update`),
    natural-gradient SVI step on the driver (`update_global`).

    Args:
      T: corpus-level truncation. Upper bound on the number of topics
        the model can discover; effective topic count is typically much
        smaller (the inactive corpus sticks shrink toward 0).
      K: doc-level truncation. Upper bound on topics per document.
        Should be much smaller than T — a document typically spans a
        handful of topics, not hundreds.
      vocab_size: V, number of distinct word IDs the model handles.
      alpha: doc-level stick concentration (paper's α0). Higher → more
        topics per doc.
      gamma: corpus-level stick concentration. Higher → more discovered
        topics overall.
      eta: symmetric Dirichlet concentration for the topic-word prior.
      gamma_shape: shape parameter for the Gamma init of λ. Default 100
        matches OnlineLDA (Hoffman 2010 onlineldavb.py).
      cavi_max_iter: hard cap on doc-CAVI iterations per doc.
      cavi_tol: relative ELBO convergence threshold for doc-CAVI early
        termination.
      optimize_gamma: if True, run a closed-form M-step on the corpus-stick
        concentration γ each iteration. Default True — γ optimization is
        the headline appeal of HDP (auto-discovers effective topic count).
        Closed form because Beta(1, γ) admits an exact ELBO maximizer
        (β* = -N/S); ρ_t damping applied at the call site. See docs/design/hdp.md.
      optimize_alpha: if True, run a closed-form M-step on the doc-stick
        concentration α each iteration. Default True (matches LDA's
        optimize_alpha default, docs/design/lda.md). Same Beta(1, α) closed
        form as γ; sufficient stat accumulated per-doc in local_update.
      optimize_eta: if True, run a scalar Newton step on the symmetric
        Dirichlet topic-word concentration η each iteration. Default
        False (matches LDA — η is the least-stable concentration in SVI
        per Hoffman 2010 §3.4). Reuses LDA's eta_newton_step helper.
      cavi_warmup_exit: if True, the document CAVI may stop during its
        warm-up, as Wang's reference code's does; for most documents it then
        stops at the warm-up's fixed point, before the stick terms enter (see
        `_doc_e_step`). Default False: the paper's CAVI, run to a local
        optimum of the document ELBO. The default tends to put each document
        on one topic and the corpus on two or three; True keeps more topics
        in use and recovers planted topics the default blends, but the stick
        priors then no longer shape the E-step, so the sticks prune little,
        and its fits score no better on the paper's ELBO. See
        docs/design/hdp.md and benchmarks/hdp_reference_comparison/.
    """

    def __init__(
        self,
        T: int,
        K: int,
        vocab_size: int,
        *,
        alpha: float = 1.0,
        gamma: float = 1.0,
        eta: float = 0.01,
        gamma_shape: float = 100.0,
        cavi_max_iter: int = 100,
        cavi_tol: float = 1e-4,
        optimize_gamma: bool = True,
        optimize_alpha: bool = True,
        optimize_eta: bool = False,
        cavi_warmup_exit: bool = False,
    ) -> None:
        if T < 2:
            raise ValueError(f"T must be >= 2 (need T-1 sticks), got {T}")
        if K < 2:
            raise ValueError(f"K must be >= 2 (need K-1 sticks), got {K}")
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        if eta <= 0:
            raise ValueError(f"eta must be > 0, got {eta}")
        if gamma_shape <= 0:
            raise ValueError(f"gamma_shape must be > 0, got {gamma_shape}")
        if cavi_max_iter < 1:
            raise ValueError(f"cavi_max_iter must be >= 1, got {cavi_max_iter}")
        if cavi_tol <= 0:
            raise ValueError(f"cavi_tol must be > 0, got {cavi_tol}")

        self.T = int(T)
        self.K = int(K)
        self.V = int(vocab_size)
        # Initial values used by initialize_global to seed global_params.
        # Past init, γ/α/η live in global_params (broadcast each iter,
        # mutated by update_global when the optimize_* flags are on).
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.gamma_shape = float(gamma_shape)
        self.cavi_max_iter = int(cavi_max_iter)
        self.cavi_tol = float(cavi_tol)
        self.optimize_gamma = bool(optimize_gamma)
        self.optimize_alpha = bool(optimize_alpha)
        self.optimize_eta = bool(optimize_eta)
        self.cavi_warmup_exit = bool(cavi_warmup_exit)

    # Stub methods filled in by Tasks 7-12.
    def initialize_global(self, data_summary: Any | None) -> dict[str, np.ndarray]:
        """Random Gamma(gamma_shape, 1/gamma_shape) init for λ (T, V).

        Departs from Wang's reference, which uses Gamma(1, 1) · D · 100 /
        (T·V) − η: about 100 pseudo-tokens per document spread over the
        topics, with the −η cancelling the η its E-step adds back. Ours
        matches LDA; gamma_shape=100 traces back to Hoffman 2010
        onlineldavb.py line 126. λ here holds η (see `_expect_log_topics`).

        Corpus sticks (u, v) start at the prior Beta(1, γ): u = 1, v = γ,
        whose E[β_t] decays geometrically with t (2^-(t+1) at γ = 1). Wang's
        reference uses v = [T-1, T-2, ..., 1] ("make a uniform at
        beginning"): W_t ~ Beta(1, T-1-t) gives E[β_t] = 1/T for every t, so
        its first E-step sees no ordering. Either way the sticks are set from
        the statistics after the first step. Measured on 20 Newsgroups,
        switching to the reference's start does not change the outcome
        (benchmarks/hdp_reference_comparison/results.md).
        """
        lam = np.random.gamma(
            shape=self.gamma_shape,
            scale=1.0 / self.gamma_shape,
            size=(self.T, self.V),
        )
        u = np.ones(self.T - 1, dtype=np.float64)
        v = np.full(self.T - 1, self.gamma, dtype=np.float64)
        # γ/α/η wrapped as 0-d ndarrays so combine_stats and broadcast
        # round-trips see uniform types regardless of optimization state.
        return {
            "lambda": lam,
            "u": u,
            "v": v,
            "gamma": np.array(self.gamma),
            "alpha": np.array(self.alpha),
            "eta": np.array(self.eta),
        }

    def local_update(
        self,
        rows: Iterable[Any],
        global_params: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """E-step on one Spark partition.

        For each doc in the partition: run _doc_e_step, scatter the per-doc
        suff-stat into the partition-level (T, V) accumulator on the
        relevant columns, accumulate scalar ELBO contributions.

        Returned dict keys are reduced elementwise across partitions by the
        runner's default combine_stats; see the return statement below for
        the full key list.
        """
        lam = global_params["lambda"]              # (T, V)
        u = global_params["u"]                     # (T-1,)
        v = global_params["v"]                     # (T-1,)
        # α now lives in global_params — read each iter so optimize_alpha
        # updates from the previous update_global propagate without
        # needing a fresh broadcast of self. η is already inside λ.
        alpha = float(global_params["alpha"])

        # Precompute Elogbeta and Elog_sticks_corpus once per partition;
        # both are shared across all docs in the partition.
        Elogbeta = _expect_log_topics(lam)
        Elog_sticks_corpus = _expect_log_sticks(u, v)

        lambda_stats = np.zeros((self.T, self.V), dtype=np.float64)
        var_phi_sum_stats = np.zeros(self.T, dtype=np.float64)
        doc_loglik_sum = 0.0
        doc_z_term_sum = 0.0
        doc_c_term_sum = 0.0
        doc_stick_kl_sum = 0.0
        n_docs = 0
        # Sufficient statistic for α closed-form: Σ_d Σ_k E[log(1 - V_jk)]
        # = Σ_d Σ_k [ψ(b_jk) − ψ(a_jk + b_jk)] from per-doc Beta(a, b)
        # posteriors. Accumulated only when the flag is on so the
        # no-optimize path keeps its current shape.
        s_alpha = 0.0 if self.optimize_alpha else None

        for doc in rows:
            indices = np.asarray(doc.indices)
            counts = np.asarray(doc.counts, dtype=np.float64)

            r = _doc_e_step(
                indices=indices, counts=counts,
                Elogbeta_doc=Elogbeta[:, indices],
                Elog_sticks_corpus=Elog_sticks_corpus,
                alpha=alpha,
                K=self.K,
                max_iter=self.cavi_max_iter,
                tol=self.cavi_tol,
                warmup=3,
                exit_in_warmup=self.cavi_warmup_exit,
            )

            # Scatter λ suff-stat into the touched columns — paper Eq 21.
            # var_phi (K, T) maps doc-atom k to corpus-atom t.
            # phi (Wt, K) maps unique-word w to doc-atom k.
            # phi_w (Wt, K) = phi * counts[:, None] = per-token phi.
            # contrib (T, Wt) = var_phi.T @ phi_w.T
            phi_w = r["phi"] * counts[:, None]
            contrib = r["var_phi"].T @ phi_w.T            # (T, Wt)
            # Safe: BOWDocument indices are unique (no fancy-index aliasing).
            lambda_stats[:, indices] += contrib

            var_phi_sum_stats += r["var_phi"].sum(axis=0)
            doc_loglik_sum += r["doc_loglik"]
            doc_z_term_sum += r["doc_z_term"]
            doc_c_term_sum += r["doc_c_term"]
            doc_stick_kl_sum += r["doc_stick_kl"]
            n_docs += 1

            if s_alpha is not None:
                a_doc, b_doc = r["a"], r["b"]
                s_alpha += float((digamma(b_doc) - digamma(a_doc + b_doc)).sum())

        out: dict[str, np.ndarray] = {
            "lambda_stats": lambda_stats,
            "var_phi_sum_stats": var_phi_sum_stats,
            "doc_loglik_sum": np.array(doc_loglik_sum),
            "doc_z_term_sum": np.array(doc_z_term_sum),
            "doc_c_term_sum": np.array(doc_c_term_sum),
            "doc_stick_kl_sum": np.array(doc_stick_kl_sum),
            "n_docs": np.array(float(n_docs)),
        }
        if s_alpha is not None:
            out["s_alpha"] = np.array(s_alpha)
        return out

    def update_global(
        self,
        global_params: dict[str, np.ndarray],
        target_stats: dict[str, np.ndarray],
        learning_rate: float,
    ) -> dict[str, np.ndarray]:
        """SVI natural-gradient step on (λ, u, v) plus optional M-steps on
        the concentration hyperparameters γ, α, η. Paper Eqs 22-27 cover
        the (λ, u, v) updates; the concentration M-steps are a v3 follow-on
        documented in docs/design/hdp.md.

        target_stats arrive already corpus-scaled by the runner — i.e.
        lambda_stats here is D × (sum over batch) / batch_size, same for
        var_phi_sum_stats and s_alpha. The natural-gradient updates on
        each global collapse to a convex combination:

          λ_new   = (1 - ρ) · λ + ρ · (η + target_lambda_stats)
          u_new   = (1 - ρ) · u + ρ · (1 + s_head)
          v_new   = (1 - ρ) · v + ρ · (γ + s_tail)

        where s = target_var_phi_sum_stats (length T),
              s_head = s[:T-1],
              s_tail[t] = sum_{l>t} s[l]   for t = 0..T-2.

        Concentration M-steps then run on the JUST-UPDATED (u, v, λ),
        matching LDA's "η Newton from updated λ" pattern (lda.py
        update_global). Each is gated on its optimize_* flag, ρ_t-damped,
        and floored at 1e-3:

          γ closed form (Beta(1, γ) prior over corpus sticks):
            S_γ      = Σ_t [ψ(v_t) − ψ(u_t + v_t)]   (length T-1)
            γ*       = -(T - 1) / S_γ
            γ_new    = clip((1 - ρ) · γ + ρ · γ*, 1e-3)

          α closed form (Beta(1, α) prior over per-doc sticks):
            S_α      = corpus-scaled Σ_d Σ_k [ψ(b_jk) − ψ(a_jk + b_jk)]
            α*       = -D · (K - 1) / S_α
            α_new    = clip((1 - ρ) · α + ρ · α*, 1e-3)

          η scalar Newton (Hoffman 2010 §3.4, computed from updated λ):
            S_η      = Σ_t Σ_v E[log φ_tv]   from new_lambda
            Δη       = eta_newton_step(η, S_η, T, V)
            η_new    = clip(η + ρ · Δη, 1e-3)

        γ and α use closed form (no Newton) because Beta(1, β)'s ELBO
        contribution is N · log β + (β − 1) · S, whose derivative
        N/β + S has a single root at β* = -N/S — exact, in one step. η
        on a Dirichlet has no such closed form (gammaln of a sum), so
        Newton is the cheapest exact iterate. See docs/design/hdp.md for the full
        derivation.
        """
        rho = float(learning_rate)
        lam = global_params["lambda"]
        u = global_params["u"]
        v = global_params["v"]
        gamma = float(global_params["gamma"])
        alpha = float(global_params["alpha"])
        eta = float(global_params["eta"])

        s = target_stats["var_phi_sum_stats"]
        s_head = s[: self.T - 1]
        s_tail = np.cumsum(s[1:][::-1])[::-1]  # length T-1

        # 1. λ, u, v natural-gradient updates use the OLD γ, η — these are
        #    SVI steps at this ρ_t, not Newton steps. Concentration M-steps
        #    below run on the just-updated (u, v, λ).
        new_lambda = (1.0 - rho) * lam + rho * (eta + target_stats["lambda_stats"])
        new_u = (1.0 - rho) * u + rho * (1.0 + s_head)
        new_v = (1.0 - rho) * v + rho * (gamma + s_tail)

        # 2. γ closed form on the updated (u, v).
        new_gamma = gamma
        if self.optimize_gamma:
            s_gamma = float((digamma(new_v) - digamma(new_u + new_v)).sum())
            gamma_star = beta_concentration_closed_form(
                n=self.T - 1, s_log_one_minus=s_gamma,
            )
            new_gamma = max((1.0 - rho) * gamma + rho * gamma_star, 1e-3)

        # 3. α closed form using local_update's accumulated s_alpha.
        #    Skip if the stat isn't present — local_update only emits it
        #    when self.optimize_alpha is True, so this guard also makes
        #    the unit tests' synthetic-stat dicts work without the key.
        new_alpha = alpha
        if self.optimize_alpha and "s_alpha" in target_stats:
            D = float(target_stats["n_docs"])
            s_alpha = float(target_stats["s_alpha"])
            alpha_star = beta_concentration_closed_form(
                n=D * (self.K - 1), s_log_one_minus=s_alpha,
            )
            new_alpha = max((1.0 - rho) * alpha + rho * alpha_star, 1e-3)

        # 4. η scalar Newton on the updated λ. Same shape as LDA's η
        #    update — global stat from current λ alone, no local
        #    contribution. T plays K's role (number of topics in HDP).
        new_eta = eta
        if self.optimize_eta:
            e_log_phi_sum = float(
                (digamma(new_lambda)
                 - digamma(new_lambda.sum(axis=1, keepdims=True))).sum()
            )
            delta_eta = eta_newton_step(
                eta=eta, e_log_phi_sum=e_log_phi_sum, K=self.T, V=self.V,
            )
            new_eta = max(eta + rho * delta_eta, 1e-3)

        return {
            "lambda": new_lambda,
            "u": new_u,
            "v": new_v,
            "gamma": np.array(new_gamma),
            "alpha": np.array(new_alpha),
            "eta": np.array(new_eta),
        }

    def compute_elbo(
        self,
        global_params: dict[str, np.ndarray],
        aggregated_stats: dict[str, np.ndarray],
    ) -> float:
        """Full ELBO from paper Eq 14.

        Per-doc terms come from aggregated_stats (already summed by
        local_update across docs and combine_stats across partitions).
        Corpus-level KL terms are computed driver-side from current
        global params:
          KL[q(β') ‖ p(β')]  : Beta(u_k, v_k) ‖ Beta(1, γ), summed k.
          KL[q(φ) ‖ p(φ)]    : Dirichlet(λ_t) ‖ Dirichlet(η · 1_V), summed t.

        In minibatch mode, the per-doc piece is the *minibatch* sum, not
        corpus-rescaled. The reported ELBO is therefore a noisy unbiased
        estimator of the corpus-scale bound; the ELBO trend test uses
        smoothed-endpoint comparison to absorb the variance.
        """
        per_doc = (
            float(aggregated_stats["doc_loglik_sum"])
            + float(aggregated_stats["doc_z_term_sum"])
            + float(aggregated_stats["doc_c_term_sum"])
            - float(aggregated_stats["doc_stick_kl_sum"])
        )

        # γ / η read from global_params so optimize_* updates from the
        # previous update_global feed back into the prior KL terms here.
        gamma = float(global_params["gamma"])
        eta = float(global_params["eta"])

        # Corpus stick KL — summed over k = 0..T-2.
        corpus_stick_kl = float(_beta_kl(
            global_params["u"], global_params["v"],
            prior_a=1.0, prior_b=gamma,
        ).sum())

        # Topic Dirichlet KL — Dirichlet(λ_t) ‖ Dirichlet(η · 1_V), summed t.
        # KL[Dir(λ) ‖ Dir(η)] = lgamma(sum(λ)) - sum(lgamma(λ))
        #                     - lgamma(V·η)   + V·lgamma(η)
        #                     + sum((λ - η) · (digamma(λ) - digamma(sum(λ))))
        lam = global_params["lambda"]
        lam_sum = lam.sum(axis=1)                                   # (T,)
        topic_kl = float(np.sum(
            gammaln(lam_sum) - gammaln(lam).sum(axis=1)
            - gammaln(self.V * eta) + self.V * gammaln(eta)
            + np.sum(
                (lam - eta)
                * (digamma(lam) - digamma(lam_sum)[:, None]),
                axis=1,
            )
        ))

        return per_doc - corpus_stick_kl - topic_kl

    def infer_local(
        self,
        row: Any,
        global_params: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Single-doc frozen-globals doc-CAVI.

        Runs `_doc_e_step` on one BOWDocument with the broadcast Elogβ and
        Elog_sticks_corpus held fixed (no global update). Returns the
        variational posterior plus the derived per-doc θ — the
        topic-proportion vector that downstream Stage-2 OU consumes.

        Per-doc θ derivation: θ_t = Σ_k π_k(a, b) · var_phi[k, t], where
        π_k(a, b) is the doc stick-breaking mean
        (E[π_k] = a_k / (a_k + b_k) · prod_{l<k}(b_l / (a_l + b_l)))
        for k = 0..K-2, with the last atom absorbing the remainder.
        """
        lam = global_params["lambda"]
        u = global_params["u"]
        v = global_params["v"]
        alpha = float(global_params["alpha"])

        Elogbeta = _expect_log_topics(lam)
        Elog_sticks_corpus = _expect_log_sticks(u, v)

        indices = np.asarray(row.indices)
        counts = np.asarray(row.counts, dtype=np.float64)

        r = _doc_e_step(
            indices=indices, counts=counts,
            Elogbeta_doc=Elogbeta[:, indices],
            Elog_sticks_corpus=Elog_sticks_corpus,
            alpha=alpha,
            K=self.K,
            max_iter=self.cavi_max_iter,
            tol=self.cavi_tol,
            warmup=3,
            exit_in_warmup=self.cavi_warmup_exit,
        )

        # Doc stick mean: pi_k = E[π_k] under Beta(a, b) factors.
        a, b = r["a"], r["b"]
        E_W = a / (a + b)                              # length K-1
        E_1mW = b / (a + b)                            # length K-1
        pi_doc = np.zeros(self.K, dtype=np.float64)
        pi_doc[: self.K - 1] = E_W * np.concatenate([[1.0], np.cumprod(E_1mW)[:-1]])
        pi_doc[self.K - 1] = 1.0 - pi_doc[: self.K - 1].sum()

        # θ = pi_doc @ var_phi  → shape (T,)
        theta = pi_doc @ r["var_phi"]

        return {
            "a": a,
            "b": b,
            "phi": r["phi"],
            "var_phi": r["var_phi"],
            "theta": theta,
        }

    def iteration_summary(
        self,
        global_params: dict[str, np.ndarray],
    ) -> str:
        """Short live-training diagnostic.

        Reports:
          - Active-topic counts at three mass thresholds (0.5 / 0.9 / 0.99)
            — smallest k such that the top-k E[β_t] sum to ≥ threshold.
            Three thresholds rather than one because the head (0.5) tends
            to be a handful of dominant topics while the tail (0.99)
            reveals how much of the corpus prior is spread over the
            longer tail. Truncation-independent for any T past the count.
          - Perplexity-effective topic count exp(H(E[β])) — a continuous
            "effective N" that's not pinned to a single threshold. Equal
            to the number of topics when E[β] is uniform, drops toward 1
            as mass concentrates on one topic.
          - Top-5 corpus stick weights, descending.
          - Spread of λ row sums (max / min).
        """
        u = global_params["u"]
        v = global_params["v"]
        lam = global_params["lambda"]
        gamma = float(global_params["gamma"])
        alpha = float(global_params["alpha"])
        eta = float(global_params["eta"])

        E_beta = expected_corpus_betas(u, v, T=self.T)
        thresholds = (0.5, 0.9, 0.99)
        n_active = [topic_count_at_mass(E_beta, t) for t in thresholds]
        nonzero = E_beta > 0
        entropy = -float(np.sum(E_beta[nonzero] * np.log(E_beta[nonzero])))
        eff = float(np.exp(entropy))
        top5 = np.sort(E_beta)[::-1][:5]
        lam_sum = lam.sum(axis=1)
        spread = float(lam_sum.max() / max(lam_sum.min(), 1e-12))

        active_str = "/".join(str(n) for n in n_active)
        thresh_str = ",".join(f"{t:g}" for t in thresholds)
        top_vals_str = ",".join(f"{x:.3f}" for x in top5)
        return (
            f"active topics @({thresh_str})={active_str} of T={self.T}, "
            f"eff={eff:.2f}, "
            f"top E[β]={top_vals_str}, "
            f"λ-row-sum spread={spread:.2f}, "
            f"γ={gamma:.3f}, α={alpha:.3f}, η={eta:.4f}"
        )

    def get_metadata(self) -> dict[str, Any]:
        """Shape constants for VIResult round-trip — T corpus-stick truncation,
        K doc-stick truncation, V vocab size.
        """
        return {"T": self.T, "K": self.K, "V": self.V}

    def iteration_diagnostics(
        self, global_params: dict[str, np.ndarray],
    ) -> dict[str, float | np.ndarray]:
        """Per-iter trajectories of optimized concentrations.

        γ, α, η are all scalars. λ and the corpus sticks (u, v) are
        intentionally omitted — (T, V) and length-(T-1) traces are too heavy.
        """
        return {
            "gamma": float(global_params["gamma"]),
            "alpha": float(global_params["alpha"]),
            "eta":   float(global_params["eta"]),
        }
