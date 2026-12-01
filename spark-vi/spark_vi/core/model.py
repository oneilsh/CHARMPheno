"""VIModel: the base class model authors subclass.

See docs/design/two-engines.md for the contract's design rationale (one
contract, two engines). The three required methods correspond to the
three slots in the standard distributed VI iteration:

    lambda_{t+1} = (1 - rho_t) * lambda_t  +  rho_t * lambda_hat(sum_p s_p)
    ^--- update_global                        ^--- aggregated local_updates
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable

import numpy as np


class VIModel(ABC):
    """Base class for models fittable by VIRunner.

    Subclasses implement initialize_global, local_update, and update_global.
    Optional hooks — combine_stats, compute_elbo, has_converged — have
    sensible defaults.

    The instance itself is pickled into every Spark task (VIRunner ships it in
    the E-step closure), so keep its pickled state small: array-shaped state
    belongs in global_params (broadcast once per iteration) or, if driver-only,
    is dropped in `__getstate__` (as DagGatedOnlineLDA does with its seed arrays).
    """

    @abstractmethod
    def initialize_global(self, data_summary: Any | None) -> dict[str, np.ndarray]:
        """Return starting values of the global variational parameters.

        Args:
            data_summary: optional model-defined summary (e.g. the vocabulary size)
                that the caller passes to the runner's `fit(data_summary=...)`; the
                runners forward it unchanged. Models that need nothing can ignore it.
        """

    @abstractmethod
    def local_update(
        self,
        rows: Iterable[Any],
        global_params: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """E-step on one data partition.

        Args:
            rows: iterable over the partition's local rows.
            global_params: what `broadcast_params` returned for the current global
                variational parameters (by default, the parameters themselves).

        Returns:
            A dict of additive sufficient statistics (or gradient contributions).
        """

    @abstractmethod
    def update_global(
        self,
        global_params: dict[str, np.ndarray],
        target_stats: dict[str, np.ndarray],
        learning_rate: float,
    ) -> dict[str, np.ndarray]:
        """M-step: apply the natural-gradient update with stepsize rho_t.

        target_stats are aggregated sufficient statistics already pre-scaled
        to form the natural-gradient target. A model should compute
        lambda_hat = prior_natural_params + target_stats and interpolate
        against the current global_params via learning_rate. In mini-batch
        mode the runner has multiplied by corpus_size / batch_size so the
        same arithmetic produces an unbiased estimate of the full-corpus
        target; in full-batch mode the values equal the raw aggregated stats.
        Models do not need to know which mode is active.
        """

    # Optional overrides ----------------------------------------------------

    def broadcast_params(self, global_params: dict[str, np.ndarray]) -> dict[str, Any]:
        """What the E-step needs this iteration, computed once on the driver.

        The runners ship THIS (not `global_params`) to `local_update`. The default
        is `global_params` itself. A model whose E-step reads a transform of the
        globals overrides it to ship the transform instead: the topic models ship
        exp(E[log β]) rather than λ, as MLlib's online LDA does, so the digamma over
        the whole (K, V) matrix runs once per iteration instead of once per
        partition. `local_update` must accept what this returns.
        """
        return global_params

    def combine_stats(
        self,
        a: dict[str, np.ndarray],
        b: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Elementwise-sum two sufficient-statistic dicts.

        Default implementation is correct for models whose statistics live
        in dense NumPy arrays (most exponential-family VI models). Override
        for sparse or structured statistics (the DAG-gated model's row-sparse
        statistics are an example).
        """
        keys = set(a) | set(b)
        out: dict[str, np.ndarray] = {}
        for k in keys:
            if k in a and k in b:
                out[k] = np.asarray(a[k]) + np.asarray(b[k])
            elif k in a:
                out[k] = np.asarray(a[k])
            else:
                out[k] = np.asarray(b[k])
        return out

    def compute_elbo(
        self,
        global_params: dict[str, np.ndarray],
        aggregated_stats: dict[str, np.ndarray],
    ) -> float:
        """ELBO surrogate for diagnostics; override for a real bound.

        aggregated_stats here are the raw aggregated sufficient statistics
        over the current iteration's data — not pre-scaled to a corpus-level
        target. Use them for ELBO terms that represent observed data evidence.
        Note this differs from the target_stats passed to update_global.

        Default returns NaN, which callers treat as 'ELBO not available'.

        ELBO term placement pattern
        ---------------------------
        When an ELBO term depends on per-record local state — γ_d, per-doc
        auxiliary normalizers, sample-level expectations, etc. — that is
        already in scope inside local_update, accumulate that term *there*
        as a scalar entry in the returned suff-stats dict. The runner sums
        it across partitions via combine_stats; compute_elbo just reads the
        scalar back out.

        Trying to recover such a term inside compute_elbo is a trap: you'd
        have to either re-run local_update from scratch, or stash per-record
        state into a corpus-sized array (memory blowup on large corpora).

        compute_elbo is the right home for ELBO terms that depend only on
        global_params — typically global Dirichlet/Gaussian KL terms — which
        are cheap to evaluate once on the driver.

        See OnlineLDA for a worked example: doc_loglik_sum and
        doc_theta_kl_sum are accumulated in local_update; the global
        Dirichlet KL on β is the only term computed in compute_elbo.
        """
        return float("nan")

    def has_converged(
        self,
        elbo_trace: list[float],
        convergence_tol: float,
    ) -> bool:
        """Default: converged when the relative ELBO improvement falls below tol.

        Returns False until at least two finite ELBO values are present.
        """
        if len(elbo_trace) < 2:
            return False
        prev, curr = elbo_trace[-2], elbo_trace[-1]
        if not (np.isfinite(prev) and np.isfinite(curr)):
            return False
        denom = max(abs(prev), 1e-12)
        return abs(curr - prev) / denom < convergence_tol

    def iteration_summary(self, global_params: dict[str, np.ndarray]) -> str:
        """Optional model-defined string appended to the runner's per-iter log line.

        Returning "" (the default) leaves the log line untouched. Models with
        small global scalars/vectors worth surfacing every iteration — concentration
        parameters, mixing weights, etc. — override this. Keep it short and on
        one line; the runner already prints ELBO, batch, ρ_t, and wall time.
        """
        return ""

    def get_metadata(self) -> dict[str, Any]:
        """Return shape/config info to bake into VIResult.metadata.

        Used at save time for any state needed to reconstruct the model
        that isn't recoverable from global_params alone (e.g. HDP's K
        doc-truncation, which only appears in per-doc transient state).
        Default returns {}. Override to stamp shape constants.
        """
        return {}

    def iteration_diagnostics(
        self, global_params: dict[str, np.ndarray]
    ) -> dict[str, Any]:
        """Return small per-iteration values to persist into VIResult.diagnostic_traces.

        Returned dict keys accumulate into VIResult.diagnostic_traces over
        the fit. Default is empty. Override to expose hyperparameters,
        top-N labels, active-topic counts, or other small diagnostics
        whose per-iter trajectories are worth keeping.

        Permitted value kinds (each trace key must stay homogeneous across
        iterations — don't mix scalar with array with list):

          * numeric scalar (`int`, `float`, NumPy scalar, 0-d ndarray)
            — round-trips inline in `manifest.json` as a JSON list.
          * `np.ndarray` of any rank — round-trips as a sidecar
            `traces/<name>.npy` of shape `(n_iter, *dims)`. 1-D (e.g. a
            K-vector) and higher-rank (e.g. STM's (P, K) Gamma) both work.
          * any other JSON-serializable value (`list`, `dict`, `str`,
            ...) — round-trips inline in `manifest.json` as-is. Useful
            for top-N term labels, named-region markers, etc.

        Keep values small — this is opt-in (the default returns {}), and the
        framework persists faithfully with no size cap, so a (K, V) topic-word
        matrix per iter would bloat every checkpoint. A model that would
        otherwise emit heavy per-iter state should suppress it here (return {}
        or omit the key).
        """
        return {}

    def infer_local(self, row, global_params: dict[str, np.ndarray]):
        """Optional capability: per-row variational posterior under fixed global params.

        Models with local latent variables (LDA, HDP) override this to enable
        VIRunner.transform. Models without (e.g. CountingModel) leave it
        unimplemented.

        MUST be a pure function of (row, global_params). No dependence on
        instance state from training. This invariant keeps a future MLlib
        Estimator/Transformer compatibility shim mechanical.

        Default raises NotImplementedError naming the concrete subclass.
        Silent fallback would mask a real user error.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement local inference. "
            f"Models without per-row latent variables cannot be used with "
            f"VIRunner.transform()."
        )
