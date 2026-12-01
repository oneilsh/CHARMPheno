# Structural topic model

## Context

LDA and HDP use document metadata only after the fit, to describe how topic
proportions vary. To let a covariate inform topic discovery (so a document's
covariates shift prior mass toward the topics common among similar documents), the
covariate must be part of the model. Two designs were considered: a per-group
asymmetric Dirichlet $\alpha^{(b)}$, which keeps conjugacy but handles one categorical
covariate at a time, and the structural topic model (STM; Roberts, Stewart and
Airoldi, 2016), whose logistic-normal prior regresses on covariates. The STM with
one-hot categoricals contains the per-group $\alpha$ as a special case, and it also
handles continuous covariates, several covariates at once, and interactions.

## Decision

**Model: the prevalence STM.**

$$\beta_k \sim \mathrm{Dir}(\eta), \qquad \eta_d \sim \mathcal{N}(\Gamma^\top x_d,\ \Sigma), \qquad \theta_d = \mathrm{softmax}(\eta_d),$$

then tokens as in LDA. Covariates act on topic prevalence through $\Gamma$ ($P \times
K$); $\beta$ stays shared and Dirichlet-conjugate. Content covariates (a
covariate-dependent $\beta$, SAGE-style) are not implemented. `OnlineSTM` is a sibling
of `OnlineLDA`, not a superset: an intercept-only STM still pays the per-document
optimization, so LDA remains the model for covariate-free fits.

**Per-document inference: two-step Laplace.** The softmax makes the document update
non-conjugate.
1. L-BFGS with an analytic gradient finds the MAP $\hat\eta_d$, cold-started at
   $\eta_d = 0$ on every outer iteration, so `local_update` stays stateless and any
   document can be sampled into any minibatch.
2. The analytic Hessian of the negative log joint at $\hat\eta_d$ (prior precision
   plus the count-weighted $\mathrm{diag}(p) - pp^\top$ term) gives the Laplace
   covariance $\nu_d = H^{-1}$. L-BFGS's running inverse-Hessian approximation is not
   used: it reflects the directions the optimizer explored, not the curvature at the
   mode, and the exact Hessian costs one $K \times K$ evaluation.

The objective is not globally convex, so $H$ can be indefinite when the prior is weak
or L-BFGS stops short. $H$ is inverted through a Cholesky attempt; if that fails, the
symmetrized $H$ is eigendecomposed and its eigenvalues floored at the smallest
eigenvalue of the prior precision $\Sigma^{-1}$ (over the same coordinates). Where the
data term is locally convex $H \succeq \Sigma^{-1}$, so $\nu_d \preceq \Sigma$: the
floor restores that bound in the directions it repairs, so a repaired $\nu_d$ is never
wider than the prior. The common case is unchanged, and $\nu_d$ is always symmetric
positive definite, so the KL's log-determinant is defined. The floor used to be
$\max(\lambda_{\max}\cdot 10^{-10}, 10^{-12})$, which let one document's $\nu_d$ reach
about $10^{10}$; added to the $\Sigma$ scatter, that one document set the M-step's
scale, and a free $\Sigma$ diagonal ran away from it (on poliblog5k: median diagonal 679
after the first M-step, $5\times10^{8}$ after six; with the prior floor it settles at
3.5). R's `stm` bounds $\nu_d$ the same way in spirit, by raising $H$'s diagonal to
diagonal dominance.

**M-step: natural gradient for $\beta$, stochastic EM for $\Gamma$ and $\Sigma$.**
- $\lambda$: the LDA natural-gradient step.
- $\Gamma$: ridge regression on aggregated cross-products,
  $\hat\Gamma = (X^\top X + \lambda_{\text{ridge}} I)^{-1} X^\top M$, then
  $\Gamma \leftarrow (1-\rho)\Gamma + \rho\hat\Gamma$.
- $\Sigma$: see below, blended the same way.

$\Gamma$ and $\Sigma$ are hyperparameters of the prior, not natural parameters of a
variational distribution, so the blend is a stochastic approximation of the M-step
(online EM; Cappé and Moulines, 2009), the same position the learned $\alpha$ has in
[LDA](lda.md). Minibatch STM converges to a neighbourhood of the full-batch optimum.

**Stabilizers.** Random initialization of the STM is fragile: depending on the initial
$\Sigma$ it either collapses topics or lets $\Sigma$ grow without bound. Three
measures address this, each necessary:

1. **Reference topic** (`reference_topic=True`, the default). The softmax is
   invariant to adding a constant to every $\eta_{dk}$, so the likelihood leaves the
   level of $\eta$ free and only the prior pins it. Topic 0 has $\eta \equiv 0$ and
   the other $K-1$ are optimized relative to it, as in the published CTM and STM.
   Topic 0 is the first background topic, so it is allowed in every document. The
   reduced gradient and Hessian are the free-by-free sub-blocks of the full ones.
   $\Gamma$ and $\Sigma$ keep full shape; topic 0 is dropped from the prior-side
   statistics, so its $\Gamma$ column solves to 0.
2. **Spectral initialization** of $\beta$ ([spectral init](spectral-init.md)), at the
   scale an E-step produces: $\lambda_k = \eta + (N_{\text{tokens}}/K)\,\beta_{0k}$
   when the corpus size is known (`data_summary["n_tokens"]`, or `spectral_scale`).
   The first E-step reads the topics through $\psi(\lambda_{kw}) - \psi(\sum_w
   \lambda_{kw})$, and $\psi(x) \approx -1/x$ for $x \ll 1$, so at the legacy
   $\lambda = 100\,\beta_0$ (still used when the size is not given) every entry under
   one pseudo-count reads as impossible: the first E-step sees a far sparser set of
   topics than $\beta_0$, and the fit settles in another optimum. On poliblog5k this
   took the median matched-topic JSD to R's `stm` from 0.43 to 0.21 and the covariate
   effects from a third of R's to three quarters
   (`benchmarks/stm_r_comparison/results.md`).
3. **A unit-diagonal correlation $\Sigma$**, below.

**$\Sigma$ is a correlation matrix with unit diagonal.** $\Sigma$ is full, so the model
carries topic correlations (Blei and Lafferty, 2007). After each M-step
$\Sigma_{ii} = 1$ exactly. The per-topic sample variance is used only to standardize
the off-diagonals:

$$R_{ij} = \operatorname{clip}\!\left(\frac{S_{ij}/N_{ij}}{\sqrt{(S_{ii}/N_{ii})(S_{jj}/N_{jj})}},\ -1,\ 1\right)$$

on pairs with support $N_{ij} \ge$ `min_pair_support`, where $S$ is the residual
scatter of $\hat\eta_d - \Gamma^\top x_d$ plus the Laplace covariances; unsupported
pairs keep their current value. A free per-topic variance let a weakly identified
topic run away: saturation of the softmax removed the likelihood's restoring force,
the residual grew, the variance grew, the prior loosened, and so on. Measured on a
clinical corpus, one topic's variance reached $2.7\times10^{5}$ by iteration 28 and
the ELBO diverged; with the diagonal pinned the same fit converged. The clip is needed
because $S_{ij}/N_{ij}$ averages over the documents where both topics are active while
each variance averages over its own, larger set, so the ratio can exceed 1 (measured:
up to about 22% of observed pairs).

**Gating.** An optional `TopicBlockPartition` gives each group of documents its own
foreground block of topics beside a shared background block. A document's allowed set
is the background plus its group's block; $\eta$ is optimized only over that set, and
other topics get $\theta = 0$ and no statistics. The prior is the marginal
$\Sigma_{AA}$ over the allowed set $A$. The $\Sigma$ estimator above assumes each
document is in one group (the shim's `docGroupCol` gives one). Then no document ever
inverts a cross-group entry, the inverted sub-blocks are fully observed, and the full
$\Sigma$ need not be positive definite. Cross-group correlations are not estimated;
documents in several groups would bring a cross-group block into the E-step, which
would then need completing. The group variable must not appear in the prevalence formula: within a
foreground block it is constant, and the regression would be rank-deficient.

**Lazy block updates.** A block (the background, or a group's foreground) with no
documents in the minibatch is left unchanged: its $\Gamma$ columns and $\Sigma$
entries skip the blend. Without this, minibatches that miss a rare group pull its
$\Gamma$ toward 0 and its $\Sigma$ toward the floor, in proportion to how often they
miss it. Present blocks are estimated from ratio targets (a normal-equations solve, a
per-pair mean), which are correct from however few documents.

## Alternatives considered

- **Per-group $\alpha$ first.** A strict subset of what the STM supports, with the same
  plumbing to build twice.
- **Newton's method for the MAP.** Fewer iterations, but each builds and solves a
  $K \times K$ system; the exact Hessian is needed only once, at the mode.
- **Warm-starting each document from its previous solution.** Fewer inner iterations,
  but it needs per-document state that breaks the stateless E-step and minibatch
  sampling.
- **A diagonal $\Sigma$.** Not the correlated model; the reference implementation's
  diagonal-shrink option has nothing to act on.
- **A full covariance with max-determinant positive-definite completion** of the
  unobserved cross-group block. Under single-group gating the completion has no
  consumer, costs a serial sweep each M-step, and leaves the variance runaway open.
  The completion utilities remain in `spark_vi.models.topic._linalg` for a future
  multi-group case.
- **An inverse-Wishart prior or diagonal shrinkage on $\Sigma$.** Tried; neither
  conditioned the gated $\Sigma$, and decorrelating triggered the variance runaway.
- **True $K-1$ re-indexing** of $\Gamma$ and $\Sigma$. Same behaviour, with an
  index offset threaded through every consumer.
- **Stratified sampling of rare groups** instead of lazy updates. Needs importance
  weights to stay unbiased.

## Consequences

- **The fitted scale is not the generative scale.** The unit diagonal regularizes
  $\beta$ but discards how far documents actually spread in $\eta$. Per-document
  $\hat\theta$ inferred under the unit prior are over-diffuse: measured on a clinical
  corpus, the median document's $\hat\theta$ on a common topic sat near $1/K$.
  Per-document uses (features, display, uncertainty) should re-infer, or refit, at a
  calibrated scale $c$, with $\Sigma = cR$. `OnlineSTMModel.transform` uses the
  fitted $\Sigma$ as it is.
- **Estimating $c$.** `corpus_eta_scale_gated` (and `_rdd`) estimate one pooled scalar
  with $\beta$ and $R$ frozen: each round runs the Laplace E-step under $\Sigma = cR$,
  accumulates both terms of $\mathrm{Var}(\eta) = \mathrm{Var}_d(E[\eta \mid d]) +
  E_d(\mathrm{Var}[\eta \mid d])$ over the free observed topics (Welford's algorithm,
  with the pairwise combine of Chan, Golub and LeVeque for the distributed case), and
  moves $c$ to the self-consistent value, typically in 5 to 10 rounds. It
  under-corrects slightly, from the Laplace approximation's variance bias.
  `corpus_heldout_scale_sweep_gated` instead picks $c$ by held-out within-document
  predictive likelihood over a grid. `sigma_diagonal_pin=c` refits with
  $\Sigma = cR$.
- **What did not work for the scale.** The per-topic between-document variance of
  $\hat\eta$ under the unit prior came out about 10 times too small; a free per-topic
  diagonal at fit time (`estimate_sigma_diagonal`) let a document-scarce topic's
  variance run away again. (One mechanism of such runaways was the old Hessian repair above,
  which let single documents carry variances near $10^{10}$. Since the repair floors
  at the prior precision, `estimate_sigma_diagonal` is stable on poliblog5k and on
  planted corpora, where it reproduces R's covariance $\Sigma$ and effects. The
  gated clinical fit that motivated the unit diagonal has not been re-measured.) A pooled scalar cannot run away: one topic's noise is
  averaged against all the others. `estimate_global_scale` estimates such a pooled
  scale during the fit, with a capped step per iteration; both options are off by
  default.
- The per-document cost is a few times LDA's CAVI. Dirichlet-family models have no
  Hessian to repair and no translation degeneracy; none of this applies to them.
- Covariates and the formula interface are covered in
  [STM covariates](stm-covariates.md).
