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
covariate-dependent $\beta$, SAGE-style) are not supported; see below. `OnlineSTM` is a sibling
of `OnlineLDA`, not a superset: an intercept-only STM still pays the per-document
optimization, so LDA remains the model for covariate-free fits.

**Per-document inference: two-step Laplace.** The softmax makes the document update
non-conjugate.
1. L-BFGS with an analytic gradient finds the MAP $\hat\eta_d$, cold-started at
   $\eta_d = 0$ on every outer iteration, so `local_update` stays stateless and any
   document can be sampled into any minibatch. R's `stm` runs BFGS warm-started from
   the document's previous solution, at most 500 iterations, relative tolerance
   $\approx 1.5\times10^{-8}$. spark-vi uses the same cap (500; it was 50 before
   0.2.0) and SciPy's L-BFGS-B, which stops on a relative reduction of
   $\approx 2.2\times10^{-9}$ or a projected gradient below `lbfgs_tol` = $10^{-4}$.
   At a fitted poliblog5k model the documents take a median 16 iterations (at most
   35), and a gradient tolerance of $10^{-8}$ changes nothing (same iteration counts,
   $\theta$ within $9\times10^{-6}$): the relative-reduction test is the one that
   stops. The warm start is not matched: it needs each document's last solution, which
   a stateless, sampled E-step does not keep (a minibatch revisits a document after
   about $1/\text{subsamplingRate}$ steps, from different globals). Cold starts cost
   iterations, not accuracy: a fit with a 500-iteration cap and gradient tolerance
   $10^{-6}$ is identical to the default one
   (`benchmarks/stm_r_comparison/results.md`, #9).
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
- $\Gamma$: per topic, R's Bayesian linear regression of the documents' modes
  $\hat\eta_{\cdot k}$ on the covariates (`gamma_prior="pooled"`, the default;
  `vb.variational.reg` in R's `STMmu.R`): a mean-field variational posterior over the
  coefficients, the noise precision and one precision shared by the coefficients,
  with half-Cauchy hyperpriors, the first column (the intercept) unpenalized. The
  shared precision is learned from how large the coefficients are, so weakly
  identified columns (a spline basis, a many-level factor) are shrunk as much as the
  data allow. It needs only $X^\top X$, $X^\top \hat\eta_{\cdot k}$,
  $\hat\eta_{\cdot k}^\top\hat\eta_{\cdot k}$ and the document count, aggregated in
  the E-step, so it is R's update exactly in full batch, and in minibatch it runs on
  the corpus-scaled statistics. Then $\Gamma \leftarrow (1-\rho)\Gamma +
  \rho\hat\Gamma$. `gamma_prior="ridge"` is least squares with `sigma_ridge` added to
  $X^\top X$ (the update before 0.2.0). On poliblog5k (12 design columns, 5,000
  documents) the two give the same fit to three decimals.
- $\Sigma$: see below, blended the same way.

$\Gamma$ and $\Sigma$ are hyperparameters of the prior, not natural parameters of a
variational distribution, so the blend is a stochastic approximation of the M-step
(online EM; Cappé and Moulines, 2009), the same position the learned $\alpha$ has in
[LDA](lda.md). Minibatch STM converges to a neighbourhood of the full-batch optimum.

**Topics: a Dirichlet $q(\beta)$, not a point estimate.** R's `stm` keeps $\beta$ as a
point estimate throughout and its E-step reads $\log\beta$; spark-vi keeps the
variational Dirichlet $q(\beta_k) = \mathrm{Dir}(\lambda_k)$, $\lambda = \eta +$
expected counts with a symmetric prior $\eta = 1/K$, and its E-step reads
$E[\log\beta_{kw}] = \psi(\lambda_{kw}) - \psi(\sum_w \lambda_{kw})$.

R's choice follows from its content model. With content covariates (SAGE; Eisenstein,
Ahmed and Xing, 2011) a topic's word distribution is log-linear in the covariates,
$\beta_{k,a,w} \propto \exp(m_w + \kappa^{(t)}_{kw} + \kappa^{(c)}_{aw} +
\kappa^{(i)}_{akw})$, with sparsity-inducing priors on the $\kappa$ deviations. There
is no conjugate Dirichlet for that form, so R fits the $\kappa$ as point estimates
(a penalized multinomial regression per M-step, `mnreg` in `STMmnreg.R`), and $\beta$
is a point estimate throughout the package. Without content covariates the same code
path reduces to the normalized expected counts, $\beta_k \propto$ the topic's expected
word counts (`opt.beta` in `STMoptbeta.R`), which is the maximum-likelihood M-step.

spark-vi keeps the Dirichlet, for three reasons:

- it carries topic uncertainty and smoothing into the E-step: a word a topic has
  generated a handful of times is read with the uncertainty of a handful of counts,
  not as a precise probability, and no word is ever read as impossible;
- it is the standard choice when there is no SAGE content model (Blei, Ng and Jordan,
  2003; the online-LDA and SVI papers this package follows, Hoffman et al. 2010,
  2013), and its natural-gradient step is what the stochastic update of $\lambda$ is;
- it is consistent with the package's other topic models (LDA, HDP, DAG-gated LDA),
  which share the same $\beta$ machinery.

In practice the two behave almost the same once the spectral start is at the corpus
scale (#3), because then $\lambda_{kw}$ holds tens of thousands of pseudo-counts per
topic and $\psi(\lambda_{kw}) \approx \log\lambda_{kw}$ except for words with under
about one expected count. Measured on poliblog5k (PR #6,
`benchmarks/stm_r_comparison/results.md`): started from R's final topics, spark-vi stays
at R's solution (matched JSD 0.008, effect slope 0.97), so R's fit is a fixed point of
spark-vi's updates; from the spectral start, reading the topics as a point estimate
instead moves the fit from JSD 0.233 to R to 0.201 under the free covariance, against
0.43 to 0.20 at the old 100-pseudo-count start, where the digamma read most of each
topic as near-impossible. The difference that remains is of the same kind: the
Dirichlet's E-step discounts a topic's rare words a little more than the point
estimate does, so the longer a full-batch fit runs the sharper its topics get. Run to a
tolerance of $10^{-5}$ (R's `emtol`) instead of $10^{-4}$, it takes 81 iterations
instead of 26 and its median topic entropy falls from 8.66 to 8.32 bits (R: 9.00),
moving from JSD 0.226 to R to 0.305 (#9).

**Content covariates (SAGE) are not supported.** R's `stm` also lets a covariate
change the topics themselves (`content = ~ x`): each topic's word distribution
becomes $\beta_{k,a} \propto \exp(m + \kappa^{(t)}_k + \kappa^{(c)}_a +
\kappa^{(i)}_{ak})$ for covariate level $a$ (SAGE; Eisenstein, Ahmed and Xing, 2011),
fitted with sparsity-inducing priors on the $\kappa$ deviations. spark-vi implements
prevalence covariates only, for three reasons:

- **No conjugate update.** SAGE's $\beta$ is log-linear in the $\kappa$, so there is no
  Dirichlet posterior for it and no natural-gradient step: R fits the $\kappa$ by a
  penalized multinomial (Poisson) regression over the whole vocabulary at every
  M-step, a point estimate. spark-vi's topics are a variational Dirichlet updated by a
  natural-gradient step (the Dirichlet-vs-point-estimate note above), the update the
  stochastic and distributed engines are built on.
- **Scale.** The regression has $V \times (K + A + KA)$ coefficients for $A$ levels,
  refitted at every M-step along an L1 penalty path with an information criterion
  choosing the penalty (`glmnet` in R). At the vocabulary sizes spark-vi targets
  (tens of thousands of terms, hundreds of topics) that would dominate a fit, and
  neither engine distributes such a regression.
- **State.** The E-step needs each document's level-specific $\beta$, and the
  sufficient statistics split by level; the minibatch blend would have to apply to the
  $\kappa$, which have no natural-parameter form.

A content effect can be approximated by fitting a model per level and matching the
topics; a prevalence covariate changes how much each level uses each topic, not the
topics.

**Convergence.** A full-batch fit stops when the relative change of the ELBO falls
below $10^{-4}$ (`VIConfig.convergence_tol`); a minibatch fit runs `maxIter` steps. R
stops when the relative change of its bound falls below $10^{-5}$ (`emtol`). The
bounds differ (spark-vi's includes the Dirichlet $q(\beta)$'s KL and reads
$E[\log\beta]$), and so do the paths: on poliblog5k R stops after 20 iterations,
spark-vi after 26 at $10^{-4}$ and after 81 at $10^{-5}$, by which point its topics have
sharpened further (median entropy 8.32 bits against 8.66; R: 9.00) and it sits farther
from R (JSD 0.305 against 0.226). The extra sharpening comes from reading the topics
through the Dirichlet $q(\beta)$ (above): read as a point estimate, as R reads them, a
run that long stays at 8.56 bits and JSD 0.235 (PR #6). R's tolerance is therefore not adopted;
the default stays $10^{-4}$.

**Stabilizers.** Random initialization of the STM is fragile: depending on the initial
$\Sigma$ it either collapses topics or lets $\Sigma$ grow without bound. Two
measures address this, both necessary, and a third is available for gated fits:

1. **Reference topic** (`reference_topic=True`, the default). The softmax is
   invariant to adding a constant to every $\eta_{dk}$, so the likelihood leaves the
   level of $\eta$ free and only the prior pins it. One topic has $\eta \equiv 0$
   and the other $K-1$ are optimized relative to it, as in the published CTM and STM.
   It is the last background topic (`reference_index` picks another background
   topic): without gating, topic $K-1$, the spectral initialization's last anchor,
   as R pins its topic $K$, the last anchor of its own. (Before 0.2.0 it was topic 0,
   the first anchor; a model saved then records no index and keeps topic 0.) A
   background topic is allowed in every document. The reduced gradient and Hessian
   are the free-by-free sub-blocks of the full ones. $\Gamma$ and $\Sigma$ keep full
   shape; the reference is dropped from the prior-side statistics, so its $\Gamma$
   column solves to 0. Without gating and with a free covariance the model does not
   depend on which topic is the reference (a linear change of coordinates of a
   Gaussian), but the fit's path does a little: on poliblog5k, JSD to R 0.226 with
   the last anchor, 0.229 with the first. $\Sigma$'s entries are variances of
   $\eta_k$ relative to the reference, so they are only comparable between fits
   with the same reference.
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
3. **A unit-diagonal correlation $\Sigma$** (`estimate_sigma_diagonal=False`), below.
   It was the default before 0.2.0.

**$\Sigma$ is a free covariance by default**, as in R's `stm`. $\Sigma$ is full, so the
model carries topic correlations (Blei and Lafferty, 2007). The M-step target is

$$\hat\Sigma_{ij} = \frac{S_{ij}}{N_{ij}}, \qquad S = \sum_d \left[(\hat\eta_d - \Gamma^\top x_d)(\hat\eta_d - \Gamma^\top x_d)^\top + \nu_d\right],$$

the residual scatter of the documents' modes plus their Laplace covariances, over the
$N_{ij}$ documents where both topics are free; without gating $N_{ij} = D$ and this is
R's `opt.sigma` at its default `sigma.prior = 0` (no shrinkage toward the diagonal).
Under gating the target is the factored maximum-likelihood estimate (Gating, below),
which reduces to this one without groups. R's $\Sigma$ on poliblog5k is a fixed point of
this M-step to 0.3% (`benchmarks/stm_r_comparison/results.md`).

$\Sigma$ starts at R's $20 I$ under the free covariance (`sigma_init` unset), so the
first E-step runs under R's weak starting prior; under the correlation-based models it
starts at $I$ (their diagonal is 1, or $c$, from the first M-step on). In full batch
the first M-step replaces the start, as in R; under minibatch SVI the start is blended
out over the first tens of steps ($\rho_t \approx 0.13$ falling to $0.05$ at the
example's settings), so it weighs for longer than in R. Measured on poliblog5k (#9):
full batch, JSD to R 0.226 from $20 I$ and 0.224 from $I$, $\Sigma$'s diagonal median
4.45 against 3.41 (R: 6.5); SVI, 0.210 against 0.222.

The free covariance became the default once the Hessian repair above was fixed: the
variance runaway that had motivated the unit diagonal (below) was, at least on
poliblog5k, a single document's repaired $\nu_d$ near $10^{10}$, not the free
variance itself. With the repair it is stable, and it is what recovers covariate
effects whose true scale is not 1: on a planted corpus whose true $\Sigma$ has
diagonal 4, the unit diagonal recovers the effects at slope 0.61 against the truth,
the free covariance at 0.97, as R does. On poliblog5k the two give nearly the same
topics (matched JSD to R 0.185 against 0.187).

**The unit-diagonal correlation (`estimate_sigma_diagonal=False`).** After each M-step
$\Sigma_{ii} = 1$ exactly. The per-topic sample variance is used only to standardize
the off-diagonals:

$$R_{ij} = \operatorname{clip}\!\left(\frac{S_{ij}/N_{ij}}{\sqrt{(S_{ii}/N_{ii})(S_{jj}/N_{jj})}},\ -1,\ 1\right)$$

on pairs with support $N_{ij} \ge$ `min_pair_support`, where $S$ is the residual
scatter of $\hat\eta_d - \Gamma^\top x_d$ plus the Laplace covariances; unsupported
pairs keep their current value. It was introduced, and was the default until 0.2.0,
because a free per-topic variance let a weakly identified topic run away: saturation of the softmax removed the likelihood's restoring force,
the residual grew, the variance grew, the prior loosened, and so on. Measured on a
clinical corpus, one topic's variance reached $2.7\times10^{5}$ by iteration 28 and
the ELBO diverged; with the diagonal pinned the same fit converged. That fit ran
under the old Hessian repair. Re-measured with the prior-floored repair and the
corpus-scale start, on a gated clinical corpus of about 240,000 documents ($K = 110$:
80 background topics and two foreground blocks of 15, Σ started at I, minibatch SVI
with τ₀ = 256, κ = 0.7), the free covariance converges, and gated fits now take it
by default:

- The largest variance rose for the first few hundred iterations (1.1, 4.7, 6.8, 10.5,
  14.6 at iterations 1, 50, 100, 200, 300), overshot slightly and came back (26.1 at
  400, 19.5 at 600). Each iteration's M-step target, recovered from the saved Σ trace
  ($\hat\Sigma_t = \Sigma_{t-1} + (\Sigma_t - \Sigma_{t-1})/\rho_t$), was flat for all six
  largest variances over iterations 500-600 (12-19, every slope within 2 standard
  errors), with Σ at 0.90-1.07 of its target. The rise was Σ following topics that were
  still sharpening, at the pace the step size allows, not a variance feeding on itself.
- The background's median variance settled near 2.2 (growing 0.08 per 100 iterations
  over 500-600); the foreground blocks' medians near 6-7, their largest 13-20, all on
  sharp topics (top word 24-87% of the topic), not diffuse ones.
- The ELBO was 5.3% better than the unit diagonal's at 600 iterations, and still
  improving where the unit diagonal's had stalled; no topic emptied, and the
  foreground blocks kept their mass. Documents are sharper (median effective number of
  topics 5.8 against 12.6 at 300 iterations), which is the free scale the unit diagonal
  discards (Consequences).
- Each iteration took 2.6 times as long (29.8 s against 11.5 s): with larger variances
  the per-document mode search takes more steps.

A gated fit starts its free covariance at Σ = I, the start measured here, rather than
R's 20·I. The unit diagonal remains available (`estimate_sigma_diagonal=False`). On the tests'
planted gated corpora the two recover the same topics on the logistic-normal corpus (14
of 14, the 8% minority group included; the free covariance's largest variance settles
near 1.6 against a true 1), and the unit diagonal recovers slightly more on the small
corpus with overlapping vocabularies (6-7 of 8 per seed, against 5-6). It is
not R's model, and it discards the scale of $\eta$ (Consequences). The clip is needed
because $S_{ij}/N_{ij}$ averages over the documents where both topics are active while
each variance averages over its own, larger set, so the ratio can exceed 1 (measured:
up to about 22% of observed pairs).

**Gating.** An optional `TopicBlockPartition` gives each group of documents its own
foreground block of topics beside a shared background block. A document's allowed set
is the background plus its group's block; $\eta$ is optimized only over that set, and
other topics get $\theta = 0$ and no statistics. The prior is the marginal
$\Sigma_{AA}$ over the allowed set $A$, so every $\Sigma_{AA}$ must be positive
definite.

**The gated $\Sigma$ M-step (`gated_sigma="factored"`, the default).** Every document
observes $\eta$ on the background $B$ (the reference topic aside), and a group's
documents also on its block $F_g$: a monotone missing-data pattern, whose Gaussian
likelihood factors into parts with disjoint parameters (Anderson, 1957; Little and
Rubin, 2019, §7.2):

$$L = \prod_{\text{all } d} \mathcal{N}(\eta_{dB};\,0,\,\Sigma_{BB}) \prod_g \prod_{d \in g} \mathcal{N}(\eta_{dF_g};\,W_g\,\eta_{dB},\,\Psi_g).$$

Each part is maximized on its own, from the residual scatter $S$ (all documents) and
each group's background scatter $S^g_{BB}$ (its $n_g$ documents only):

$$\Sigma_{BB} = \frac{S_{BB}}{D},\quad W_g = S_{F_gB}\,(S^g_{BB})^{-1},\quad \Psi_g = \frac{S_{F_gF_g} - W_g S_{BF_g}}{n_g},$$

and $\Sigma$ is reassembled as $\Sigma_{F_gB} = W_g\Sigma_{BB}$,
$\Sigma_{F_gF_g} = \Psi_g + W_g\Sigma_{BB}W_g^\top$. The blocks no document observes
are set to $\Sigma_{F_gF_h} = W_g\Sigma_{BB}W_h^\top$: different groups' foreground
topics are conditionally independent given the background. The result is the
covariance of one Gaussian, so $\Sigma$ is positive definite as a whole and on every
allowed set, and the $\rho$-blend of two such matrices is too. Under the unit diagonal
it is standardized to a correlation. Without groups it is $S/D$, R's `opt.sigma`. The
extra statistic is $S^g_{BB}$, $G\,|B|^2$ numbers (with one label per document, the
$F_gB$ and $F_gF_g$ blocks of $S$ already come from group $g$ alone); a group with
fewer than `min_pair_support` documents in the batch keeps its $(W_g, \Psi_g)$,
recomposed with the new $\Sigma_{BB}$. A document in several groups enters the
background and each of its groups' regressions; its cross-foreground product is not
used, so cross-group correlations come from the background alone.

`gated_sigma="pairwise"`, the method before 0.2.0, instead takes each entry from the
documents that share its pair ($S_{ij}/N_{ij}$, standardized through the clipped
correlation and rescaled by the per-topic standard deviations), keeping unsupported
pairs at their current value. Those entries are moments of different subsets of
documents, which need not form a covariance: on the gated clinical fits above
$\Sigma_{AA}$ ended with a smallest eigenvalue near $-1.8$, under the free covariance
and the unit diagonal alike, and the E-step's eigenvalue-floor repair of the prior
then stood in for a prior the model did not have (#19). On planted gated corpora (6
groups of 4-40% of the documents; 3 groups over 24 background topics), the per-pair
estimate went indefinite during 5 of 8 fits; the factored one kept every
$\Sigma_{AA}$'s smallest eigenvalue between 0.23 and 0.35, recovered the same planted
topics (all of them, the smallest group included), and gave an ELBO higher in all 8
(by 0.005-0.05%) and a $\Sigma_{AA}$ error against the truth equal or lower, at the
same cost per iteration. A per-batch maximum-likelihood regression on $|B|$ background
topics is noisy when a group has few documents in a batch (fewer than $|B|$ leaves
$S^g_{BB}$ held up only by the documents' Laplace covariances); the $\rho$-blend
averages it over batches.

The group variable must not appear in the prevalence formula: within a
foreground block it is constant, and the regression would be rank-deficient.

**Lazy block updates.** A block (the background, or a group's foreground) with no
documents in the minibatch is left unchanged: its $\Gamma$ columns skip the blend,
and its $\Sigma$ entries keep their value (per-pair) or the group's regression on the
background (factored). Without this, minibatches that miss a rare group pull its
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
- **A diagonal $\Sigma$.** Not the correlated model.
- **R's `sigma.prior` shrinkage toward the diagonal.** R's default is no shrinkage
  (0), which is what the default here matches; not exposed.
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

- **Under the unit diagonal, the fitted scale is not the generative scale.** (The
  default free covariance estimates the scale; this and the next two items concern
  the correlation-based options.) The unit diagonal regularizes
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
  planted corpora, where it reproduces R's covariance $\Sigma$ and effects, and it is
  the default. On the gated clinical fit that motivated the unit diagonal it converges
  too, above.) A pooled scalar cannot run away: one topic's noise is
  averaged against all the others. `estimate_global_scale` estimates such a pooled
  scale during the fit, with a capped step per iteration. Asking for it, or for a
  `sigma_diagonal_pin` other than 1, replaces the default free covariance.
- The per-document cost is a few times LDA's CAVI. Dirichlet-family models have no
  Hessian to repair and no translation degeneracy; none of this applies to them.
- Covariates and the formula interface are covered in
  [STM covariates](stm-covariates.md).
