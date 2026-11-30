# Online HDP

## Context

`OnlineHDP` ports the online variational HDP of Wang, Paisley and Blei (2011) to the
`VIModel` contract. Its appeal over LDA is the corpus-level stick, which lets the data
decide how many topics are used. The paper, the authors' reference code and the
existing Scala port to Spark leave several choices open or make them without
derivation; this note records which were taken.

## Decision

**Naming.** $T$ is the corpus-level truncation (the most topics the model can use)
and $K$ the per-document truncation. This follows the reference code, not the paper,
which uses the opposite letters. In the MLlib shim, `k` is $T$ and `docTruncation` is
$K$ ([MLlib stages](mllib-stages.md)).

**Departures from the reference code.**
- **No lazy sparse-vocabulary update.** The reference amortizes the $(1-\rho)$
  shrinkage over the terms a minibatch touches, with per-term timestamps. For
  vocabularies of a few thousand to ten thousand terms, a full-$V$ digamma per
  iteration is cheap, and skipping the lazy update keeps the distributed E-step simple.
- **No reordering of topics during the fit.** The reference re-sorts topics by usage
  after every M-step; that breaks stable topic indices and is not part of the
  algorithm. Sorting is a post-fit concern.
- **Initialization.** $\lambda \sim$ Gamma(100, 1/100), as in [LDA](lda.md), instead of
  the reference's undocumented scaled Gamma(1, 1). The corpus sticks start at the prior
  mean, $u = 1$, $v = \gamma$, instead of the reference's $v = (T-1, \dots, 1)$, which
  biases mass toward low topic indices.
- **Token-weighted ELBO.** The per-document $z$ entropy and cross-entropy terms sum
  over tokens, so the per-type responsibilities are weighted by counts. The reference
  code (and the Scala port) omits the weight; then the $(a, b)$ update maximizes a
  different objective from the reported ELBO, and the fit drifts after convergence. A
  per-iteration monotonicity test of the document ELBO caught it.
- **Kept: the warm-up.** For the first three CAVI iterations of each document, the
  reference drops the prior terms ($E[\log\beta]$, $E[\log\pi]$) from the updates. This
  is undocumented in the paper but present in both the reference and the Scala port;
  it is kept (`warmup=3`), and early stopping waits until it has passed.

**`transform` runs the full HDP document CAVI** under fixed globals, not the
reference's collapse of the trained HDP into an LDA with an $\alpha$ derived from the
sticks. The collapse loses the per-document stick structure, so it would not give the
model's actual posterior.

**Concentrations.** $\gamma$ (corpus stick) and $\alpha$ (document stick) are scalar
concentrations of Beta(1, β) priors on stick fractions. The β-dependent part of the
ELBO for $N$ independent Beta(1, β) factors is
$L(\beta) = N\log\beta + (\beta - 1)S$ with $S = \sum E_q[\log(1 - W)] < 0$, so
$L'(\beta) = N/\beta + S$ and the maximizer is $\beta^* = -N/S$, unique since
$L'' = -N/\beta^2 < 0$. This closed form is exact in one step (as for the
concentration of a Dirichlet-process mixture, Blei and Jordan 2006):
- $\gamma$: $N = T-1$, $S = \sum_t [\psi(v_t) - \psi(u_t + v_t)]$;
- $\alpha$: $N = D(K-1)$, $S$ summed over the documents' stick posteriors, rescaled
  from the minibatch.

The update is damped, $\beta \leftarrow (1-\rho)\beta + \rho\beta^*$, and floored at
$10^{-3}$. $\eta$ is a symmetric Dirichlet on the topic-term distributions, whose
log-normalizer has no closed-form maximizer, so it takes the scalar Newton step LDA
uses. Defaults: $\gamma$ and $\alpha$ optimized, $\eta$ fixed. All three live in
`global_params`, so the executors see the current values and the fitted values are
read from the result.

## Alternatives considered

- **Newton steps for $\gamma$ and $\alpha$.** Equivalent in one step, with a Hessian
  to maintain for nothing.
- **Holding $\gamma$ and $\alpha$ fixed**, as the paper's experiments do. Then the
  model behaves like a heavier LDA; learning $\gamma$ is what lets it choose the
  number of topics.
- **The LDA collapse for `transform`.** Cheaper, but not the model's posterior.

## Consequences

- With the defaults, the fitted $\gamma$ and $\alpha$ reflect the data, not the
  values passed in.
- The Model exposes `corpusStickWeights()` ($E[\beta_t]$ under the variational
  posterior) and `activeTopicCount(mass_threshold=0.95)`, the fewest topics whose
  expected stick weights sum to the threshold; this count does not depend on $T$ once
  $T$ exceeds the topics in use. `iteration_summary` reports the same quantity during
  the fit.
- Coherence evaluation of an HDP should score only the used topics
  ([coherence](coherence.md)).
