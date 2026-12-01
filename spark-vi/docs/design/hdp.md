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
  the reference's Gamma(1, 1) $\cdot D \cdot 100/(TV) - \eta$ (about 100 pseudo-tokens
  per document, spread over the topics). The corpus sticks start at the prior,
  $u = 1$, $v = \gamma$, whose $E[\beta_t]$ decays geometrically in $t$; the reference's
  $v = (T-1, \dots, 1)$ makes $E[\beta_t] = 1/T$ for every $t$ (an earlier version of
  this note had that the wrong way round). On 20 Newsgroups neither choice changes
  whether the fit collapses (below).
- **$\lambda$ holds $\eta$.** The update is $\lambda \leftarrow (1-\rho)\lambda +
  \rho(\eta + \text{stats})$ and the ELBO's topic term is
  $\mathrm{KL}[\mathrm{Dir}(\lambda) \,\|\, \mathrm{Dir}(\eta)]$, so the E-step reads
  $E[\log\phi_{tw}] = \psi(\lambda_{tw}) - \psi(\sum_w \lambda_{tw})$. The reference
  keeps $\lambda$ without $\eta$ and adds it in the E-step. Until 2026-12 this module
  mixed the two and counted $\eta$ twice; fixing it changes fitted values slightly
  (most visibly the unused topics, which now relax to $\mathrm{Dir}(\eta)$ rather than
  $\mathrm{Dir}(2\eta)$).
- **No exit during the warm-up (default).** See the next item and
  "Topic collapse" below.
- **Token-weighted ELBO.** The per-document $z$ entropy and cross-entropy terms sum
  over tokens, so the per-type responsibilities are weighted by counts. The reference
  code (and the Scala port) omits the weight; then the $(a, b)$ update maximizes a
  different objective from the reported ELBO, and the fit drifts after convergence. A
  per-iteration monotonicity test of the document ELBO caught it.
- **Kept: the warm-up.** For the first three CAVI iterations of each document, the
  reference drops the prior terms ($E[\log\beta]$, $E[\log\pi]$) from the updates. This
  is undocumented in the paper but present in both the reference and the Scala port;
  it is kept (`warmup=3`), and early stopping waits until it has passed. The reference
  does not wait, and that turns out to matter: see "Topic collapse".

**Topic collapse, and `cavi_warmup_exit`.** On 20 Newsgroups the default fit puts
nearly all usage on two or three broad topics and leaves the rest untrained. The
comparison with the reference (`benchmarks/hdp_reference_comparison/`) found:

- spark-vi's document CAVI is the reference's, update for update: from the same
  globals, run for the same number of sweeps, the two agree to machine precision.
- The departures above (initialization, sticks, η, reordering, the sampler) do not
  explain the collapse. Switched into spark-vi, one at a time or together, they leave
  it collapsed; switched into the reference, the λ initialization and the double η
  make it concentrate more, but not collapse on every seed.
- What does is when the CAVI stops. From the uniform start $\phi = 1/K$ every document
  atom sees the same words, and the prior-free warm-up sweeps keep them identical: a
  fixed point after one sweep. The reference's convergence test fires there for about
  90% of documents, so their stick terms never enter and every atom holds
  $\mathrm{softmax}_t\big(\tfrac1K \sum_w n_w E[\log\phi_{tw}]\big)$, a soft,
  $1/K$-tempered assignment. Putting spark-vi's CAVI into gensim's `HdpModel`
  reproduces the collapse (3 of 3 seeds); stopping spark-vi's CAVI after the warm-up
  reproduces the reference's spread.
- The paper's objective does not prefer the reference's fits. Scored by the same
  full-CAVI ELBO, spark-vi's collapsed fits, the reference's fits and the
  warm-up-exit fits fall within 0.15 nats per token of each other on 2,000 posts, in
  no consistent order, and on the full training split the collapsed fit scores 0.8
  nats per token above the reference's; on planted LDA data the collapsed fit scores above a fit started at the
  planted topics. With the paper's E-step, each document's words gather in one atom,
  and the objective is content with a few broad topics.

So the collapse is the paper's algorithm and objective at work, not a porting error,
and the reference's spread comes from a stopping rule the paper does not describe.
`cavi_warmup_exit=True` reproduces that rule (default False, the paper's CAVI). It
keeps topics in use and, on planted data, recovers topics the default blends; but the
stick priors then do not act in the E-step, so the sticks prune little and $T$ matters
more.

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
