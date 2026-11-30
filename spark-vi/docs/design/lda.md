# Online LDA

## Context

`OnlineLDA` was the framework's first real multi-parameter model: it exercises the
`VIModel` contract end to end, and Spark MLlib's `pyspark.ml.clustering.LDA` (online
optimizer) gives an independent reference to check it against. The online HDP's
concentration machinery was then built on top of it ([HDP](hdp.md)).

## Decision

**Algorithm.** Online LDA by stochastic variational inference (Hoffman, Blei and
Bach, 2010; Hoffman et al., 2013). The per-document CAVI loop uses the Lee and Seung
(2001) form: it carries $\gamma_d$ ($K$) and the normalizer $\phi^{\text{norm}}$ over
the document's distinct terms, never the full $\phi_d$ ($K \times$ distinct terms), so
memory per document is $O(K + n_d)$. This is how MLlib's
`OnlineLDAOptimizer.variationalTopicInference` works, which keeps comparisons fair.

**The $\exp E[\log\beta]$ factor.** With $\phi_{dwk} \propto \exp E[\log\theta_{dk}]
\exp E[\log\beta_{kw}]$, `local_update` accumulates only the document-side factor;
the M-step multiplies the aggregated statistic by $\exp E[\log\beta]$ before the
natural-gradient step $\lambda \leftarrow (1-\rho)\lambda + \rho(\eta + \exp
E[\log\beta] \odot S)$, as MLlib's `submitMiniBatch` does. (An early version omitted
the factor; $\lambda$'s row sums came out an order of magnitude too large and topic
recovery degraded in a way that looked like seed fragility.) `broadcast_params`
ships $\exp E[\log\beta]$, so the digamma over the $(K, V)$ table runs once per
iteration on the driver, not once per partition.

**Defaults follow MLlib**: $\alpha = 1/K$, $\eta = 1/K$, Gamma(100, 1/100)
initialization, at most 100 CAVI iterations, tolerance $10^{-3}$. Divergence in a
head-to-head comparison is then attributable to the algorithm, not to settings. With
`random_seed` set, each document's starting $\gamma$ is drawn from a seed hashed over
its content, so a distributed fit is reproducible regardless of partition order.

**Concentration optimization.**
- **Asymmetric $\alpha$** (length $K$): the Newton step of Blei, Ng and Jordan (2003,
  Appendix A.4.2). The Hessian is diagonal plus rank one, so the matrix inversion
  lemma gives the step in linear time. The per-document $E[\log\theta]$ sums come
  from `local_update` and are rescaled like every other statistic.
- **Symmetric scalar $\eta$**: the scalar Newton step of Hoffman et al. (2010,
  §3.4). Its statistic is computable from $\lambda$ alone.
- Both steps are damped by the same $\rho_t$ as $\lambda$ and floored at $10^{-3}$.
  The helpers live in `spark_vi.inference.concentration_optimization`, shared with
  the HDP and the DAG-gated model.
- The MLlib shim defaults `optimizeDocConcentration=True` and
  `optimizeTopicConcentration=False`, as MLlib does. The engine class defaults both
  to `False`.

**Name.** `OnlineLDA`, the name the source paper uses. MLlib's `OnlineLDAOptimizer`
is a JVM class exposed in Python only as `optimizer="online"`, so the names do not
collide; spark-vi's class is an independent implementation, not a wrapper.

## Alternatives considered

- **Minka's fixed-point iteration for $\alpha$.** Also correct; the Newton step
  matches MLlib, which makes cross-checking mechanical.
- **Asymmetric, per-term $\eta$.** MLlib does not offer it and SVI is least stable on
  $\eta$; not built.
- **A separate step size for the concentrations.** The natural-gradient view gives
  one shared $\rho_t$, and no instability called for another.

## Consequences

- Agreement with MLlib is checked by prevalence-aligned topic similarity (mean
  diagonal Jensen-Shannon divergence after sorting both fits' topics by prevalence),
  not by numerical equality: random streams, convergence cutoffs and precision differ.
  With matched settings the divergence is about 0.01 nats, so a factor-of-N error on
  either side stands out.
- Recovery of the true $\alpha$ is not testable at small synthetic scale (SVI's
  topic-collapse behaviour dominates at a few thousand documents). The $\alpha$ path
  is pinned by unit tests of the helpers on idealized inputs and by an ELBO trend test.
- A full-batch fit applies the Newton steps undamped ($\rho = 1$,
  [minibatch sampling](minibatch-sampling.md)).
