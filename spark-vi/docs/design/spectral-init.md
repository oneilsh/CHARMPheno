# Spectral initialization

## Context

The [STM](stm.md) started from a random $\lambda$ lands in poor optima: depending on
the initial $\Sigma$ it collapses topics or lets $\Sigma$ grow without bound. A
deterministic, data-driven start for $\beta$ is one of its three stabilizers.
Measured on a clinical corpus under the unit-diagonal $\Sigma$: a random start ended
at an ELBO of $-7.21\times10^{6}$ against $-5.48\times10^{6}$ from the spectral start,
and the foreground blocks lost more than half their mass.

The anchor-word algorithm (Arora, Ge, Halpern, Mimno, Moitra, Sontag, Wu and Zhu,
2013) gives that start. On the normalized same-document term co-occurrence matrix $Q$
($V \times V$): find $K$ anchor terms whose rows span the convex hull of all term
rows, express each term's row as a non-negative combination of the anchor rows to get
$P(\text{topic} \mid \text{term})$, and apply Bayes' rule with the term marginals to
get $\beta$. A dense $Q$ is $8V^2$ bytes on the driver: about 0.8 GB at $V = 10{,}000$
and 80 GB at $V = 100{,}000$.

## Decision

**Block-aware anchors.** The background block's anchors are found on the pooled $Q$;
each group's foreground anchors are found on that group's own $Q$, deflated against
the background anchors already chosen. A rare group's signature is undiluted in its
own documents, so its foreground topic can start on it. A fit without gating is the
all-background case of the same code.

**Two implementations.**
- **Dense** (`spectral_init.py`): the exact algorithm on the full $V \times V$ $Q$.
- **Scalable** (`spectral_init_scalable.py`): random projection. The hull of the term
  rows lies in a $K$-dimensional subspace, so a Johnson-Lindenstrauss projection of
  the rows to $d$ dimensions keeps the distances the greedy anchor search uses. One
  distributed pass accumulates the projected $V \times d$ co-occurrence sketch;
  anchor selection and the per-term non-negative least squares run in projected space.
  Memory is $O(Vd)$, about 1 to 2 GB at $V = 100{,}000$, and nothing is ever
  $V \times V$.

**Projection dimension**: $d = \min(V, \max(K, 1000))$. A fixed 1000 is the value used
by Arora et al. and by the reference anchor-word implementations (ankura,
anchor-topic, mimno/anchor); $O(\log V)$ dimensions suffice, so 1000 leaves a margin
at any practical $V$. In synthetic tests, a planted rare topic was recovered as well
as by the dense path at $d \approx 1000$ with $V = 3{,}000$, and still at $d = 201$.

**Anchor candidates.** The scalable path admits a term as an anchor if it appears in
at least `min_doc_freq` documents (default 5). That excludes terms seen in one or two
documents, whose nearly pure rows are spurious hull vertices, while keeping rare but
specific terms eligible. The dense path keeps its older relative floor (a multiple of
the mean nonzero marginal).

**Routing.** `spectralMethod="auto"` (the default) chooses at fit time: dense below
$V = 10{,}000$ (`SPECTRAL_AUTO_VOCAB_THRESHOLD`), scalable at or above it, with a
warning naming $V$ and the threshold. `"dense"` and `"scalable"` are explicit
overrides. The method that ran and the one requested are both recorded in the
result's metadata. The threshold is a guard on driver memory, not a correctness
boundary.

## Alternatives considered

- **Vocabulary capping**, the `maxV` option of R's `stm`: keep the most frequent terms
  for the initialization. It removes exactly the rare, specific terms that anchor
  topics for small subgroups, which is what gated fits are for. A mean-relative
  frequency floor fails the same way on a heavy-tailed vocabulary: measured, only
  about 13% of terms cleared a floor of 1.0 times the mean.
- **A sparse $Q$.** The frequent terms co-occur broadly, so their rows are dense
  anyway.
- **Dense only, with an explicit opt-in to scalable.** A large-vocabulary fit that
  forgot the option would try to build an 80 GB matrix on the driver and fail;
  the safe default is not to.
- **Projection dimension scaled to $K$** ($d = K + 1$ suffices to preserve the $K$
  extreme points, Damle and Sun 2017). Departs from established practice; not done.

## Consequences

- Fits with $V$ below the threshold run the exact path. Measured on a clinical corpus
  with a smaller vocabulary, the scalable path recovered the same 40 topics as the
  dense one, at NPMI $+0.166$ against $+0.173$. Under a free-variance $\Sigma$ one
  dominant topic's variance escaped on the scalable path; under the unit-diagonal
  $\Sigma$ that cannot happen.
- Quality at very large $V$, where `"auto"` routes to the scalable path, has not been
  validated on real data; the threshold may move when it is.
- **Against R's `stm`.** R's spectral init differs in three details: it admits any
  term as an anchor (no frequency floor); it solves each term's convex weights by
  exponentiated gradient on the simplex (`recoverL2`), not NNLS then renormalization;
  and it Bayes-flips with token frequencies, not with $Q$'s row marginals. On
  poliblog5k ($K = 20$) the two inits land at median matched-topic JSD 0.07 from each
  other, and almost all of it is the dense path's mean-marginal floor: only 669 of the
  2,632 terms clear it, and it excludes 15 of the 20 anchors R picks (each in 51 or
  more documents). With the scalable path's document-frequency floor
  (`spectral_init_beta(min_doc_freq=5)`, opt-in; the default is unchanged) the dense
  search picks R's 20 anchors and the init is 0.003 from R's; the other two details
  account for the rest. The difference is small at the start but decides which
  optimum EM reaches: from R's anchors spark-vi's fit lands within JSD 0.02-0.03 of
  R's fitted topics, from its own at 0.21-0.23
  (`benchmarks/stm_r_comparison/results.md`). Neither floor is right everywhere: on
  the test suite's planted corpora, whose noise words occur in many documents, the
  document-frequency floor lets noise words anchor, and the init recovers 2 of 14
  planted topics (`gated_ln_corpus`) and 0 of 8 (`synthetic_ehr_corpus`) against 14
  and 7 with the marginal floor. So the dense default stays the marginal floor, and
  `min_doc_freq` is there for corpora whose vocabulary was already pruned of noise
  (as R's `prepDocuments` does before `stm` sees it).
- **The scale it enters at** matters more than these details: the β₀ returned here
  is a distribution, and `OnlineSTM` turns it into pseudo-counts (see the
  [STM](stm.md) stabilizers). At 100 per topic the first E-step reads a far sparser
  set of topics than β₀; at the corpus's tokens / K it reads β₀ nearly as it is.
- Spectral initialization applies to the STM only. The [DAG-gated model](dag-gated.md)
  starts from a random $\lambda$ plus data-driven gate seeds, which replaced a DAG
  variant of the anchor-word init at equal or better quality.
