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

**Anchor candidates.** A term seen in only a few documents has a row of $Q$ estimated
from those few documents, nearly pure by chance, so the greedy search takes it for a
hull vertex. Two floors are available (`spectralAnchorFloor` on the MLlib stage):

- **marginal** (the dense path's default): a term may anchor if its marginal is at
  least the mean nonzero marginal, i.e. it is at least as frequent as the average
  term;
- **docFreq** (the scalable path's default): a term may anchor if it appears in at
  least `spectralMinDocFreq` documents (default 5). R's `stm` has no floor
  (`spectral.R`: every term with co-occurrence mass is a candidate; its only
  frequency rule is `maxV`, which keeps the 10,000 most frequent terms), which is
  this rule at 1, and on a vocabulary already pruned to terms in 5 or more documents
  the default.

R does not need a floor in its own examples because their vocabularies are pruned
before `stm` sees them (`prepDocuments`; poliblog5k keeps only terms in 51 or more
documents). The marginal floor stays the dense default, with the evidence in the
comparison with R below (#8).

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
  dominant topic's variance escaped on the scalable path, with the Hessian repair
  since replaced ([STM](stm.md)); under the unit-diagonal $\Sigma$ that cannot
  happen. Not re-measured with the new repair.
- Quality at very large $V$, where `"auto"` routes to the scalable path, has not been
  validated on real data; the threshold may move when it is.
- **Against R's `stm`.** R's spectral init differs in three details: it admits any
  term as an anchor (no frequency floor); it solves each term's convex weights by
  exponentiated gradient on the simplex (`recoverL2`), not NNLS then renormalization;
  and it Bayes-flips with token frequencies, not with $Q$'s row marginals. The floor
  is the one that matters (`benchmarks/stm_r_comparison/results.md`, #8):
  - *poliblog5k* (vocabulary pruned to terms in 51 or more documents): only 669 of
    the 2,632 terms clear the marginal floor, which excludes 15 of R's 20 anchors.
    With the document-frequency floor the dense search picks R's 20 anchors, the init
    is 0.003 from R's, and the fit lands at matched JSD 0.020 from R's against 0.226
    with the marginal floor. Quality is mixed: topic coherence (NPMI, top 10 words)
    0.157 with the marginal floor against 0.141 (R's fit: 0.136); held-out
    log-likelihood per token by document completion $-6.876$ against $-6.866$ (R's:
    $-6.859$).
  - *20 Newsgroups* (11,000 posts, 5,000 terms in 5 or more documents, the newsgroup
    as a covariate): R's anchors are rare, non-topical terms ("mandatory", "winners",
    "pmfq", "prevented"; 8 to 70 documents, median 30). The document-frequency floor
    picks the same 20 and lands at JSD 0.165 from R's fit, the marginal floor at
    0.279, but the marginal floor's topics are the better ones: NPMI 0.300 against
    0.282 (R's: 0.287) and held-out log-likelihood on the test split $-7.253$
    against $-7.291$ (R's: $-7.263$). Raising the document-frequency floor to 20 or
    50 documents moves toward the marginal floor's anchors without reaching its
    quality ($-7.288$, $-7.280$).
  - *The tests' planted corpora:* `gated_ln_corpus` has 95 of its 200 terms used by
    no topic (the planted rows' floor mass), each in about 4 of 2,000 documents. The
    document-frequency floor anchors on them and the init recovers 2 of 14 planted
    topics (R's rule: 0 of 14), against 14 with the marginal floor. Pruned to terms
    in 20 or more documents, as R's users prune, every rule recovers all 14. On
    `synthetic_ehr_corpus` with $K = 40$ for 8 planted topics the document-frequency
    floor's anchors are planted signature terms (in 30 or more documents), not noise,
    but it recovers 0 of 8 at the 0.5 threshold (6 at 0.4) against 7 with the
    marginal floor: surplus anchors split topics; with $K = 12$ for 6 it recovers 6 of
    6, against 5.

  So the planted corpora are not unrealistic about the terms that break R's rule:
  rare terms with noisy rows are what R picks on 20 Newsgroups too, only fewer of
  them, and they are what a vocabulary pruned the way R's examples prune it does
  not have. (They are unlike real text in that their noise terms carry no topic at
  all, which makes them easier to tell apart afterwards, not harder to pick.) Their
  signature terms are not rare (around 1,000 documents each in `gated_ln_corpus`).
  The marginal floor stays the dense default: it gives up R's anchors on a pruned
  vocabulary (poliblog5k: JSD 0.226 against 0.020 from R) for robustness to rare
  terms, and its topics were as good or better on both real corpora by coherence
  and on 20 Newsgroups by held-out likelihood. To reproduce R on a pruned vocabulary,
  set `spectralAnchorFloor="docFreq"` (`spectralMinDocFreq=1` is R's rule). The test corpora are unchanged.
- **The scale it enters at** matters more than these details: the β₀ returned here
  is a distribution, and `OnlineSTM` turns it into pseudo-counts (see the
  [STM](stm.md) stabilizers). At 100 per topic the first E-step reads a far sparser
  set of topics than β₀; at the corpus's tokens / K it reads β₀ nearly as it is.
- Spectral initialization applies to the STM only. The [DAG-gated model](dag-gated.md)
  starts from a random $\lambda$ plus data-driven gate seeds, which replaced a DAG
  variant of the anchor-word init at equal or better quality.
