# Results: why OnlineHDP collapses, and what the reference does instead

Run 2026-12-01, gensim 4.4.0 (a port of blei-lab/online-hdp `onlinehdp.py`, read
alongside the original), on the setup in [`README.md`](README.md). "n95" is the fewest
topics holding 95% of the documents' mean topic proportions (measured with spark-vi's
full document CAVI); "top" is the two largest of those proportions.

## Summary

1. **spark-vi's document CAVI is the reference's.** From identical globals and run for
   the same number of sweeps, the two give the same responsibilities to machine
   precision (`doc_check.py`: max difference 0.000 at 100 sweeps).
2. **The documented departures do not explain the collapse.** Switched one at a time
   or all together, the reference's choices leave spark-vi at 1-2 topics. In the other
   direction spark-vi's λ init and double η make the reference concentrate more (n95
   3-5 instead of 6-11; all five choices together 2 and 4), but only the stop rule
   turns it into spark-vi on every seed.
3. **The cause is when the document CAVI stops.** The reference's convergence test
   fires during the 3-sweep warm-up for about 90% of documents (`ref_sweeps.py`). From
   the uniform start φ = 1/K every atom sees the same words, the prior-free sweeps keep
   the atoms identical, and the likelihood stops moving after one sweep. Those
   documents never see the stick terms; each holds one soft, 1/K-tempered distribution
   over topics. spark-vi deliberately waits for the warm-up to end. Swapping only this
   rule moves each implementation to the other's behaviour (table 3).
4. **The reference also concentrates, less.** On these 2,000 posts it puts 0.5-0.6 of
   the usage on one broad topic and 0.2-0.3 on a second, with 6-11 topics for 95%.
5. **The paper's objective does not prefer the reference's spread.** Scored by one
   full-CAVI ELBO, the collapsed fits, the reference's and the warm-up-exit fits lie
   within 0.15 nats per token on 2,000 posts, in no consistent order (table 4); on the
   full training split the collapsed fit scores 0.8 nats per token above the
   reference's (table 6). On planted LDA data the collapsed fit scores higher than a
   fit started at the planted topics (table 5). The collapse is the paper's algorithm and objective at work, not a
   porting error.
6. **One real defect, fixed:** spark-vi counted η twice (its λ update adds η, and its
   E-step added η again). Small effect on usage; large on the ELBO of unused topics.

## 1. The departures, side by side

| step | reference (`onlinehdp.py`, gensim) | spark-vi before this work | documented? | can it cause the collapse? |
|---|---|---|---|---|
| λ init | Gamma(1,1)·D·100/(T·V) − η: ~100 pseudo-tokens per document, CV 1 | Gamma(100, 1/100): ~1 per entry, CV 0.1 | yes | no (table 2): in the reference it lowers n95 from 6-11 to 3-5, never to 2 |
| corpus sticks at start | u = 1, v = (T−1, …, 1): E[β_t] = 1/T, flat | u = 1, v = γ: E[β_t] = 2^-(t+1) | yes, but the note had the bias backwards (fixed) | no: either way the sticks are a function of the statistics after step 1 |
| warm-up | 3 sweeps without E[log β], E[log π] | same | yes | no |
| CAVI stop | stops when the relative change of an uncounted likelihood is in [0, 10⁻⁴], tested from sweep 2 | relative change of the count-weighted ELBO < 10⁻⁴, tested only after the warm-up | yes ("early stopping waits until it has passed"), consequence not | **yes** (table 3) |
| z-term weighting | per unique word (paper: per token) | per token | yes | no (it only changes when the test fires) |
| statistics | var_phi sums; var_phi.T · (φ·n); scaled D/|batch| | same | n/a | no |
| corpus-stick update | smooth var_phi_ss, then u = 1 + ss, v = γ + tail sums | smooth (u, v) directly: the same map when started at (1, γ) | n/a | no |
| λ update | (1−ρ)λ + ρ·D/|B|·ss; λ excludes η; E-step ψ(η+λ) − ψ(Vη+Σλ) | (1−ρ)λ + ρ(η + D/|B|·ss) **and** E-step ψ(η+λ): η twice | no: a defect | no (table 2), but fixed |
| lazy λ shrink | per-word timestamps | full V every step | yes | no (arithmetically the same) |
| topic reordering | sort by λ row sum each step | none | yes | no (table 2) |
| step size | ρ = (τ+1+t)^-κ | ρ = (τ0+1+t)^-κ, t from 0 | n/a | same |
| defaults | `run_online_hdp.py`: T=300, K=20, α=γ=1, η=0.01, κ=0.5, τ=1, batch 100; gensim: T=150, K=15, κ=1, τ=64, chunks 256 | T, K required; α=γ=1, η=0.01, α and γ learned (the MLlib stage: learningOffset 1024, learningDecay 0.51) | n/a | no: this comparison held all of them equal |
| sampler | fixed sweep through the corpus | random minibatch each step | n/a | no (table 2) |
| transform | collapse to LDA with α from the sticks | full HDP document CAVI | yes | - |

The reference's own inference (`hdp_to_lda`) spreads usage further: 17-22 topics for
95% on the same fits, versus 6-11 through the full CAVI.

## 2. Toggling the departures (2,000 posts, before the η fix)

The reference with spark-vi's choices (`gensim_toggles.py`), seeds 0 / 1 / 2:

| variant | n95 | top two |
|---|---|---|
| reference as shipped | 9 / 6 / 11 | .61 .21 · .59 .24 · .51 .29 |
| + spark-vi's sticks | 7 / 6 / 10 | .58 .25 · .60 .20 · .51 .31 |
| + spark-vi's λ init | 3 / 5 / 4 | .44 .30 · .37 .25 · .58 .19 |
| + η twice | 4 / 4 / 5 | .42 .28 · .59 .33 · .55 .36 |
| + no reordering | 9 / 6 / 12 | .59 .22 · .59 .21 · .50 .32 |
| + random minibatches | 5 / 5 / 7 | .62 .21 · .76 .15 · .59 .21 |
| + all five | 2 / 4 | .64 .33 · .48 .27 |
| **+ spark-vi's CAVI stop rule only** | **2 / 2 / 2** | .74 .21 · .67 .30 · .57 .39 |

spark-vi with the reference's choices (`variants.py`), seed 0 (as shipped: n95 = 2,
.60 .40):

| variant | n95 | top two |
|---|---|---|
| reference's sticks | 1 | .98 .01 |
| reference's λ init | 2 | .91 .07 |
| η once | 2 | .61 .39 |
| reordering | 2 | .60 .40 |
| all four | 2 | .79 .18 |
| **stop after the warm-up** (the reference's rule, in effect) | **4** | .52 .29 |
| random initial φ | 2 | .52 .46 |
| data-driven initial φ (atoms on the document's K likeliest topics) | 2 | .51 .48 |
| empty atoms left out of the stick statistic (diagnostic) | 2 | .57 .43 |

The last three rule out two other suspects: the symmetric φ start (breaking it does
not help) and the "phantom" atoms, whose stick statistic echoes the current sticks
(removing it does not help). The reference's λ init and η both make the reference
itself concentrate more; neither turns it into spark-vi.

## 3. The stop rule, both directions

- `ref_sweeps.py`: the reference stops inside the warm-up for 441/500 documents at its
  initial state and 449/500 after 150 steps; almost all stop at sweep 2 or 3.
- `doc_check.py`: at the reference's default tolerance the two implementations'
  per-topic responsibilities differ by up to 15 counts on one document; with the
  reference forced through all 100 sweeps they agree exactly. Short posts (8-16
  tokens) put mass above 0.5 on 10-13 topics in the reference, 1-3 in spark-vi.
- Swapping the rule (table 2, bold rows) moves each implementation to the other's
  behaviour. With 50% minibatches both spread more (reference n95 15 / 12; reference
  with spark-vi's rule 6 / 3), so minibatch noise feeds the collapse; it does not
  start it.

## 4. The paper's objective (after the η fix; `objective_check.py`)

Full-CAVI ELBO per token on the 1,936 posts (higher is better), seeds 0 / 1 / 2:

| fit | n95 | top two | ELBO / token |
|---|---|---|---|
| spark-vi, default CAVI | 2 / 2 / 2 | .61 .39 · .87 .12 · .85 .15 | −7.991 / −7.930 / −8.009 |
| spark-vi, `cavi_warmup_exit=True` | 4 / 7 / 4 | .53 .29 · .35 .15 · .55 .24 | −8.069 / −8.037 / −7.957 |
| gensim reference | 10 / 6 / 10 | .60 .21 · .59 .26 · .51 .29 | −7.948 / −7.920 / −7.964 |

Top words, seed 0. Default: "edu use data available graphics ftp …" and "people don
think just like time god …". With `cavi_warmup_exit=True` (seed 1): a general
"don people know like just said", "like car don just good", "edu file available use
ftp graphics", "god think people jesus", and smaller topics.

Two runs from the reference's seed-0 fit (before the η fix): full-batch VEM with the
default CAVI (`batch_warmstart.py`, 12 steps) raises spark-vi's ELBO every step and
keeps 10 topics for 95%; 150 minibatch steps (`elbo_compare.py`) fall back to 4.
`elbo_compare.py`'s ELBO figures predate the fix and charge spark-vi's fits for the
double η (about 0.35 nats per token, almost all from unused topics); they are not
quoted here.

## 5. Planted topics (`synthetic_check.py`, after the η fix)

6 planted topics, 100 words, 500 documents of ~40 tokens, T = 20, K = 8, seeds 0 / 1:

| fit | topics for 90% | planted recovered (cos > 0.8) | ELBO / token |
|---|---|---|---|
| default CAVI | 2 / 3 | 1 / 2 of 6 | −3.813 / −3.734 |
| `cavi_warmup_exit=True` | 18 / 18 | 5 / 5 of 6 | −3.843 / −3.829 |
| full-batch VEM started at the planted topics | 2 | 5 of 6 | −3.840 |

Even started at the truth, the paper's CAVI gathers each document's words in one atom
(2 topics for 90% of usage), and the objective rates the blended two-topic fits
higher. `cavi_warmup_exit=True` recovers the planted topics but spreads usage over
nearly all T: without the stick terms in the E-step, nothing prunes.

## 6. Full training split (`objective_check.py all 0`, after the η fix)

10,965 posts, 742,271 tokens, same settings (150 steps of 10% minibatches, about 1.4
passes); ELBO scored on the first 3,000 posts; seed 0:

| fit | n95 (stick) | top two | ELBO / token |
|---|---|---|---|
| spark-vi, default CAVI | 2 (3) | .68 .27 | −8.075 |
| spark-vi, `cavi_warmup_exit=True` | 23 (31) | .09 .08 | −9.596 |
| gensim reference | 15 (19) | .16 .11 | −8.919 |

Default topics: "like use just don edu know new time" (0.68), "max people god don
think just like know" (0.27), "people space armenian said turkish armenians" (0.05).
The reference and `cavi_warmup_exit=True` keep many topics, several of them variants
of the same general vocabulary ("people don like just think know"), alongside
religion, Israel, hardware and car topics. On the full split the paper's objective
prefers the collapsed fit by 0.8 nats per token over the reference's and 1.5 over the
warm-up-exit fit.

## What was changed

- **η counted once** (`_expect_log_topics`): the E-step reads E[log φ] from λ, which
  already holds η. Regression tests:
  `test_e_step_uses_lambda_itself_as_the_topic_dirichlet` (fails on the old code),
  `test_full_batch_lambda_fixed_point_is_eta_plus_stats`.
- **`cavi_warmup_exit`** (default False): the reference's stop rule, opt-in. Tests:
  `test_doc_e_step_exit_in_warmup_stops_at_the_symmetric_fixed_point`,
  `test_doc_e_step_default_does_not_exit_inside_warmup`,
  `test_cavi_warmup_exit_recovers_planted_topics` (slow, ~1.5 s).
- The design note's account of the stick start was backwards; corrected.

Not tried, and not claimed: other inference schemes that avoid mean-field collapse
(split-merge, truncation-free or collapsed variational HDPs), and hyperparameter
searches. The comparison held α, γ and η fixed at the reference's values throughout.
