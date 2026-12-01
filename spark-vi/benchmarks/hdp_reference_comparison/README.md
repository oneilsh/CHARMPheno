# spark-vi OnlineHDP vs the reference online HDP

Why does `OnlineHDP` put nearly all of 20 Newsgroups on two or three topics, and does
the reference implementation do the same? This folder compares spark-vi's online HDP
with Chong Wang's reference code (blei-lab/online-hdp, `onlinehdp.py`), through
gensim's `HdpModel`, which is a line-for-line port of it. The findings and numbers are
in [`results.md`](results.md); the design consequences are in
[`docs/design/hdp.md`](../../docs/design/hdp.md). Nothing here runs in CI, and gensim
is not a dependency of spark-vi (`pip install gensim` to rerun).

## Setup shared by every script

- **Data:** the first 2,000 training posts of 20 Newsgroups (1,936 non-empty, 125,059
  tokens), vocabulary 5,000, through `examples/data_newsgroups.py`; `objective_check.py
  all` uses the whole training split.
- **Model:** T = 50, K = 15, α = γ = 1 fixed, η = 0.01, κ = 0.6, τ = 64, minibatches
  of 10% (gensim: chunks of 194 documents), 150 steps.
- **Measurement** (`common.py`): every fit's globals go through spark-vi's full
  document CAVI (`OnlineHDP.infer_local`) on the first 600 posts; "topics for 95%" is
  the fewest topics holding 95% of the documents' mean topic proportions. The same
  count is given for the corpus stick weights E[β]. `full_cavi_elbo` scores any fit by
  the paper's ELBO per token, with one convention for all fits.

## Scripts

| script | what it does |
|---|---|
| `run_gensim.py` | gensim's `HdpModel` as shipped (the reference) |
| `gensim_toggles.py` | the reference with spark-vi's choices switched in one at a time (`sv_sticks`, `sv_lam`, `sv_eta2`, `sv_noorder`, `sv_random`, `sv_estep`) |
| `variants.py` | spark-vi with the reference's choices switched in (`stick_unif`, `lam_ref`, `eta_once`, `reorder`) and E-step variants (`warmup_only`, `phi_rand`, `phi_data`, `phantom_off`) |
| `doc_check.py` | one document's CAVI, spark-vi vs reference, from identical globals |
| `one_step_check.py` | one minibatch's statistics, spark-vi vs reference |
| `ref_sweeps.py` | how many CAVI sweeps the reference runs per document |
| `elbo_compare.py`, `batch_warmstart.py` | the reference's fit scored by the paper's ELBO; spark-vi warm-started from it (SVI and full batch) |
| `objective_check.py` | spark-vi after the η fix, default vs `cavi_warmup_exit=True`, vs gensim: usage and full-CAVI ELBO |
| `synthetic_check.py` | planted topics: what each E-step recovers, and what the ELBO prefers |

Run from this folder with spark-vi importable (the scripts put `spark-vi/` and
`spark-vi/examples/` on the path), e.g. `python objective_check.py 2000 0,1,2`. Logs go
to `out/`, which is not committed.

**Versions.** The `variants.py`, `gensim_toggles.py`, `doc_check.py`,
`one_step_check.py`, `ref_sweeps.py`, `elbo_compare.py` and `batch_warmstart.py`
numbers in `results.md` were taken on the code before the η fix (the E-step then read
ψ(η + λ)); `variants.py`'s `eta_once` toggle only means something on that code.
`objective_check.py` and `synthetic_check.py` were run after it.
