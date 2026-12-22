# Domain row meaning: hiding thin rows and flagging uncoupled ones

Date: 2026-12-22. Status: design, approved approaches (A + C below). Branch
`claude/dismech-ribbon`.

## Intent

A multi-domain topic has one word distribution per domain (a *row*: conditions,
measurements, drugs, genes). A row can look sharp and still mean nothing. Exp 0190
showed it in the gene domain: node topics backed by about one token carry a single
gene at weight 0.5, and many background topics hold two to five genes that have no
relation to their clinical content. Drug and lab rows can fail the same ways.

The fitted models matter as **descriptors**, not only through their readouts: the gene
rows are informative and validate the model (positive controls such as PKD1 for
polycystic kidney disease). A reader of a topic, and a reviewer of the work, needs to
know which rows to believe. So:

- **Hide or flag** meaningless rows and words in descriptions of a fitted model.
- **Count** what was hidden or flagged, pooled, as a **model-quality score** for
  comparing fits.
- Give a **whole-topic cross-domain coherence** number that says whether a topic's
  domains belong together, alongside the existing per-domain NPMI.

It answers the reviewer question "how do we know this is not systemic?" with a
pooled, reproducible measure.

## Goals

1. A data-backing rule (A) that hides rows and words the data does not support, read
   from the fitted λ alone. It also enforces the egress floor on displayed rows.
2. Cross-domain NPMI (C): per topic, the co-occurrence coherence of its top words
   across each pair of domains; a per-row coupling score; a whole-topic score.
3. Descriptions (`inspect-topics`) hide what A rejects and flag rows C finds
   uncoupled.
4. A pooled quality score per run, and a paired comparison between two runs.

## Non-goals

- No change to the fit, the node drop or the readout heads. This is after the fit,
  reporting and display only.
- No held-out replication check (the earlier option B). A later addition if a
  reviewer asks.
- No confounding checks (ancestry, gene linkage). They need the extra data the gene
  plan's WP8 describes; out of scope here.

## Anti-goals

- Hiding a real, well-supported association because a threshold was tuned to make
  displays tidy. The thresholds are principled (posterior credibility, the egress
  floor, NPMI's independence point) and stated, not tuned per run.
- A per-topic or per-gene table leaving the workspace. Per-topic outputs stay in the
  run directory; committed figures are pooled.
- Changing the definition of the existing within-domain NPMI (exps 0175 to 0190
  compare on it).

## Constraints

- spark-vi is vendored and must not be edited in place: generic additions go
  upstream (github.com/oneilsh/spark-vi, a pull request on a `claude/` branch), then
  `scripts/pull_spark_vi.py`. Nothing here touches `spark_vi/dag/ops.py` or a hashed
  charmpheno module, so there is **no cache drop**.
- spark-vi stays domain-neutral: no clinical words in its code or docstrings.
- Egress floor: `EGRESS_FLOOR` = 20 (charmpheno.egress); spark-vi takes the floor as
  a parameter.
- All NPMI (within- and cross-domain) is scored on the **training split**, so every
  NPMI number in a run is on one reference (maintainer decision; it is also the
  usual choice in topic-coherence work, Mimno et al. 2011).
- Executor-side code must ship on `--py-files` (spark-vi already does).

## Approaches considered

- **A. Data-backing rule from λ alone.** Free (no data pass); catches rows with too
  little data behind them and enforces egress; cannot catch a well-supported row
  that is unrelated to the topic (a hitchhiker). **Chosen.**
- **B. Held-out check across domains.** Infer each held-out person's topic mix with
  one domain blanked, then test whether the topic predicts that domain's words,
  against a shuffled baseline. The most direct test of both failures, for any
  domain; one Spark pass per checked domain. **Rejected** by the maintainer as too
  much complexity for now.
- **C. Cross-domain NPMI.** Document co-occurrence of a topic's top words across
  domains, reusing the gated NPMI counter. Catches hitchhikers at the population
  level; also gives a whole-topic coherence number. **Chosen**, for its own sake as a
  topic-quality measure and as the pooled hitchhiker measure that A lacks.

## Design

### A. Data-backing rule (spark-vi, `spark_vi.eval.topic`)

Per topic k and domain m, with λ_km the row and η_m the domain's prior:

- **Word data mass** = λ_kmw − η_m, the expected tokens of word w the row was
  assigned (λ is in token units at corpus scale; ADR 0050 removed the ω / tempering
  that once rescaled it). A word is shown only if its data mass is at least
  `min_data` (default 20). This is the egress floor applied where it bites: a
  displayed weight times the row's mass recovers the word's count, so the count
  behind each shown word must be at least 20. In presence domains (genes) a person
  contributes at most one token per word, so 20 tokens means at least 20 people; in
  count domains it is a token proxy, which the maintainer accepted (weights are
  smeared over topics and do not publish counts).
- **Row data mass** = sum(λ_km) − η_m · V_m (`support_fraction_by_domain` already
  computes it). A row with no word passing the floor is **hidden as thin**.
- η is saved with every fit (`global_params["eta"]`, per domain; the 0188–0190 node
  statistics already read it). A λ without η is an error, not a guess.
- **Word credibility.** The variational posterior of the row is Dirichlet(λ_km), so a
  word's weight has marginal Beta(λ_kmw, Λ_km − λ_kmw), Λ_km = sum(λ_km). A word in a
  kept row is **shown** only if the 5th percentile of that Beta (`q`, default 0.05)
  exceeds the word's corpus rate in domain m, p_mw = Σ_k (λ_kmw − η_m) / Σ_k Σ_w
  (λ_kmw − η_m), read from λ. Otherwise it is **hidden as not credible**. In words:
  the topic over-represents the word with 95% posterior credibility. The baseline is
  the whole corpus even for gated node topics: a word common among a node's patients
  passes, and that is intended (it does describe them).
- Caveat to state in the docstring: a mean-field posterior is narrower than the
  true one (the project found mean-field intervals overconfident), so the bound is
  lenient. The absolute `min_data` floor is the backstop.
- Interface (names are the builder's call; this is the shape): a pure-numpy function
  taking λ (single array or per-domain dict, as the module's other functions do),
  η, `q`, `min_data`, returning per (topic, domain) the row data mass and a
  `thin` flag, and per (topic, domain, word) a `shown` mask, plus the corpus rates.
  Vectorized over topics; scipy's Beta quantile.

### C. Cross-domain NPMI (spark-vi, `spark_vi.eval.topic`)

- For topic k and an ordered domain pair (a, b), a ≠ b: the top-N shown words of each
  row (N = 10, the same `top_n` as the within-domain NPMI), all N × N cross pairs,
  binary document co-occurrence, NPMI per pair as `coherence._npmi_pair`, kept when
  the joint document count is at least `min_pair_count` (20, the egress floor). The
  (a, b) score is the mean over kept pairs; with no kept pair it is **can't tell**.
  Unordered pairs suffice (NPMI is symmetric).
- Both references, as the existing module: `npmi_gated` (documents the topic's gate
  admits) and `npmi_all` (every document). Background topics: the two coincide.
- **Row coupling** of row a = mean of its (a, b) scores over the other domains b that
  are not can't-tell; can't tell if none.
- **Whole-topic cross-domain NPMI** = mean of the topic's domain-pair scores that are
  not can't-tell.
- **Uncoupled flag** (on a shown row): coupling under `npmi_all` ≤ 0, NPMI's
  independence point. `npmi_all`, not `npmi_gated`, because within a node's gated
  documents nearly everyone has the node's clinical words, so a real gene (PKD1
  among polycystic kidney disease patients) would read uncoupled there; across all
  documents a real association shows. The threshold is a named constant; the run
  reports the coupling distribution so it can be revisited.
- Own-code exclusion applies as in the within-domain NPMI (a node's own attesting
  codes in the condition domain are excluded before ranking; they are in nearly every
  gated document).
- Words come from A: thin rows are not scored (reported as hidden), and top-N is
  taken over shown words after own-code exclusion, so C scores what a reader sees.
  A row with fewer than N shown words uses the ones it has (N_k ≤ 10); pairs form
  only among real words (padding the fixed-width array with a sentinel the index
  skips is the builder's call). The within-domain NPMI is unchanged (all words, as
  today).
- The floor applies per reference, as the existing `score()` does: a pair's gated
  score needs a gated joint count of at least 20, its all-documents score an
  all-documents joint count of at least 20. Multi-domain training frames carry every
  `features_<m>` column, so one pass sees all domains.
- Attribution. A row's coupling averages its pairs with the topic's other domains,
  so with three or more scorable domains a hitchhiking row stands out from the rest.
  When a topic has only two scorable domains the two rows share one pair score; the
  flag then goes on the topic ("domains uncoupled"), not on either row.
- Implementation shape: one Spark pass over the training documents. The domains'
  vocabularies are laid end to end (offset each domain's indices by the previous
  domains' sizes) so the existing inverted-index counter
  (`gated_npmi.build_index` / `accumulate` / `finish_counts`) counts cross pairs
  unchanged; scoring splits the pair counts by domain pair. Builder's call whether
  that concatenation lives in spark-vi (preferred: a domain-neutral
  `cross_domain_npmi_counts` next to `gated_npmi_counts`) or the driver.

### Driver and display (CHARMPheno, driver-owned files)

- `dag_gated_readout` with `--npmi`: add the cross-domain scores (a flag such as
  `--npmi-cross`, builder's name). Per-topic JSON in the run directory
  (`npmi_cross[_<tag>].json`, workspace-internal) and a pooled markdown summary.
- `inspect-topics`: by default hides thin rows and non-credible words, shows "(row
  hidden: thin)" / "(n words hidden)" markers, and marks uncoupled rows when the
  cross-domain JSON exists. An option (`--show-all-words`) restores the raw view.
- Pooled **quality score** per run, printed and written to the run directory:
  1. rows hidden as thin, by domain (count and share of rows);
  2. words hidden as not credible, by domain (share of top-N slots);
  3. rows flagged uncoupled, by domain, node vs background topics (count, share of
     scorable rows), and the can't-tell count;
  4. median whole-topic cross-domain NPMI, node vs background, gated and all.

  Comparisons between runs use the shares, not the counts (runs differ in K and node
  set). Node topics pair by Mondo id; background topics have no id and compare pooled.
- **Comparison**: `topic_npmi.py compare` (or a sibling) pairs two runs by Mondo id,
  as the within-domain comparison does, and prints the paired deltas of the score.
- Job scripts for future experiments add the cross-domain step after the
  within-domain NPMI.

### First use

Re-read 0188, 0189 and 0190 (no refit). Expected: 0190's background gene rows mostly
uncoupled or can't-tell; positive-control node rows (PKD1, LDLR, FBN1, MYBPC3)
coupled under `npmi_all`; 0189 has no gene rows to score. Results go in a new
experiment doc (pooled only).

## Decided by the maintainer

- After the fit, display-only; hidden and flagged counts are the model-quality score.
- A and C; not B.
- All NPMI on the training split.
- C is generic and belongs in spark-vi, with A.

## My calls (correct if wrong)

- `min_data` 20 (the egress floor) **per word**, for every domain; a row is thin when
  no word passes. (Per row would let a 20-token row show a word backed by one person.)
- Credible bound at the 5th percentile against the corpus rate (lift > 1).
- Uncoupled = coupling ≤ 0 under `npmi_all`.
- Cross-domain words are A's shown words; within-domain NPMI unchanged.
- Whole-topic score = mean of domain-pair scores (each pair weighted equally).

- The whole-corpus rate is the baseline for gated node topics too.
- Two scorable domains: the uncoupled flag goes on the topic, not a row.

## Left to the builder

Function and flag names; module split inside `spark_vi.eval.topic`; output file
names; the markdown layout of the pooled summary; test fixtures. Tests must cover:
a thin row hidden; a sharp word on tiny mass hidden by the credible bound while the
same word on large mass is shown; a cross pair under the floor reads can't tell; a
synthetic hitchhiker (one domain's words independent of the other's) reads
uncoupled while a planted coupled pair reads positive; own-code exclusion applied.

## Open, for later

- Held-out replication (B) if a reviewer asks whether coupled rows replicate.
- Confounding checks (WP8: ancestry, gene linkage).
