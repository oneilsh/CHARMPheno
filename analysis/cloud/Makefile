.PHONY: help zip blas-probe cluster-overlaysmoke bq-smoke lda-bq-smoke hdp-bq-smoke eval-bq-coherence build-dashboard-bundle lda-bq-fit-eval hdp-bq-fit-eval inspect inspect-topics export-dag-gated profile-marks smoke-dataproc setup next-exp exp summary summary-tail eval-exp build-dashboard-exp build-covariates

REPO_ROOT       := $(shell git rev-parse --show-toplevel)
SPARK_VI_ZIP    := $(REPO_ROOT)/spark-vi/dist/spark_vi.zip
CHARMPHENO_ZIP  := $(REPO_ROOT)/charmpheno/dist/charmpheno.zip
# Dependency-overlay zip: pure-Python deps the AoU Dataproc image lacks (see
# cluster-requirements.txt), shipped on --py-files alongside the source zips
# and run on the image's own Python (which provides numpy/pandas/scipy/pyarrow).
CLUSTER_REQS        := $(REPO_ROOT)/analysis/cloud/cluster-requirements.txt
CLUSTER_OVERLAY     := $(REPO_ROOT)/analysis/cloud/dist/formulaic_overlay.zip
CLUSTER_OVERLAY_DIR := $(REPO_ROOT)/analysis/cloud/dist/overlay-build
SCRIPT          := smoke_lda_cloud.py
BQ_SCRIPT       := bq_smoke_cloud.py
LDA_BQ_SCRIPT   := lda_bigquery_cloud.py
HDP_BQ_SCRIPT   := hdp_bigquery_cloud.py
EVAL_SCRIPT     := eval_coherence_cloud.py
BUNDLE_SCRIPT   := build_dashboard_cloud.py
INSPECT_SCRIPT  := inspect_app.py
SETUP_SCRIPT    := setup_workspace.py
WORKSPACE_ENV   := .workspace_env

# Args forwarded to lda-bq-smoke / hdp-bq-smoke / eval-bq-coherence / inspect
# (override on command line).
LDA_BQ_ARGS     ?=
HDP_BQ_ARGS     ?=
EVAL_ARGS       ?=
BUNDLE_ARGS     ?=
INSPECT_ARGS    ?=
# Required for eval-bq-coherence: path to the augmented VIResult dir written
# by lda_bigquery_cloud.py (local or GCS-mounted, e.g. /mnt/gcs/<bucket>/runs/<id>).
CHECKPOINT      ?=

# Checkpoint / resume knobs for long-running fits (override on command line).
# SAVE_DIR is the authoritative post-fit artifact when set; empty = no save.
# SAVE_INTERVAL = -1 means only the end-of-fit save fires (requires SAVE_DIR).
# RESUME_FROM points at a previously-written save dir; empty = fresh start.
# Empty strings are passed through as `--save-dir ""` etc. and treated by
# argparse identically to omitting the flag (matches the driver defaults).
# Emitted before LDA_BQ_ARGS / HDP_BQ_ARGS so a user-supplied --save-dir
# in those overrides wins on conflict (argparse takes the last occurrence).
SAVE_DIR        ?=
SAVE_INTERVAL   ?= -1
RESUME_FROM     ?=

# Optional HDFS/GCS cache for the (BQ load + BOW build) prep phase. Keyed by
# (source_table, person_mod, vocab_size, min_df, doc_spec); a matching prior
# run reloads in seconds instead of re-extracting from BQ + re-fitting
# CountVectorizer. HDFS default = session-only (lost when cluster shuts down);
# set CORPUS_CACHE_URI= (empty) to disable. Use gs://... for persistence.
CORPUS_CACHE_URI ?= hdfs:///user/dataproc/charm/corpus_cache

# Optional manual override for the CDR (passed through to setup_workspace.py).
# Use when `wb resource list` doesn't surface the CDR (external read-only
# data project, common case for AoU). Persists in .workspace_env afterwards.
CDR             ?=

# gcloud-submit fallback only — `smoke` doesn't need any of these.
PROJECT ?= $(GOOGLE_CLOUD_PROJECT)
CLUSTER ?=
REGION  ?=
BUCKET  ?=

SETUP_CMD := python3 $(SETUP_SCRIPT) $(if $(CDR),--cdr=$(CDR))

default: help

help:
	@echo "Cluster smoke targets (run from this dir on the Dataproc master):"
	@echo ""
	@echo "  make setup           - One-time per-cluster provisioning: discover workspace env"
	@echo "                         (project, CDR, buckets) via the 'wb' CLI -> $(WORKSPACE_ENV),"
	@echo "                         and build the cluster dependency overlay (deps the image"
	@echo "                         lacks, e.g. formulaic). Pass CDR=<proj>.<ds> when the CDR is"
	@echo "                         an external read-only project not surfaced by 'wb resource"
	@echo "                         list'."
	@echo "                         Workspace discovery auto-runs if $(WORKSPACE_ENV) is missing."
	@echo "  make smoke           - LDA shim smoke: spark-submit via YARN (client mode)"
	@echo "  make bq-smoke        - BigQuery read smoke (no spark_vi imports)"
	@echo "  make lda-bq-smoke    - End-to-end: BQ -> CountVectorizer -> LDA shim"
	@echo "                         Override args via LDA_BQ_ARGS='--K 10 --person-mod 5000'"
	@echo "                         Tune SVI step: LDA_BQ_ARGS='--tau0 64 --kappa 0.7'"
	@echo "                         (defaults τ₀=1024 κ=0.51 give ρ_0 ≈ 0.029 — slow on small corpora)"
	@echo "                         Checkpoint/resume: SAVE_DIR=/mnt/gcs/\$$BUCKET/runs/<id>/"
	@echo "                                            SAVE_INTERVAL=10  RESUME_FROM=<prev-save-dir>"
	@echo "  make hdp-bq-smoke    - End-to-end: BQ -> CountVectorizer -> OnlineHDP shim"
	@echo "                         Override args via HDP_BQ_ARGS='--T 100 --K 10 --person-mod 5000'"
	@echo "                         Tune SVI step: HDP_BQ_ARGS='--tau0 64 --kappa 0.7'"
	@echo "                         Disable γ opt: HDP_BQ_ARGS='--no-optimize-corpus-concentration'"
	@echo "                         Checkpoint/resume: SAVE_DIR=/mnt/gcs/\$$BUCKET/runs/<id>/"
	@echo "                                            SAVE_INTERVAL=10  RESUME_FROM=<prev-save-dir>"
	@echo "  make eval-bq-coherence - Full-corpus NPMI coherence on an augmented VIResult"
	@echo "                         CHECKPOINT=/mnt/gcs/\$$BUCKET/runs/<id>  (required)"
	@echo "                         Override args via EVAL_ARGS='--top-n 10'"
	@echo "                         HDP: EVAL_ARGS='--model-class hdp --hdp-k 50'"
	@echo "  make build-dashboard-bundle - 4-file dashboard bundle (+ .zip) from a checkpoint"
	@echo "                         CHECKPOINT=/mnt/gcs/\$$BUCKET/runs/<id>  (required)"
	@echo "                         Writes <checkpoint>/dashboard_bundle/ + dashboard_bundle.zip"
	@echo "                         Override via BUNDLE_ARGS='--vocab-top-n 3000 --top-n-codes-for-npmi 30'"
	@echo "                         HDP: BUNDLE_ARGS='--model-class hdp --hdp-top-k 50'"
	@echo "  make lda-bq-fit-eval - End-to-end fit + eval; auto-generates timestamped"
	@echo "                         SAVE_DIR under \$$(REPO_ROOT)/data/runs/<id>."
	@echo "                         LDA_BQ_ARGS='--K 50 --max-iter 200 ...'"
	@echo "                         EVAL_ARGS='--top-n 20'  SAVE_INTERVAL=10"
	@echo "                         To RESUME a prior run with more iterations:"
	@echo "                           make lda-bq-fit-eval RUN_ID=<existing-id> LDA_BQ_ARGS='--max-iter <N more>'"
	@echo "                         --max-iter on resume is ADDITIONAL iters (not a target total)."
	@echo "  make hdp-bq-fit-eval - End-to-end HDP fit + eval; same shape as lda-bq-fit-eval."
	@echo "                         HDP_BQ_ARGS='--T 150 --K 15 ...'"
	@echo "                         EVAL_ARGS='--model-class hdp --hdp-k 50'"
	@echo "                         RESUME: make hdp-bq-fit-eval RUN_ID=<existing-id> HDP_BQ_ARGS='--max-iter <N more>'"
	@echo "  next-exp [NO_EVAL=1]    Pick lowest-NNNN pending experiment; fit (+ eval unless NO_EVAL)."
	@echo "  exp ID=N [NO_EVAL=1]    Run/resume experiment N; fit (+ eval unless NO_EVAL)."
	@echo "  summary ID=N            Print summary.md for experiment N."
	@echo "  summary-tail ID=N       Print only the most-recent ## section of summary.md."
	@echo "  inspect-topics ID=N      OFF-CLUSTER topics view (sharpness + readout loadings)"
	@echo "                           from the saved fit; no Spark/YARN, safe mid-fit."
	@echo "                           Reads <run>/bundle_meta.json (the fitted node set; the"
	@echo "                           fit writes it, or dag-gated-readout DGR_ARGS=--bundle-only;"
	@echo "                           skip with NO_META=1); RESOLVE_NAMES=1 names the words"
	@echo "                           (off-YARN bq lookup); COMPARE=M / CREDITED=1 slice the"
	@echo "                           --readout-auc report. INSPECT_ARGS=--profile-census"
	@echo "                           --own-codes (the identity census) / --digest."
	@echo "  export-dag-gated ID=N    OFF-CLUSTER browsable export of a DAG-gated fit"
	@echo "                           (dag-gated-export/1, ~2 MB gzip; no Spark/YARN) ->"
	@echo "                           <run>/dag_export/. RESOLVE_NAMES=1 names the terms"
	@echo "                           (off-YARN bq lookup; else <run>/concept_names.csv or"
	@echo "                           EXPORT_NAMES=<csv>); EXPORT_ARGS='--out DIR ...'."
	@echo "                           Marks each node's own codes (<run>/code_map.tsv) and"
	@echo "                           HPO-profile terms (<run>/profile_marks.tsv) when present."
	@echo "  profile-marks ID=N       OFF-CLUSTER HPO-profile marks for a run (no Spark/YARN):"
	@echo "                           the stage-1 HPOA survey over all of Mondo"
	@echo "                           (HPOA_BRANCH_ALL=$(HPOA_BRANCH_ALL), public ontology files)"
	@echo "                           -> <run>/hpoa/profile_codes.tsv (+ profile_terms.tsv: every"
	@echo "                           profile term, for the export's per-term status), then hpo_profile_marks"
	@echo "                           (a targeted bq mapping query) -> <run>/profile_marks.tsv"
	@echo "                           (+ .json naming the HPO release). Mondo version from the"
	@echo "                           run manifest (else HPOA_MONDO_VER); HPO $(HPOA_HPO_RELEASE)."
	@echo "                           PROFILE_SURVEY_ARGS='--rollup' credits ancestors too."
	@echo "  eval-exp [ID=N]         Re-run eval; if ID omitted, auto-selects most-recently-fit."
	@echo "  build-dashboard-exp     - build dashboard bundle (auto-picks freshest fit needing build)"
	@echo "  build-dashboard-exp ID=N - force rebuild for a specific experiment"
	@echo "  build-covariates EXP=N  - rebuild STM covariate cache for experiment N without re-running fit."
	@echo "                         Useful when iterating on covariate_formula. FORCE=1 invalidates cache."
	@echo "  make lda-bq-fit-eval-cancer - LDA fit + eval on the first-cancer-year cohort."
	@echo "                         Restricts to patients with a first malignant-cancer dx"
	@echo "                         (descendants of SNOMED 443392, minus NMSC and carcinoma"
	@echo "                         in situ) and windows their events to the 365 days starting"
	@echo "                         at that first dx. doc-unit=patient (one doc per patient's"
	@echo "                         post-dx year)."
	@echo "                         LDA_BQ_ARGS='--K 50 --max-iter 200 --person-mod 1 ...'"
	@echo "  make lda-bq-fit-eval-dementia - LDA fit + eval on the first-dementia-year cohort."
	@echo "                         Restricts to patients with a first all-cause dementia dx"
	@echo "                         (descendants of SNOMED 4182210 -- AD, vascular, Lewy body,"
	@echo "                         FTD, NOS) and windows their events to the 365 days starting"
	@echo "                         at that first dx. doc-unit=patient."
	@echo "                         LDA_BQ_ARGS='--K 40 --max-iter 200 --person-mod 1 ...'"
	@echo "                         RESUME: make lda-bq-fit-eval-cancer RUN_ID=<existing-id> LDA_BQ_ARGS='--max-iter <N more>'"
	@echo "  make inspect         - Live polling dashboard (run in a sibling terminal)"
	@echo "                         Override args via INSPECT_ARGS='--interval 3'"
	@echo "  make smoke-dataproc  - alternate: stage to GCS, gcloud dataproc jobs submit pyspark"
	@echo "  make zip             - (re)build spark_vi + charmpheno zips"
	@echo ""
	@echo "Vars (used only by smoke-dataproc; override on command line):"
	@echo "  PROJECT = $(PROJECT)"
	@echo "  CLUSTER = $(CLUSTER)"
	@echo "  REGION  = $(REGION)"
	@echo "  BUCKET  = $(BUCKET)        (no gs:// prefix)"
	@echo ""
	@echo "Checkpoint/resume vars (used by lda-bq-smoke / hdp-bq-smoke):"
	@echo "  SAVE_DIR      = $(SAVE_DIR)"
	@echo "                  authoritative post-fit artifact (loadable via OnlineXModel.load)"
	@echo "                  empty = no save"
	@echo "  SAVE_INTERVAL = $(SAVE_INTERVAL)"
	@echo "                  save every N iters during fit; -1 = end-of-fit only"
	@echo "                  (requires SAVE_DIR set)"
	@echo "  RESUME_FROM   = $(RESUME_FROM)"
	@echo "                  path to a previously-written save dir; empty = fresh start"
	@echo ""
	@echo "Example:"
	@echo "  make smoke-dataproc CLUSTER=my-cluster REGION=us-central1 BUCKET=my-bucket"
	@echo "  make lda-bq-smoke SAVE_DIR=/mnt/gcs/my-bucket/runs/lda-001/ SAVE_INTERVAL=10"
	@echo "  make lda-bq-smoke RESUME_FROM=/mnt/gcs/my-bucket/runs/lda-001/"

zip:
	$(MAKE) -C $(REPO_ROOT)/spark-vi zip
	$(MAKE) -C $(REPO_ROOT)/charmpheno zip

# Build the cluster dependency-overlay zip (pure-Python deps the image lacks).
# Built on the master so pip resolves Linux wheels for the cluster's own
# python3. build_spark_submit_cmd (run_experiment.py) detects
# $(CLUSTER_OVERLAY) and appends it to --py-files; it runs on the image's
# Python, so no interpreter override is needed. Only rebuilt when
# cluster-requirements.txt (or this Makefile) changes.
cluster-overlay: $(CLUSTER_OVERLAY)

# Compiled libs the AoU image already ships. pip resolves formulaic's full
# closure (pandas -> numpy, scipy, pyarrow ...), so we install it all to a
# build dir and then PRUNE these four -- leaving only the pure-Python leaves
# (formulaic, interface-meta, narwhals, wrapt, typing-extensions). This avoids
# shadowing the image's compiled libs: a stray numpy 2.x under the image's
# numpy-1.x-built pyarrow would crash with "AttributeError: _ARRAY_API not
# found". With the leaves on --py-files, the image's own numpy/pandas/scipy/
# pyarrow are used unchanged.
CLUSTER_IMAGE_LIBS := numpy pandas scipy pyarrow

# Rebuild when the requirements OR this Makefile's recipe changes.
$(CLUSTER_OVERLAY): $(CLUSTER_REQS) $(REPO_ROOT)/analysis/cloud/Makefile
	rm -rf $(CLUSTER_OVERLAY_DIR)
	mkdir -p $(CLUSTER_OVERLAY_DIR) $(dir $(CLUSTER_OVERLAY))
	python3 -m pip install --quiet --target $(CLUSTER_OVERLAY_DIR) -r $(CLUSTER_REQS)
	cd $(CLUSTER_OVERLAY_DIR) && for p in $(CLUSTER_IMAGE_LIBS); do \
		rm -rf "$$p" "$$p".libs "$$p"-*.dist-info "$$p".dist-info; \
	done
	rm -f $(CLUSTER_OVERLAY)
	cd $(CLUSTER_OVERLAY_DIR) && zip -qr $(CLUSTER_OVERLAY) . \
		-x "*.pyc" -x "*/__pycache__/*"
	@echo "Wrote $(CLUSTER_OVERLAY)"

# One-time per-cluster provisioning: re-discover and rewrite $(WORKSPACE_ENV),
# and build the cluster dependency overlay (pure-Python deps the image lacks).
# The overlay is a file-target keyed on cluster-requirements.txt, so it only
# rebuilds when that changes — `make setup` then `make exp ID=N` is enough on
# a fresh cluster.
setup: cluster-overlay
	$(SETUP_CMD)

# Auto-run setup the first time anything needs $(WORKSPACE_ENV) on a fresh
# cluster. Once the file exists, make won't re-run this — use `make setup`
# to regenerate.
$(WORKSPACE_ENV):
	$(SETUP_CMD)

smoke: zip
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --py-files $(SPARK_VI_ZIP) \
	    $(SCRIPT)

bq-smoke: $(WORKSPACE_ENV)
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    $(BQ_SCRIPT)

lda-bq-smoke: zip $(WORKSPACE_ENV)
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(LDA_BQ_SCRIPT) \
	    --save-dir "$(SAVE_DIR)" \
	    --save-interval $(SAVE_INTERVAL) \
	    --resume-from "$(RESUME_FROM)" \
	    --corpus-cache-uri "$(CORPUS_CACHE_URI)" \
	    $(LDA_BQ_ARGS)

hdp-bq-smoke: zip $(WORKSPACE_ENV)
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(HDP_BQ_SCRIPT) \
	    --save-dir "$(SAVE_DIR)" \
	    --save-interval $(SAVE_INTERVAL) \
	    --resume-from "$(RESUME_FROM)" \
	    --corpus-cache-uri "$(CORPUS_CACHE_URI)" \
	    $(HDP_BQ_ARGS)

eval-bq-coherence: zip $(WORKSPACE_ENV)
	@test -n "$(CHECKPOINT)" || { echo "ERROR: set CHECKPOINT=<dir>"; exit 1; }
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(EVAL_SCRIPT) \
	    --checkpoint "$(CHECKPOINT)" \
	    $(EVAL_ARGS)

build-dashboard-bundle: zip $(WORKSPACE_ENV)
	@test -n "$(CHECKPOINT)" || { echo "ERROR: set CHECKPOINT=<dir>"; exit 1; }
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(BUNDLE_SCRIPT) \
	    --checkpoint "$(CHECKPOINT)" \
	    $(BUNDLE_ARGS)

# Combined fit + eval. Auto-generates a fresh timestamped SAVE_DIR under
# $(REPO_ROOT)/data/runs/, runs the model-specific fit, then runs eval
# against that exact SAVE_DIR. Eval consumes the full BOW reproduced from
# the checkpoint's frozen vocab (no train/holdout split, no contract).
#
# Resume: pass RUN_ID=<existing-run-id> to continue a prior run with more
# iterations. If the dir exists, RESUME_FROM is auto-set and fit continues
# from the saved iteration count. --max-iter in *_BQ_ARGS is the number of
# ADDITIONAL iters to run, not a target total: resuming a 50-iter
# checkpoint with --max-iter 30 yields 80 total iters. The Robbins-Monro
# counter is preserved across the boundary so step sizes match a
# continuous run. Hyperparameters affecting the BOW (vocab-size, min-df,
# person-mod, source-table, doc-unit, doc-min-length) MUST match the
# original run — they're not yet auto-validated.
#
# data/runs/ is the project's repo-local artifact dir (gitignored). It's a
# Dataproc-master path, not a GCS-FUSE mount — artifacts don't survive a
# cluster teardown unless you rsync them off. For long-lived runs, override
# SAVE_DIR explicitly to a /mnt/gcs/<bucket>/... path.
#RUNS_DIR := $(REPO_ROOT)/data/runs
RUNS_DIR ?= /home/dataproc/workspace/dataproc-staging-bayesian-phenotyping-for-rare-disease-v9/runs

# RUN_ID is the artifact directory name under $(RUNS_DIR). Empty (default)
# means auto-generate <model>_<timestamp>. Override to resume a prior run.
RUN_ID          ?=

# ─── Experiment-tracking targets (Increment 1) ──────────────────────────────
# See docs/superpowers/specs/2026-05-28-experiment-tracking-design.md.
#
# Author experiments locally in docs/experiments/NNNN-slug.md with YAML
# frontmatter; run them on the cluster via these targets.

# Pick lowest-NNNN with status: pending; fit + eval; write summary.md
next-exp: zip cluster-overlay $(WORKSPACE_ENV)
	. ./$(WORKSPACE_ENV) && \
	python $(REPO_ROOT)/scripts/run_experiment.py --next --runs-dir $(RUNS_DIR) $(if $(NO_EVAL),--no-eval)

# Same pipeline pinned to specific id (auto-resumes if RUN_ID dir exists).
# MAX_ITER=N overrides the doc's max_iter (only max_iter — see run_experiment.py's
# --max-iter): for a run whose NUMBERS DON'T MATTER and you just need it to COMPLETE,
# e.g. bootstrapping a cache-HIT bundle + manifest.json for the --emit-eta probe on a
# fresh cluster without paying a full fit. NEVER for a run of record.
# DGR_SPARK_CONF (space-separated k=v) reaches the fit as CHARM_SPARK_CONF, the
# same knob dag-gated-readout takes, so one command line serves both.
exp: zip cluster-overlay $(WORKSPACE_ENV)
	@if [ -z "$(ID)" ]; then echo "ERROR: provide ID=N"; exit 1; fi
	. ./$(WORKSPACE_ENV) && \
	CHARM_SPARK_CONF="$(strip $$CHARM_SPARK_CONF $(DGR_SPARK_CONF))" \
	python $(REPO_ROOT)/scripts/run_experiment.py --id $(ID) --runs-dir $(RUNS_DIR) $(if $(NO_EVAL),--no-eval) $(if $(MAX_ITER),--max-iter $(MAX_ITER))

# Post-hoc case-finding readout on a FINISHED gated_pc run (no re-fit):
# pc_topics_lr + precision@recall / recall@FDR / detection for the gated_pc arm.
# Loads the fitted model (<run>/model: λ, α and the node set the fit learned),
# reloads the cached bundle (recomputing the key from manifest.json), re-transforms,
# builds the heads' targets from the bundle's label-year `labels` on the model's
# node set, and prints the full readout. A run fitted before the node-set redesign
# (spec 2026-10-30; no <run>/model) cannot be read: re-fit it. PYTHONPATH=REPO_ROOT so the driver imports analysis.pc (the scorer),
# which is not in any --py-files zip (client mode: the master has the repo).
#
# It also PERSISTS the fitted readout heads to
# the run dir (readout_heads_gated_pc.npz) — the raw-θ scoring params that
# `diag-conversion-analysis --deciles on` scores from without a re-fit. Run this
# once on a pre-existing fit (e.g. 0110) to write that sidecar.
#
# The bundle cache-uri and (for OLDER runs whose manifest omits it) doc-min-length
# are overridable; a run whose manifest already records doc_min_length (current
# driver) needs neither. If the key still misses, pass DGR_ARGS="--bundle-path
# <cache_uri>/<key>".
#
# The readout kernels ship in the charmpheno zip (charmpheno.readout, ADR 0054).
# DGR_ARGS="--readout-engine local" runs the heads' passes in driver memory
# (each split collected once, top-m truncated): size DGR_DRIVER_MEMORY for the
# packed train split.
#
# The EXPERIMENT DOC's `spark_conf:` front matter is injected too (resolved by
# scripts/run_experiment.py --print-spark-conf, the same doc the fit was launched
# from). A recovery re-readout runs on the same cluster, at the same scale, against
# the same spot VMs as the fit it is rescuing, so it needs the same survival
# settings — and the whole point of moving them into the doc was to stop retyping
# them per launch. Layering matches the fit path exactly: fixed confs above, then
# the doc's, then DGR_SPARK_CONF (spark-submit takes the last value of a repeated
# key), so the env-style hook remains the one-off override.
# Example (re-read with the heads' passes in driver memory):
#   make dag-gated-readout ID=163 DGR_ARGS="--readout-engine local"
# Example (recover exp 0104's readout; its doc's spark_conf rides automatically,
# and --readout-max-iter is only needed for a fit whose manifest predates the
# recorded readout_max_iter):
#   make dag-gated-readout ID=104 DGR_ARGS="--readout-max-iter 60"
DGR_SPARK_CONF     ?=
# Driver JVM heap for the readout submit. 8g is comfortable on a 32GB master; on
# a 16GB master the 8g JVM + the Mondo TSV download/parse (a rebuild's driver-side
# pandas work) + JupyterLab together trip the HOST OOM killer (exp 0109, 08-31:
# `Killed` / exit 137 mid-download). The readout's big arrays are PYTHON-side
# (L-BFGS history, lean eval), not JVM heap, so 4g is safe there:
#   make dag-gated-readout ID=109 DGR_DRIVER_MEMORY=4g
DGR_DRIVER_MEMORY  ?= 8g
DGR_CACHE_URI      ?= hdfs:///user/dataproc/charm/case_finding_cache
DGR_DOC_MIN_LENGTH ?=
# The run-dir is passed as a QUOTED glob so the shell does NOT pre-expand it (the
# shared runs/ dir can hold a same-numbered run from another experiment, e.g. a
# stale 0076-multidomain-...); dag_gated_readout.resolve_run_dir globs it and keeps
# only the dir with gated_pc_result.npz. Override with an exact dir via DGR_RUN_DIR.
DGR_RUN_DIR        ?= $(RUNS_DIR)/$(shell printf '%04d' $(ID))-*
# `spark.dataproc.listeners=` (empty) drops Dataproc's DataprocMetricsListener,
# registered cluster-wide in spark-defaults. Its publisher pushes a usage payload
# to the master's metrics collector on a NON-DAEMON pool thread that sat in
# socketWrite0 for hours at app end inside the enclave (jstack 2026-09-12), which
# kept the client-mode SparkSubmit JVM — the process `make` waits on — alive after
# the Python driver had exited, wedging every chained sweep. dag_gated_readout's
# `hard_exit` already takes the JVM down regardless; this removes the cause. Not
# yet on the fit's submit (run_experiment.py): verify a readout starts clean with
# it first, then port — the fit's JVM clears on its own after ~13 min.
dag-gated-readout: zip cluster-overlay $(WORKSPACE_ENV)
	@if [ -z "$(ID)" ]; then echo "ERROR: provide ID=N"; exit 1; fi
	EXP_SPARK_CONF="$$(python3 $(REPO_ROOT)/scripts/run_experiment.py \
	    --print-spark-conf --id $(ID))" || \
	  { echo "ERROR: could not read spark_conf from the exp doc for ID=$(ID)"; \
	    echo "  (bad/missing docs/experiments/NNNN-*.md, or an invalid spark_conf key)"; \
	    exit 1; }; \
	EXP_CONF_FLAGS=""; \
	for kv in $$EXP_SPARK_CONF; do EXP_CONF_FLAGS="$$EXP_CONF_FLAGS --conf $$kv"; done; \
	. ./$(WORKSPACE_ENV) && \
	PYTHONPATH=$(REPO_ROOT):$$PYTHONPATH spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory $(DGR_DRIVER_MEMORY) \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --conf spark.dataproc.listeners= \
	    $$EXP_CONF_FLAGS \
	    $(foreach kv,$(DGR_SPARK_CONF),--conf $(kv)) \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP),$(CLUSTER_OVERLAY),$(REPO_ROOT)/analysis/cloud/topic_npmi.py,$(REPO_ROOT)/analysis/cloud/prevalence_check.py,$(REPO_ROOT)/analysis/cloud/framings.py,$(REPO_ROOT)/analysis/cloud/voi_eval.py \
	    $(REPO_ROOT)/analysis/cloud/dag_gated_readout.py \
	    --run-dir "$(DGR_RUN_DIR)" \
	    --cache-uri $(DGR_CACHE_URI) \
	    $(if $(DGR_DOC_MIN_LENGTH),--doc-min-length $(DGR_DOC_MIN_LENGTH),) \
	    $(DGR_ARGS)

# ---------------------------------------------------------------------------
# inspect-topics: OFF-CLUSTER topics/readout inspector (pure numpy, NO Spark, NO
# YARN). Renders per-node topic SHARPNESS + readout LOADINGS from the saved fit
# (gated_pc_result.npz + the readout heads/ckpt sidecars), so it runs on the
# MASTER while a fit is still going without touching executors. Topic WORDS +
# node DEPTH come from <run>/bundle_meta.json, the fitted node set's bridge (the
# fit writes it; `make dag-gated-readout ID=N DGR_ARGS="--bundle-only"` rewrites
# it). The HDFS fallback below (newest bundle dir's `meta`, an `hdfs dfs -cat`
# client read) only serves runs fitted before spec 2026-10-30: a cache meta of the
# current layout carries the label DAG, not the fitted node set, and is ignored.
# Override with INSPECT_META=<path>, or NO_META=1 to skip meta entirely.
# Conveniences:
#   COMPARE=113    paired per-node AUC deltas vs run 0113 (--readout-auc)
#   CREDITED=1     credited/uncredited split from the default profile-eta TSV
#                  (data/ontology/, the probe's --emit-eta output); or
#   CREDITED=path  an explicit TSV with a mondo_id column
# Examples:
#   make inspect-topics ID=111
#   make inspect-topics ID=116 INSPECT_ARGS="--readout-auc" COMPARE=113 CREDITED=1
#   make inspect-topics ID=111 INSPECT_KEY=<hash> INSPECT_ARGS="--sort depth"
#   make inspect-topics ID=111 INSPECT_META=/tmp/meta.json INSPECT_ARGS="--top-topics 200"
INSPECT_CACHE_URI  ?= $(DGR_CACHE_URI)
INSPECT_META       ?=
INSPECT_KEY        ?=
NO_META            ?=
COMPARE            ?=
COMPARE_PAD         = $(shell printf '%04d' $(COMPARE))
CREDITED           ?=
CREDITED_FILE       = $(if $(filter 1,$(CREDITED)),$(REPO_ROOT)/data/ontology/profile_eta_$(subst :,_,$(HPOA_BRANCH)).tsv,$(CREDITED))
INSPECT_NAMES      ?=
# RESOLVE_NAMES=1: before rendering, run resolve_vocab_names (targeted `bq query`
# on the CDR concept table, off-YARN) to name the topic WORDS -- measurement/drug
# vocab features that show as cid:#### otherwise. Needs the bundle meta (so set
# INSPECT_KEY or INSPECT_META). cdr + billing come from the run's manifest.
RESOLVE_NAMES      ?=
INSPECT_ARGS       ?=
# QUOTED glob, like DGR_RUN_DIR: inspect_topics.resolve_run_dir keeps the one dir
# with gated_pc_result.npz. Override with an exact dir via INSPECT_RUN_DIR.
INSPECT_RUN_DIR    ?= $(RUNS_DIR)/$(shell printf '%04d' $(ID))-*
inspect-topics: $(WORKSPACE_ENV)
	@if [ -z "$(ID)" ]; then echo "ERROR: provide ID=N"; exit 1; fi
	@META="$(INSPECT_META)"; KEY="$(INSPECT_KEY)"; \
	if [ -z "$$META" ] && [ -z "$$KEY" ] && [ -z "$(NO_META)" ]; then \
	  for f in $(INSPECT_RUN_DIR)/bundle_meta.json; do \
	    if [ -f "$$f" ]; then META="$$f"; echo "[inspect-topics] using the run dir's bundle meta $$f (survives cluster restarts)"; fi; \
	  done; \
	fi; \
	if [ -z "$$META" ] && [ -z "$$KEY" ] && [ -z "$(NO_META)" ] && command -v hdfs >/dev/null 2>&1; then \
	  KEY=$$(hdfs dfs -ls -t "$(INSPECT_CACHE_URI)" 2>/dev/null | awk '$$1 ~ /^d/ {print $$NF; exit}' | sed 's|.*/||'); \
	  if [ -n "$$KEY" ]; then \
	    echo "[inspect-topics] auto-selected bundle key $$KEY (newest in $(INSPECT_CACHE_URI); wrong-bundle shape mismatches are flagged in the report — override with INSPECT_KEY=<hash> or NO_META=1)"; \
	  else \
	    echo "[inspect-topics] no bundle dir found in $(INSPECT_CACHE_URI); continuing without meta (no depth/words). Fresh cluster? Run: make dag-gated-readout ID=$(ID) DGR_ARGS=\"--bundle-only\" (writes <run>/bundle_meta.json)"; \
	  fi; \
	fi; \
	if [ -z "$$META" ] && [ -n "$$KEY" ]; then \
	  META="/tmp/inspect_meta_$(ID).json"; \
	  echo "[inspect-topics] hdfs dfs -cat $(INSPECT_CACHE_URI)/$$KEY/meta/part-* -> $$META (off-YARN)"; \
	  hdfs dfs -cat "$(INSPECT_CACHE_URI)/$$KEY/meta/part-*" > "$$META" || \
	    { echo "ERROR: could not fetch bundle meta; check INSPECT_KEY / INSPECT_CACHE_URI"; exit 1; }; \
	fi; \
	. ./$(WORKSPACE_ENV) && \
	NAMES="$(INSPECT_NAMES)"; \
	if [ -n "$(RESOLVE_NAMES)" ] && [ -z "$$NAMES" ]; then \
	  if [ -z "$$META" ]; then echo "ERROR: RESOLVE_NAMES needs the bundle meta (set INSPECT_KEY or INSPECT_META)"; exit 1; fi; \
	  NAMES="/tmp/concept_names_$(ID).csv"; \
	  echo "[inspect-topics] resolving vocab names via bq (off-YARN) -> $$NAMES"; \
	  python $(REPO_ROOT)/analysis/cloud/resolve_vocab_names.py \
	    --run-dir "$(INSPECT_RUN_DIR)" --bundle-meta "$$META" --out "$$NAMES" || \
	    { echo "ERROR: resolve_vocab_names failed"; exit 1; }; \
	fi; \
	python $(REPO_ROOT)/analysis/cloud/inspect_topics.py "$(INSPECT_RUN_DIR)" \
	    $${META:+--bundle-meta "$$META"} \
	    $${NAMES:+--concept-names "$$NAMES"} \
	    $(if $(CREDITED),--credited-file "$(CREDITED_FILE)") \
	    $(if $(COMPARE),--compare-run "$(RUNS_DIR)/$(COMPARE_PAD)-*") \
	    $(INSPECT_ARGS)

# ---------------------------------------------------------------------------
# export-dag-gated: OFF-CLUSTER browsable export of a DAG-gated fit (spec
# docs/superpowers/specs/2026-11-11-dag-gated-dashboard-export.md; pure numpy, NO
# Spark, NO YARN). Reads <run>/model/result, label_dag.json, bundle_meta.json,
# manifest.json (+ node_statistics.tsv for the unsupported nodes' support) and the
# fit's Mondo nodes file for the labels; writes <run>/dag_export/{manifest,nodes,
# vocab,topics}.json and prints the raw / gzip size of each. Model parameters and
# banded node support only (no per-document data); copy it out of the workspace only
# per the egress rules.
#   make export-dag-gated ID=173 RESOLVE_NAMES=1
#   make export-dag-gated ID=173 EXPORT_NAMES=/path/concept_names.csv EXPORT_ARGS="--out /path/dir"
EXPORT_NAMES       ?=
EXPORT_ARGS        ?=
EXPORT_RUN_DIR     ?= $(RUNS_DIR)/$(shell printf '%04d' $(ID))-*
export-dag-gated: $(WORKSPACE_ENV)
	@if [ -z "$(ID)" ] && [ "$(origin EXPORT_RUN_DIR)" != "command line" ]; then echo "ERROR: provide ID=N (or EXPORT_RUN_DIR=<dir>)"; exit 1; fi
	@. ./$(WORKSPACE_ENV) && \
	python $(REPO_ROOT)/analysis/cloud/export_dag_gated.py \
	    --run-dir "$(EXPORT_RUN_DIR)" \
	    $(if $(EXPORT_NAMES),--names "$(EXPORT_NAMES)",$(if $(RESOLVE_NAMES),--resolve-names,)) \
	    $(EXPORT_ARGS)

# Stage-1 OFFLINE HPOA profile survey — PUBLIC ontology data only (no CDR, no
# Spark, no egress exposure; runs anywhere with network + pandas). Gauges
# whether HPOA disease->phenotype profiles can seed/prior node topics
# (docs/reports/2026-09-06-hpoa-profile-survey-cv-branch.md).
# HPO PIN: v2026-06-23 is the LAST release whose hp.obo carries SNOMED xrefs
# (v2026-09-01 removed all ontology xrefs) — pointing this at "latest" silently
# returns zero realizability.
HPOA_BRANCH      ?= MONDO:0004995
HPOA_MONDO_VER   ?= 2026-06-02
HPOA_HPO_RELEASE ?= v2026-06-23
HPOA_OUT         ?= /tmp/hpoa_survey
HPOA_ARGS        ?=
hpoa-profile-survey:
	PYTHONPATH=$(REPO_ROOT)/analysis/cloud python3 $(REPO_ROOT)/analysis/cloud/hpoa_profile_survey.py \
	    --branch $(HPOA_BRANCH) --mondo-version $(HPOA_MONDO_VER) \
	    --hpo-release $(HPOA_HPO_RELEASE) --cache-dir $(REPO_ROOT)/data/ontology \
	    --out-dir $(HPOA_OUT) $(HPOA_ARGS)

# ---------------------------------------------------------------------------
# profile-marks: the HPO-profile marks of a run, for the digest's `*` (inspect-topics
# --credited-file) and the browsable export's "HPO" badges (export-dag-gated reads
# <run>/profile_marks.tsv by itself). OFF-CLUSTER, no Spark, no YARN:
#   1. hpoa_profile_survey.py --emit-codes over Mondo's ROOT (MONDO:0000001 "disease":
#      the label subgraph is whole-Mondo, native_dag's parentless terms sit under it),
#      PUBLIC ontology files only (Mondo KGX, hp.obo, phenotype.hpoa; cached in
#      data/ontology) -> <run>/hpoa/profile_codes.tsv (node, HPO term, SNOMED code, neg);
#   2. hpo_profile_marks.py: one targeted `bq query` per 1000 codes (SNOMED -> 'Maps to'
#      -> standard Condition) -> <run>/profile_marks.tsv (mondo_id, concept_id, neg);
#   3. <run>/profile_marks.json names the HPO release / Mondo version / branch.
# Ontology mappings only: no patient data, no counts. The Mondo version is the run's
# (corpus_manifest.mondo_version), else HPOA_MONDO_VER. HPO stays pinned to
# HPOA_HPO_RELEASE (the last release whose hp.obo carries SNOMED xrefs, see above).
#   make profile-marks ID=174
#   make profile-marks ID=174 PROFILE_SURVEY_ARGS="--rollup"   # credit ancestors with descendants' profiles
HPOA_BRANCH_ALL      ?= MONDO:0000001
PROFILE_SURVEY_ARGS  ?=
PROFILE_RUN_DIR      ?= $(RUNS_DIR)/$(shell printf '%04d' $(ID))-*
profile-marks: $(WORKSPACE_ENV)
	@if [ -z "$(ID)" ] && [ "$(origin PROFILE_RUN_DIR)" != "command line" ]; then echo "ERROR: provide ID=N (or PROFILE_RUN_DIR=<dir>)"; exit 1; fi
	@set -e; RUN=""; N=0; \
	for d in $(PROFILE_RUN_DIR); do if [ -f "$$d/manifest.json" ]; then RUN="$$d"; N=$$((N+1)); fi; done; \
	if [ "$$N" != 1 ]; then echo "ERROR: $(PROFILE_RUN_DIR) matches $$N run dirs with a manifest.json; pass PROFILE_RUN_DIR=<exact dir>"; exit 1; fi; \
	MV=$$(python3 -c 'import json,sys; print((json.load(open(sys.argv[1])).get("corpus_manifest") or {}).get("mondo_version") or "")' "$$RUN/manifest.json"); \
	MV=$${MV:-$(HPOA_MONDO_VER)}; \
	echo "[profile-marks] $$RUN: Mondo $$MV, HPO $(HPOA_HPO_RELEASE), branch $(HPOA_BRANCH_ALL)"; \
	mkdir -p "$$RUN/hpoa"; \
	PYTHONPATH=$(REPO_ROOT)/analysis/cloud:$(REPO_ROOT)/charmpheno:$(REPO_ROOT)/spark-vi python3 $(REPO_ROOT)/analysis/cloud/hpoa_profile_survey.py \
	    --branch $(HPOA_BRANCH_ALL) --mondo-version "$$MV" \
	    --hpo-release $(HPOA_HPO_RELEASE) --cache-dir $(REPO_ROOT)/data/ontology \
	    --out-dir "$$RUN/hpoa" --emit-codes "$$RUN/hpoa/profile_codes.tsv" \
	    --emit-profile "$$RUN/hpoa/profile_terms.tsv" $(PROFILE_SURVEY_ARGS); \
	if [ "$$(wc -l < "$$RUN/hpoa/profile_codes.tsv")" -le 1 ]; then echo "ERROR: the survey emitted no profile codes under $(HPOA_BRANCH_ALL) (not a Disease-category root in Mondo $$MV?); retry with HPOA_BRANCH_ALL=MONDO:0700096 (human disease)"; exit 1; fi; \
	. ./$(WORKSPACE_ENV) && \
	python $(REPO_ROOT)/analysis/cloud/hpo_profile_marks.py --run-dir "$$RUN" \
	    --profile-codes "$$RUN/hpoa/profile_codes.tsv" --out "$$RUN/profile_marks.tsv"; \
	printf '{"hpo_release": "%s", "mondo_version": "%s", "branch": "%s", "survey_args": "%s"}\n' \
	    "$(HPOA_HPO_RELEASE)" "$$MV" "$(HPOA_BRANCH_ALL)" "$(PROFILE_SURVEY_ARGS)" > "$$RUN/profile_marks.json"; \
	echo "[profile-marks] wrote $$RUN/profile_marks.tsv (+ profile_marks.json); export-dag-gated picks it up"

# Build the E4 FIRST-ATTESTATION SIDECAR for a finished run's corpus (spec E4 /
# plan WP6, unit i). One full-history `condition_era` scan joined to the label
# code map, aggregated to `(person_id, node_cid) -> min(condition_era_start_date)`
# — the ONLY artifact in the repo carrying a POST-label-window date (windowing
# discards them; the cached bundle holds BOW vectors, not events). Writes two
# parquets under its OWN cache key (never the bundle key, so a bundle-key move
# does not orphan it): the per-(person, node) first-attestation frame and a
# per-person index/observation-end frame, plus conversion_sidecar.json in the run
# dir as the witness `diag-conversion-analysis` requires.
#
# It REBUILDS the Mondo label front end (minutes of BigQuery) because the code map
# is a by-product of the miss-only assemble closure and a cached corpus has none
# in hand — which is exactly why the result is cached rather than recomputed per
# analysis (ADR 0025's separate-rebuild-target pattern). A second run is a HIT and
# does nothing; --force rebuilds.
#
# Cluster-only (BigQuery). Example:
#   make build-conversion-sidecar ID=110
build-conversion-sidecar: zip cluster-overlay $(WORKSPACE_ENV)
	@if [ -z "$(ID)" ]; then echo "ERROR: provide ID=N"; exit 1; fi
	. ./$(WORKSPACE_ENV) && \
	PYTHONPATH=$(REPO_ROOT):$$PYTHONPATH spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 8g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP),$(CLUSTER_OVERLAY),$(REPO_ROOT)/analysis/cloud/conversion_sidecar.py \
	    $(REPO_ROOT)/analysis/cloud/conversion_sidecar.py \
	    --run-dir "$(RUNS_DIR)/$(shell printf '%04d' $(ID))-*" \
	    $(if $(DGR_SIDECAR_URI),--sidecar-uri $(DGR_SIDECAR_URI),) \
	    $(DGR_ARGS)

# Workup sidecar (exp 0167, spec 2026-10-28 workup-voi-design): every code first
# recorded in the year after each person's index, all corpus domains, keyed on its own
# (cdr, persons, index via the conversion sidecar, domains, window, source). Needs the
# run's conversion sidecar on this cluster (build-conversion-sidecar first). A HIT does
# nothing; --force rebuilds. Cluster-only (BigQuery).
#   make build-workup-sidecar ID=163
build-workup-sidecar: zip cluster-overlay $(WORKSPACE_ENV)
	@if [ -z "$(ID)" ]; then echo "ERROR: provide ID=N"; exit 1; fi
	. ./$(WORKSPACE_ENV) && \
	PYTHONPATH=$(REPO_ROOT):$$PYTHONPATH spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 8g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP),$(CLUSTER_OVERLAY),$(REPO_ROOT)/analysis/cloud/workup_sidecar.py \
	    $(REPO_ROOT)/analysis/cloud/workup_sidecar.py \
	    --run-dir "$(RUNS_DIR)/$(shell printf '%04d' $(ID))-*" \
	    $(if $(DGR_WORKUP_URI),--sidecar-uri $(DGR_WORKUP_URI),) \
	    $(DGR_ARGS)

# Print summary.md for an experiment (copy/paste back to chat)
summary:
	@if [ -z "$(ID)" ]; then echo "ERROR: provide ID=N"; exit 1; fi
	@cat $(RUNS_DIR)/$(shell printf '%04d' $(ID))-*/summary.md

# Print just the most-recent ## section of summary.md (everything from the
# last H2 heading to EOF). Useful when older sessions are already pasted and
# you only want the latest fit / eval / build block.
summary-tail:
	@if [ -z "$(ID)" ]; then echo "ERROR: provide ID=N"; exit 1; fi
	@awk '/^## /{buf=""} {buf=buf$$0"\n"} END{printf "%s",buf}' \
	    $(RUNS_DIR)/$(shell printf '%04d' $(ID))-*/summary.md

# Re-run eval only against an existing experiment's checkpoint; appends a
# timestamped ## Eval (NPMI) section to summary.md.
eval-exp: zip cluster-overlay $(WORKSPACE_ENV)
	. ./$(WORKSPACE_ENV) && \
	python $(REPO_ROOT)/scripts/run_experiment.py $(if $(ID),--id $(ID)) --eval-only --runs-dir $(RUNS_DIR)

# Build dashboard bundle for an experiment. With no ID, picks the most
# recent fit whose bundle is missing or older than the fit checkpoint.
# With ID=N, force-rebuilds the named experiment.
build-dashboard-exp: zip cluster-overlay $(WORKSPACE_ENV)
	. ./$(WORKSPACE_ENV) && \
	python $(REPO_ROOT)/scripts/run_experiment.py $(if $(ID),--id $(ID)) --build-only --runs-dir $(RUNS_DIR)

# Rebuild only the STM covariate cache for an experiment, without re-running
# the fit. Useful when iterating on covariate_formula: change the formula in
# the experiment frontmatter, then run this target to refresh the cache before
# the next `make exp EXP=N`.
#
# Usage:
#   make build-covariates EXP=NNNN
#   make build-covariates EXP=NNNN FORCE=1   # invalidate cache, force rebuild
build-covariates: zip cluster-overlay $(WORKSPACE_ENV)
ifndef EXP
	$(error EXP=NNNN required, e.g. make build-covariates EXP=0002)
endif
	. ./$(WORKSPACE_ENV) && \
	python $(REPO_ROOT)/scripts/run_experiment.py \
		--id $(EXP) --build-covariates-only --runs-dir $(RUNS_DIR) \
		$(if $(FORCE),--force-covariates)

lda-bq-fit-eval: zip $(WORKSPACE_ENV)
	@mkdir -p $(RUNS_DIR) && \
	if [ -n "$(RUN_ID)" ]; then \
	  RUN_ID_=$(RUN_ID); \
	else \
	  RUN_ID_=lda_$$(date +%Y%m%d_%H%M%S); \
	fi; \
	RUN_SAVE_DIR=$(RUNS_DIR)/$$RUN_ID_; \
	if [ -d "$$RUN_SAVE_DIR" ]; then \
	  echo "[fit-eval] RESUMING: RUN_ID=$$RUN_ID_  SAVE_DIR=$$RUN_SAVE_DIR"; \
	  RESUME_=$$RUN_SAVE_DIR; \
	else \
	  echo "[fit-eval] FRESH:    RUN_ID=$$RUN_ID_  SAVE_DIR=$$RUN_SAVE_DIR"; \
	  RESUME_=""; \
	fi; \
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(LDA_BQ_SCRIPT) \
	    --save-dir "$$RUN_SAVE_DIR" \
	    --resume-from "$$RESUME_" \
	    --save-interval $(SAVE_INTERVAL) \
	    --corpus-cache-uri "$(CORPUS_CACHE_URI)" \
	    --source-table condition_era \
	    --doc-unit patient_year \
	    --doc-min-length 20 \
	    --K 80 \
	    --subsampling-rate 0.2 \
	    --max-iter 20 \
	    --person-mod 10 \
	    --vocab-size 10000 \
	    --min-df 10 \
	    --tau0 64 \
	    --kappa 0.7 \
	    --print-topics-every 1 \
	    $(LDA_BQ_ARGS) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(EVAL_SCRIPT) \
	    --checkpoint "$$RUN_SAVE_DIR" \
	    $(EVAL_ARGS)

hdp-bq-fit-eval: zip $(WORKSPACE_ENV)
	@mkdir -p $(RUNS_DIR) && \
	if [ -n "$(RUN_ID)" ]; then \
	  RUN_ID_=$(RUN_ID); \
	else \
	  RUN_ID_=hdp_$$(date +%Y%m%d_%H%M%S); \
	fi; \
	RUN_SAVE_DIR=$(RUNS_DIR)/$$RUN_ID_; \
	if [ -d "$$RUN_SAVE_DIR" ]; then \
	  echo "[fit-eval] RESUMING: RUN_ID=$$RUN_ID_  SAVE_DIR=$$RUN_SAVE_DIR"; \
	  RESUME_=$$RUN_SAVE_DIR; \
	else \
	  echo "[fit-eval] FRESH:    RUN_ID=$$RUN_ID_  SAVE_DIR=$$RUN_SAVE_DIR"; \
	  RESUME_=""; \
	fi; \
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(HDP_BQ_SCRIPT) \
	    --save-dir "$$RUN_SAVE_DIR" \
	    --resume-from "$$RESUME_" \
	    --save-interval $(SAVE_INTERVAL) \
	    --corpus-cache-uri "$(CORPUS_CACHE_URI)" \
	    --source-table condition_era \
	    --doc-unit patient_year \
	    --doc-min-length 20 \
	    --K 10 \
	    --T 80 \
	    --gamma 5 \
	    --subsampling-rate 0.2 \
	    --max-iter 20 \
	    --person-mod 10 \
	    --vocab-size 10000 \
	    --min-df 10 \
	    --tau0 64 \
	    --kappa 0.7 \
	    --print-topics-every 1 \
	    $(HDP_BQ_ARGS) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(EVAL_SCRIPT) \
	    --checkpoint "$$RUN_SAVE_DIR" \
	    --model-class hdp \
	    $(EVAL_ARGS)

#		--no-optimize-corpus-concentration \

# LDA fit + eval on the first-cancer-year cohort. Same scaffolding as
# lda-bq-fit-eval (auto-generates a timestamped RUN_ID, resumes if the
# dir exists, writes under $(RUNS_DIR)) but pins the cohort/doc-unit
# combination required for the post-dx-year semantics:
#   --cohort first_cancer_year   (descendants of SNOMED 443392 minus NMSC + in-situ)
#   --source-table condition_era (cohort window uses era_start dates)
#   --doc-unit patient           (one doc per patient's post-dx year;
#                                 NOT patient_year, which would split a
#                                 patient's year across calendar boundaries)
#   --doc-min-length 20          (per project convention)
# RUN_ID prefix is `cancer_lda_` so artifacts are easy to find vs the
# baseline LDA runs.
lda-bq-fit-eval-cancer: zip $(WORKSPACE_ENV)
	@mkdir -p $(RUNS_DIR) && \
	if [ -n "$(RUN_ID)" ]; then \
	  RUN_ID_=$(RUN_ID); \
	else \
	  RUN_ID_=cancer_lda_$$(date +%Y%m%d_%H%M%S); \
	fi; \
	RUN_SAVE_DIR=$(RUNS_DIR)/$$RUN_ID_; \
	if [ -d "$$RUN_SAVE_DIR" ]; then \
	  echo "[fit-eval] RESUMING: RUN_ID=$$RUN_ID_  SAVE_DIR=$$RUN_SAVE_DIR"; \
	  RESUME_=$$RUN_SAVE_DIR; \
	else \
	  echo "[fit-eval] FRESH:    RUN_ID=$$RUN_ID_  SAVE_DIR=$$RUN_SAVE_DIR"; \
	  RESUME_=""; \
	fi; \
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(LDA_BQ_SCRIPT) \
	    --save-dir "$$RUN_SAVE_DIR" \
	    --resume-from "$$RESUME_" \
	    --save-interval $(SAVE_INTERVAL) \
	    --corpus-cache-uri "$(CORPUS_CACHE_URI)" \
	    --cohort first_cancer_year \
	    --source-table condition_era \
	    --doc-unit patient \
	    --doc-min-length 20 \
	    --K 40 \
	    --subsampling-rate 0.2 \
	    --max-iter 150 \
	    --person-mod 1 \
	    --vocab-size 10000 \
	    --min-df 10 \
	    --tau0 64 \
	    --kappa 0.7 \
	    --print-topics-every 1 \
	    $(LDA_BQ_ARGS) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(EVAL_SCRIPT) \
	    --checkpoint "$$RUN_SAVE_DIR" \
	    $(EVAL_ARGS)


# LDA fit + eval on the first-dementia-year cohort. Mirrors the cancer
# target above (auto RUN_ID, resume support, K=40 default) but pins:
#   --cohort first_dementia_year   (descendants of SNOMED 4182210)
#   --source-table condition_era   (cohort window uses era_start dates)
#   --doc-unit patient             (one doc per patient's post-dx year)
#   --doc-min-length 20            (per project convention)
# RUN_ID prefix is `dementia_lda_` so artifacts are easy to identify.
#
# Dementia cohort note: all-cause (AD + vascular + DLB + FTD + NOS). On
# first run, sanity-check person count vs expectation (dementia is much
# rarer in incidence than cancer; expect thousands rather than tens of
# thousands of qualifying persons in AoU full-cohort).
lda-bq-fit-eval-dementia: zip $(WORKSPACE_ENV)
	@mkdir -p $(RUNS_DIR) && \
	if [ -n "$(RUN_ID)" ]; then \
	  RUN_ID_=$(RUN_ID); \
	else \
	  RUN_ID_=dementia_lda_$$(date +%Y%m%d_%H%M%S); \
	fi; \
	RUN_SAVE_DIR=$(RUNS_DIR)/$$RUN_ID_; \
	if [ -d "$$RUN_SAVE_DIR" ]; then \
	  echo "[fit-eval] RESUMING: RUN_ID=$$RUN_ID_  SAVE_DIR=$$RUN_SAVE_DIR"; \
	  RESUME_=$$RUN_SAVE_DIR; \
	else \
	  echo "[fit-eval] FRESH:    RUN_ID=$$RUN_ID_  SAVE_DIR=$$RUN_SAVE_DIR"; \
	  RESUME_=""; \
	fi; \
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(LDA_BQ_SCRIPT) \
	    --save-dir "$$RUN_SAVE_DIR" \
	    --resume-from "$$RESUME_" \
	    --save-interval $(SAVE_INTERVAL) \
	    --corpus-cache-uri "$(CORPUS_CACHE_URI)" \
	    --cohort first_dementia_year \
	    --source-table condition_era \
	    --doc-unit patient \
	    --doc-min-length 20 \
	    --K 40 \
	    --subsampling-rate 0.2 \
	    --max-iter 150 \
	    --person-mod 1 \
	    --vocab-size 10000 \
	    --min-df 10 \
	    --tau0 64 \
	    --kappa 0.7 \
	    --print-topics-every 1 \
	    $(LDA_BQ_ARGS) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=4 \
	    --conf spark.executor.memory=6g \
	    --conf spark.executor.memoryOverhead=2g \
	    --conf spark.python.worker.memory=2g \
	    --conf spark.task.maxFailures=8 \
	    --conf spark.excludeOnFailure.enabled=true \
	    --py-files $(SPARK_VI_ZIP),$(CHARMPHENO_ZIP) \
	    $(EVAL_SCRIPT) \
	    --checkpoint "$$RUN_SAVE_DIR" \
	    $(EVAL_ARGS)


inspect:
	python $(INSPECT_SCRIPT) $(INSPECT_ARGS)

smoke-dataproc: zip
	@test -n "$(CLUSTER)" || { echo "ERROR: set CLUSTER=<name>"; exit 1; }
	@test -n "$(REGION)"  || { echo "ERROR: set REGION=<region>"; exit 1; }
	@test -n "$(BUCKET)"  || { echo "ERROR: set BUCKET=<bucket-name>"; exit 1; }
	gsutil cp $(SPARK_VI_ZIP) gs://$(BUCKET)/smoke/spark_vi.zip
	gsutil cp $(SCRIPT)       gs://$(BUCKET)/smoke/$(SCRIPT)
	gcloud dataproc jobs submit pyspark \
	    gs://$(BUCKET)/smoke/$(SCRIPT) \
	    --project=$(PROJECT) \
	    --cluster=$(CLUSTER) \
	    --region=$(REGION) \
	    --py-files=gs://$(BUCKET)/smoke/spark_vi.zip

# BLAS thread probe (scoping report WP6): times the DAG-gated per-document CAVI on
# every executor core at once under three thread settings (Spark's, 1, the library
# default) on SYNTHETIC data, with 0175/0176's executor geometry. About a minute.
# Writes <RUNS_DIR>/blas_probe_<timestamp>.md.
#   make blas-probe
BLAS_PROBE_ARGS ?=
blas-probe: zip $(WORKSPACE_ENV)
	. ./$(WORKSPACE_ENV) && \
	spark-submit \
	    --master yarn \
	    --deploy-mode client \
	    --driver-memory 4g \
	    --conf spark.executor.cores=2 \
	    --conf spark.executor.memory=8g \
	    --conf spark.executor.memoryOverhead=3g \
	    --conf spark.dynamicAllocation.enabled=false \
	    --conf spark.executor.instances=20 \
	    --conf spark.dataproc.listeners= \
	    --py-files $(SPARK_VI_ZIP) \
	    $(REPO_ROOT)/analysis/cloud/blas_probe.py \
	    --out "$(RUNS_DIR)/blas_probe_$$(date +%Y%m%d_%H%M).md" \
	    $(BLAS_PROBE_ARGS)
