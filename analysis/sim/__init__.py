"""A realistic simulator for the DAG-gated LDA's leaves-first gate schedule.

Compares background timing x open-time seed rule on synthetic corpora whose structure
comes from public sources (the AllOfUs-on-Mondo usage export and the Hugging Face LDA
topics) and whose answer is known per token. Spec:
docs/superpowers/specs/2026-12-26-realistic-gate-schedule-simulator-design.md; plan:
docs/superpowers/plans/2026-12-26-realistic-sim-plan.md.

- `world`: inputs (fetched into `data/cache/`, never committed), the sub-DAG, planted
  node topics and the corpus with per-token sources.

Depends on numpy, pandas and spark-vi (`spark_vi.dag`, `spark_vi.models.topic`).
Nothing in charmpheno or the cloud drivers depends on it.
"""
