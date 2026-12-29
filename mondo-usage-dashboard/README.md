# Mondo EHR-usage dashboard (retired)

The "All of Us on Mondo" usage dashboard that used to live here, at
`https://oneilsh.github.io/CHARMPheno/mondo-aou-usage/`, moved to its own repository,
[oneilsh/aou-on-mondo](https://github.com/oneilsh/aou-on-mondo), which carries the
current mapping methods. It is published at
<https://oneilsh.github.io/aou-on-mondo/>.

All that remains here is `index.html`, a redirect page. `.github/workflows/dashboard.yml`
serves it at the old address so existing links still work.

Retired 2026-12-29. These were removed at the same time: the dashboard page, its
payloads (`mondo_usage.json`, `hpo_usage.json`, `mondo_usage.sample.json`), the export
driver `analysis/cloud/mondo_usage_cloud.py` and the two modules only it imported
(`anchor_selection_cloud.py`, `mondo_to_omop_mapping.py`), their tests, and the
`mondo_usage` model class in `scripts/run_experiment.py`. The experiment records
(`docs/experiments/0105`–`0109`, `0120`–`0122`) and their specs and plans stay as
history; they can no longer be run from this repository.
