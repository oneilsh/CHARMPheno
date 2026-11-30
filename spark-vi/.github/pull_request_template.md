**What this changes and why**

**How it was tested**
- [ ] `pytest tests` (unit tier)
- [ ] `pytest tests -m "not cluster"` (needed for changes to `spark_vi.core` or a model's `local_update` / `update_global`)

**Checklist**
- [ ] a CHANGELOG entry under `Unreleased` for anything user-visible
- [ ] docs updated (docstrings, `docs/`) where behaviour changed
