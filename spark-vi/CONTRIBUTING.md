# Contributing to spark-vi

Thank you for your interest. Bug reports, questions, documentation fixes and code are
all welcome.

## Reporting a problem or asking a question

Open an [issue](https://github.com/oneilsh/spark-vi/issues). For a bug, include the
spark-vi, pyspark, Python and Java versions, the smallest code that reproduces it, and
the full traceback. For a question about a model's behaviour, a description of the data
(sizes, vocabulary, number of topics) helps.

## Development setup

```bash
git clone https://github.com/oneilsh/spark-vi
cd spark-vi
pip install -e ".[dev]"        # add ",docs" to build the documentation
```

Spark needs a Java runtime; Java 17 works with every supported pyspark.

## Tests

| tier | command | what | time |
|---|---|---|---|
| unit | `pytest tests` | everything not marked `slow` or `cluster`: NumPy and Python | seconds |
| integration | `pytest tests -m "not cluster"` | + `slow`: local Spark, simulator fits, engine agreement | about an hour |
| cluster | `pytest tests -m cluster` | needs a real cluster | manual |

Any test that uses the `spark` fixture is marked `slow` automatically, so a new Spark
test never lands in the unit tier. A NumPy-only test that takes more than about 0.3 s
gets `@pytest.mark.slow` explicitly. A change to `spark_vi.core`, or to a model's
`local_update` / `update_global`, should also pass the integration tier: the
engine-agreement tests live there.

CI runs the unit tier on Python 3.10-3.13 and pyspark 3.5 and latest, plus a Spark
smoke set, on every pull request; the full integration tier runs nightly.

## Documentation

```bash
mkdocs serve          # http://127.0.0.1:8000
mkdocs build --strict
```

Docstrings render in the API reference (Google style). For non-obvious math, say why
the formula takes its shape, not just what it computes. Code shown in the docs lives in
`examples/` and is run by `tests/test_examples.py`.

## Changes

- Keep a pull request to one change, with tests.
- Add a line to the `Unreleased` section of `CHANGELOG.md` for anything user-visible.
- A change to the public API (the names the packages export in `__all__`, pinned by
  `tests/test_public_api.py`) needs a CHANGELOG entry; while at 0.x, breaking changes
  are allowed but are always listed.
- A design decision worth recording gets a note in `docs/design/`.

## How pull requests are handled

spark-vi is developed in this repository: changes go through pull requests, and
issues track what is planned. Until December 2026 it was developed inside a larger
research repository; that history is summarized in the review log and the changelog.

## Code walkthroughs

Alongside pull-request review, the maintainer periodically does a guided walkthrough
of a part of the package: reading the code bottom-up, with an agent explaining it and the
maintainer questioning it. Fixes found during the reading ship as part of the review.
Each walkthrough is recorded as a dated entry at the top of the
[review log](docs/review-log.md): what was reviewed, what shipped, which existing bugs
were caught, and what was parked. An entry is a human sign-off, so it is written only
for a walkthrough the maintainer led, never for a build, a test run or an automated
review.

## Conduct

This project follows a [code of conduct](CODE_OF_CONDUCT.md).
