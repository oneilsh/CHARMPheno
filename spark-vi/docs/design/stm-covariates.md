# STM covariates

## Context

The [STM](stm.md) needs a design matrix $X$ ($D \times P$). Three kinds of user want
to supply it differently: from NumPy, as a design matrix they built; from a Spark
pipeline that already produces a covariate vector column (`StringIndexer`,
`OneHotEncoder`, `VectorAssembler`); or as an R-style formula, as in R's `stm`
package (`~ age + sex + cohort + sex:cohort`), with dummy coding, interactions and
reference levels handled for them. The corpus is distributed, so whatever encodes the
covariates must not need the whole table on the driver. A fitted model must also
encode new rows exactly as at fit time, and be saved without pickling.

## Decision

**Three layers.** The engine, `OnlineSTM`, takes `STMDocument` rows with a numeric
covariate vector and knows only $P$. The MLlib stage `OnlineSTMEstimator` reads
covariates from columns of its input DataFrame in one of two ways:
- a pre-built vector column with its term names (`covariatesCol`, `covariateNames`);
- a formula over the DataFrame's columns (`covariateFormula`), through `formulaic`,
  an optional dependency (`pip install spark-vi[formula]`).

There is no separate covariate DataFrame or join key: the caller joins first.

**formulaic**, not `pyspark.ml.feature.RFormula` or `patsy`. RFormula's grammar
lacks `I(...)` and explicit reference levels (`C(x, contr.treatment(reference=...))`),
and Spark owns it. patsy is no longer actively developed; formulaic is its maintained
successor.

**Categorical levels are discovered with Spark (the schema-frame).** A variable is
categorical when it is the first argument of a `C(...)`, a string or boolean column,
or listed in `categoricalCols`. For each, the estimator bounds the cardinality with
`approxCountDistinct` (failing above `maxLevels`, default 10,000, with a pointer to
binning), then collects the distinct levels and sorts them. It builds a small pandas
frame holding every level of every categorical at least once, with placeholder values
for continuous columns, and fits the formula on that frame. formulaic records the
levels; the fitted spec no longer depends on the data, and each partition encodes its
own rows with it. After fitting, the estimator checks that the spec learned nothing
but the seeded levels; anything else would have been learned from placeholder values.

**What the formula supports.** Categoricals with dummy coding, continuous terms,
interactions, intercept control (`~ 0 + ...`), row-wise transforms in `I(...)`, and
explicit reference levels. Rejected at fit time, with the workaround in the message:
- splines (`bs`, `ns`, `cr`): knot placement depends on the data; bin the variable
  or precompute the basis columns;
- standardization (`scale`, `center`, `standardize`): center and scale upstream.

**Rows and levels.** A row with a null in any formula column is dropped at fit (the
count is logged) and gets a null at transform. A level the fit never saw fails the
transform rather than being silently encoded as the reference level.

**No pickle in a saved model.** The spec was fitted on the schema-frame alone, so the
formula plus that frame is its whole learned state. `covariate_spec.json` stores the
formula, the frame (column order, dtypes, values) and the design-column names;
`load` refits the formula on the stored frame and refuses a result whose columns
differ. A loaded model encodes any row identically to the fitted one, unseen levels
included (tested).

## Alternatives considered

- **formulaic in the engine.** The engine would gain a DataFrame-library dependency
  that NumPy users do not need.
- **Formula support only in an application package.** Every other Spark user would
  rebuild it.
- **Hand formulaic a sample of the corpus.** A sample can miss rare levels, and its
  size becomes a knob with an opaque effect on $\Gamma$.
- **Rewrite the formula's syntax tree** to inject levels. It depends on formulaic's
  internals.
- **Pickle the formulaic spec.** Not a portable format, unsafe to load from an
  untrusted file, and formulaic has no other serialization.
- **Persist formulaic's internal encoder state field by field.** Internal, and it
  holds contrast objects.

## Consequences

- The supported formula surface is part of the public API and must be documented as
  such.
- Discovery costs one approximate count and one distinct query per categorical column
  at the start of the fit.
- Splines could be added by computing knots with `approxQuantile` and writing them
  into the formula before fitting the spec; that is not built.
- With gating, the group variable must not appear in the formula ([STM](stm.md)).
