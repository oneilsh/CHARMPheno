# Saving, checkpoints and resume

## One format for results and checkpoints

A fit returns a `VIResult`: the global parameters, the ELBO trace, the iteration count,
whether it converged, diagnostic traces and metadata. `spark_vi.io.save_result` writes
it as a directory:

```text
<dir>/
  manifest.json            # everything but the arrays; names the params directory
  params_<n>_<random>/     # one .npy per global parameter
    traces/                # array-valued diagnostic traces, if any
```

It is plain JSON and `.npy`: readable with numpy alone, no pickle. `load_result`
reads it back. The same directory serves as a training checkpoint
(`VIConfig.checkpoint_dir`), so any checkpoint can be loaded, inspected, or resumed with
`fit(..., resume_from=dir)`.

Paths can be local or any Hadoop filesystem URI (`hdfs://`, `gs://`, `s3a://`); a
non-local URI needs an active SparkContext.

## Crash safety

A checkpoint is rewritten while training runs, and its arrays can be hundreds of MB. A
process killed during a save must leave the previous checkpoint loadable. So every save
writes its arrays into a fresh `params_<n>_<random>/` directory and then replaces the
small manifest that names it. The manifest is replaced atomically: a temporary file and
a rename, locally and on HDFS; a direct write on an object store, where one object is
all-or-nothing. Only then are the previous directories removed. See the design note on
[persistence](../design/persistence.md).

## MLlib stages

The MLlib models save with MLlib's own persistence:

```python
model.save(path)                       # refuses an existing path
model.write().overwrite().save(path)
OnlineLDAModel.load(path)
```

The layout is `<path>/metadata/` (the Params, in MLlib's format) and `<path>/result/`
(the `VIResult`), so a fitted model also works inside a saved `PipelineModel`. The
estimators take checkpointing Params as well (`saveInterval`, `saveDir`, `resumeFrom`).
spark-vi writes MLlib's metadata itself rather than through pyspark's private API, so
saved models do not depend on pyspark internals.
