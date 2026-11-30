# Persistence

## Context

A fit produces a `VIResult`: the global parameters, the ELBO trace, the iteration
count, a convergence flag, metadata and per-iteration diagnostic traces. Long fits
also need checkpoints to survive a lost driver. A completed result and an
in-progress checkpoint hold the same information and differ only in whether the fit
has finished, so two formats for them would drift for no reason. A checkpoint is also
rewritten every few iterations, its arrays can run to hundreds of MB, and a process
killed mid-save must leave the previous checkpoint loadable, on a local disk, on
HDFS, and on an object store.

## Decision

**One format, one pair of functions.** `save_result(result, path)` and
`load_result(path)` in `spark_vi.io.export` serve completed results and checkpoints
alike. On disk: `manifest.json` (everything except the arrays) and a parameter
directory with one `.npy` per entry of `global_params`. A parameter that is itself a
dict of arrays is written one file per key. Scalar diagnostic traces go inline in the
manifest; vector traces go to `traces/<name>.npy`. The manifest carries a
`format_version`, and `load_result` refuses versions it does not know. Parameter arrays load
with `allow_pickle=False`; `save_result` refuses a parameter that would only save as a
pickled object array.

**Checkpoint and resume.** `VIConfig.checkpoint_dir` and `checkpoint_interval` are
set together or not at all. The loop saves every `checkpoint_interval` iterations,
overwriting the previous checkpoint, and saves once more before it returns, so the
directory always holds the final state. `fit(..., resume_from=path)` loads a result,
uses its parameters instead of `initialize_global`, continues the step-size counter,
the ELBO and diagnostic traces and the sample-seed stream, and runs
`max_iterations` more iterations. Models contribute shape constants through
`get_metadata()`; the loop adds `model_class`.

**Crash-safe saves.** Every save writes its arrays into a fresh
`params_<n_iterations>_<random>/` directory, never renamed or overwritten. It then
replaces `manifest.json`, which names that directory, and only then removes the
superseded directories. The manifest is replaced through `spark_vi.io.fs.replace_bytes`:

- local paths: a temporary file and `os.replace`;
- HDFS and other non-object-store Hadoop filesystems: a temporary file and one
  `FileContext.rename(..., OVERWRITE)`, because HDFS `create` truncates first and a
  crash mid-write would leave an empty manifest;
- object stores: a direct overwrite, since an object becomes visible only when its
  upload completes.

Any path may be a local path or a Hadoop-filesystem URI the running SparkContext can
reach; local I/O stays plain Python.

## Alternatives considered

- **Separate checkpoint and export formats.** The schemas differed only in fields
  `VIResult` already has.
- **Rename every file into place, manifest last.** A crash during the renames leaves a
  manifest from one iteration over arrays from another, and on a FUSE-mounted bucket
  each rename is a copy of hundreds of MB, so the window is long.
- **Versioned manifests, newest wins.** No rename at all, but every reader would have
  to choose a manifest.
- **Keep every checkpoint.** Recovery needs only the latest; a caller who wants
  history can save to distinct paths.
- **Auto-resume when the checkpoint directory is not empty.** It would continue a fit
  the user meant to start fresh; resume is explicit.

## Consequences

- A result directory is self-describing and readable with NumPy and a JSON parser.
- Readers must go through `load_result`; the parameter directory's name is in the
  manifest. Directories in the older fixed `params/` layout still load, and the next
  save into one removes it.
- An exception in the fit loop ends without a final save; the last interval
  checkpoint stands.
- `metadata["checkpoint"]` marks interval saves; to tell a finished fit, read
  `converged` and the iteration count, not that flag.
- The MLlib stages wrap this format: a saved stage holds Params metadata plus a
  `result/` directory in this layout ([MLlib stages](mllib-stages.md)). Their
  `saveDir` / `saveInterval` / `resumeFrom` Params map to the fields above; they are
  not called `checkpoint*` because MLlib's `checkpointInterval` means RDD-lineage
  checkpointing.
