# 0058 — One crash-safe save scheme for local and remote results

**Status:** Accepted
**Date:** 2026-11-30
**Supersedes:** the local half of the save scheme from code review B1 (2026-11-13, in
`spark_vi.io.export.save_result`): stage every file under `.tmp`, then rename each
into place, manifest last.

## Context

Split scoping report WP4. A VIResult directory is also the resume checkpoint,
rewritten every `checkpoint_interval` iterations, and its arrays run to hundreds of
MB. A process killed mid-save must leave the previous checkpoint loadable. Before
this change there were two schemes, each with a gap:
- **Local:** every file was renamed into place, manifest last. A crash during the
  renames left a manifest from one iteration over arrays from another. On a
  FUSE-mounted bucket (our workspace disk), each rename is a copy of hundreds of MB,
  so that window was long.
- **Remote:** a fresh params directory, then the manifest written in place. On HDFS,
  `create` truncates first, so a crash during that small write left an empty
  manifest and an unloadable checkpoint.

## Decision

1. Every save, local or remote, writes its arrays into a fresh
   `params_<n_iterations>_<random>/` directory, never renamed or overwritten. It then
   replaces `manifest.json`, which names that directory (`params_dir`), and only then
   removes the superseded directories.
2. The manifest goes through `fs.replace_bytes`:
   - **local:** a temp file and `os.replace`;
   - **HDFS (and any non-object-store Hadoop filesystem):** a temp file and
     `FileContext.rename(..., OVERWRITE)`, one namenode operation;
   - **object stores:** a direct overwrite, since one object is all-or-nothing there.
3. `load_result` still reads directories in the old local layout (`params/`, no
   `params_dir`), and the next save into such a directory removes it.

## Alternatives considered

- **Keep the local rename scheme:** its window grows with the arrays, and it is long
  on a FUSE-mounted bucket.
- **Versioned manifests (`manifest_<n>.json`, newest wins):** no rename at all, but
  every reader would have to choose a manifest, a format change for one small file.
- **A fixed `params/` directory for final exports only:** that would bring back two
  schemes, and a checkpoint and a final export are the same directory.

## Consequences

- A saved directory's params folder is named by its manifest. Readers go through
  `load_result`, and nothing in the repository read `params/` directly except two
  drivers, which put their extra `correlation.npy` there. It now sits next to the
  manifest.
- Saving no longer renames anything but the manifest, which is what the workspace
  disk can do.
