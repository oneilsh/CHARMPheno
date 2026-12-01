#!/usr/bin/env python3
"""Refresh the vendored copy of spark-vi from its public repository.

Since 2026-12-01 spark-vi is developed at github.com/oneilsh/spark-vi (spec
docs/superpowers/specs/2026-11-30-spark-vi-public-release.md, D1, flipped early for
JOSS's open-development record). CHARMPheno carries a copy at `spark-vi/`, pinned to
one public commit recorded in `spark-vi/VENDORED_FROM`. A change to spark-vi is made
upstream (a pull request there), then pulled here:

    python scripts/pull_spark_vi.py --public ../spark-vi --ref main
    python scripts/pull_spark_vi.py --public ../spark-vi --ref v0.2.0 --dry-run

It refuses a dirty `spark-vi/`, replaces every file the public tree has, keeps the
monorepo-only ones (`probes/`, `poetry.lock`, `VENDORED_FROM`), and warns when
`spark_vi/dag/ops.py` changes: that module is source-hashed into the case-finding
cache keys (AGENTS.md, "cache-key landmine"), so such a pull is an announced cache
drop with the tripwires re-pinned in the same commit.
"""
from __future__ import annotations

import argparse
import datetime
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG = REPO_ROOT / "spark-vi"
MONOREPO_ONLY = {"probes", "poetry.lock", "VENDORED_FROM"}
HASHED = "spark_vi/dag/ops.py"


def _git(cwd, *args) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--public", type=Path, required=True,
                    help="a clone of github.com/oneilsh/spark-vi")
    ap.add_argument("--ref", default="main", help="branch, tag or commit to vendor")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    if _git(REPO_ROOT, "status", "--porcelain", "--", "spark-vi").strip():
        sys.exit("spark-vi/ has uncommitted changes: commit or discard them first")
    _git(a.public, "fetch", "-q", "--tags", "--force", "origin",   # GitHub tags win
         "+refs/heads/*:refs/remotes/origin/*")
    sha = ""
    for cand in (f"origin/{a.ref}", a.ref):            # a branch, else a tag or commit
        r = subprocess.run(["git", "rev-parse", "-q", "--verify", f"{cand}^{{commit}}"],
                           cwd=a.public, capture_output=True, text=True)
        if r.returncode == 0:
            sha = r.stdout.strip()
            break
    if not sha:
        sys.exit(f"{a.ref}: not a branch, tag or commit of {a.public}")
    files = [f for f in _git(a.public, "ls-tree", "-r", "--name-only", sha).splitlines() if f]

    old_ops = (PKG / HASHED).read_bytes() if (PKG / HASHED).exists() else b""
    new_ops = _git(a.public, "show", f"{sha}:{HASHED}").encode()
    print(f"vendoring oneilsh/spark-vi {a.ref} = {sha[:12]}: {len(files)} files")
    if old_ops != new_ops:
        print(f"WARNING: {HASHED} changes: this pull drops the case-finding caches; "
              "re-pin tests/scripts/test_case_finding_cache_mondo.py in the same commit")
    if a.dry_run:
        return 0

    for entry in PKG.iterdir():
        if entry.name in MONOREPO_ONLY:
            continue
        shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
    for f in files:
        dest = PKG / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(subprocess.run(["git", "show", f"{sha}:{f}"], cwd=a.public,
                                        capture_output=True, check=True).stdout)
    (PKG / "VENDORED_FROM").write_text(
        f"https://github.com/oneilsh/spark-vi {a.ref} {sha}\n"
        f"pulled {datetime.date.today().isoformat()} by scripts/pull_spark_vi.py; do not "
        "edit spark-vi/ here: change it upstream and pull\n")
    print("done: review `git status`, run the tests, and commit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
