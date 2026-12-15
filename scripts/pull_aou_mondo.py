#!/usr/bin/env python3
"""Refresh the vendored copy of `aou_mondo` (the Mondo -> OMOP mapping) from aou-on-mondo.

The mapping is developed at github.com/oneilsh/aou-on-mondo (plan
docs/superpowers/plans/2026-12-15-aou-mondo-labels-plan.md, WP1). CHARMPheno carries a
copy of its `aou_mondo` package at `charmpheno/aou_mondo/`, beside `charmpheno/charmpheno/`,
so it ships in `charmpheno.zip` on every `--py-files` path. The copy is pinned to one
commit, recorded in `charmpheno/aou_mondo/VENDORED_FROM`. Change the mapping upstream, then
pull:

    python scripts/pull_aou_mondo.py --public ../aou-on-mondo --ref claude/cool-goodall-6tpuld
    python scripts/pull_aou_mondo.py --public ../aou-on-mondo --ref e6cdbf1 --dry-run

It refuses a dirty `charmpheno/aou_mondo/`, replaces the package with the public tree's
(Python files only), and prints the identity it carries (`GUARD_VERSION`). The DAG-gated
label path keys its caches on that identity and the vendored commit, so a pull that
changes either is a cache drop: name it in the commit.
"""
from __future__ import annotations

import argparse
import datetime
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEST = REPO_ROOT / "charmpheno" / "aou_mondo"
STAMP = "VENDORED_FROM"


def _git(cwd, *args) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def resolve(public: Path, ref: str) -> str:
    _git(public, "fetch", "-q", "origin", "+refs/heads/*:refs/remotes/origin/*")
    for cand in (f"origin/{ref}", ref):
        r = subprocess.run(["git", "rev-parse", "-q", "--verify", f"{cand}^{{commit}}"],
                           cwd=public, capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout.strip()
    sys.exit(f"{ref!r} is not a branch, tag or commit of {public}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--public", type=Path, required=True,
                    help="a clone of github.com/oneilsh/aou-on-mondo")
    ap.add_argument("--ref", default="main", help="branch, tag or commit to vendor")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    if DEST.exists() and _git(REPO_ROOT, "status", "--porcelain", "--",
                              str(DEST.relative_to(REPO_ROOT))).strip():
        sys.exit(f"{DEST.relative_to(REPO_ROOT)} has uncommitted changes: commit or "
                 "discard them first")
    sha = resolve(a.public, a.ref)
    files = [f for f in _git(a.public, "ls-tree", "-r", "--name-only", sha,
                             "aou_mondo").split() if f.endswith(".py")]
    if not files:
        sys.exit(f"no aou_mondo/*.py at {sha}")
    ident = _git(a.public, "show", f"{sha}:aou_mondo/identity.py")
    guard = next((ln.split("=", 1)[1].strip().strip('"') for ln in ident.splitlines()
                  if ln.startswith("GUARD_VERSION")), "?")
    print(f"[pull] aou-on-mondo {a.ref} = {sha[:12]}: {len(files)} files, {guard}")
    if a.dry_run:
        return 0
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)
    for f in files:
        out = DEST / Path(f).relative_to("aou_mondo")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(_git(a.public, "show", f"{sha}:{f}"))
    today = datetime.date.today().isoformat()
    (DEST / STAMP).write_text(
        f"https://github.com/oneilsh/aou-on-mondo {a.ref} {sha}\n"
        f"pulled {today} by scripts/pull_aou_mondo.py; {guard}; do not edit "
        f"charmpheno/aou_mondo/ here: change it upstream and pull\n")
    print(f"[pull] wrote {DEST.relative_to(REPO_ROOT)}; commit it as a cache drop if the "
          f"commit or guard version changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
