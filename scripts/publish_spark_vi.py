#!/usr/bin/env python3
"""Publish `spark-vi/` from this monorepo to its public repository as a snapshot.

spark-vi is developed here, at `CHARMPheno/spark-vi/`, and published to
`oneilsh/spark-vi` as one commit per release (spec
`docs/superpowers/specs/2026-11-30-spark-vi-public-release.md`, D1-D2, R1). The
public repository is never edited by hand until the link is reversed at the JOSS
submission, so a snapshot can replace its tree wholesale.

    # what would change, nothing written:
    python scripts/publish_spark_vi.py stage --public ../spark-vi --dry-run
    # write the snapshot into the checkout, check it, commit and tag it:
    python scripts/publish_spark_vi.py stage --public ../spark-vi
    # push the commit and the tag (a separate, explicit step):
    python scripts/publish_spark_vi.py push --public ../spark-vi

`stage`:
1. refuses when `spark-vi/` has uncommitted changes (the snapshot must be a
   monorepo commit, named in the snapshot's message), or when the public checkout
   holds commits this script did not make (a snapshot would overwrite them) or local
   changes;
2. builds the snapshot in a temporary directory from the files git tracks under
   `spark-vi/`, restricted to `ALLOWLIST` (so `probes/`, `dist/` and caches never
   leave);
3. runs the leak check (`LEAK_PATTERNS`, minus `scripts/publish_spark_vi_allow.txt`):
   no CHARMPheno design-record references and no clinical or workspace identifiers;
4. builds the wheel and runs the unit tier on the snapshot (skippable for tests);
5. replaces the public checkout's tree with the snapshot and commits it with a
   `Published-From:` trailer, then tags `v<version>` from `pyproject.toml`.
`push` pushes the branch and the tag.

The `Published-From:` trailer is how the script recognises its own commits.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_DIR = "spark-vi"
BRANCH = "main"
TRAILER = "Published-From:"            # + the monorepo commit; names no repository
ATTRIBUTION = ("Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
               "Claude-Session: https://claude.ai/code/session_019K2iN9nZNuZUzMV1pczi96")
ALLOW_FILE = Path(__file__).with_name("publish_spark_vi_allow.txt")

# GitHub refuses workflow files (.github/workflows/) pushed by an app without the
# separate "workflows" permission, which this setup's app does not have. So the
# workflows are maintained on the public side: a snapshot never copies them and never
# removes them, a public commit that changes only them is accepted, and `stage` says
# when the monorepo's copies (the source of truth) differ from the public ones.
WORKFLOWS = ".github/workflows/"

# Top-level entries of spark-vi/ that are published (spec R1.1). Anything else
# (probes/, dist/, poetry.lock) stays in the monorepo.
ALLOWLIST = (
    "spark_vi", "tests", "docs", "examples", "benchmarks", ".github",
    "pyproject.toml", "README.md", "LICENSE", "CHANGELOG.md", "CITATION.cff",
    "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "mkdocs.yml", "Makefile", ".gitignore",
)

# What must not reach the public repository (spec R1.3, R4): references to
# CHARMPheno's design records, which do not exist there, and clinical or workspace
# identifiers.
LEAK_PATTERNS = {
    "ADR reference": re.compile(r"\bADRs? ?\d{2,4}\b"),
    "CHARMPheno docs path": re.compile(
        r"docs/(decisions|architecture|experiments|insights|reports|superpowers)\b"
        r"|RISKS_AND_MITIGATIONS|SPARK_VI_FRAMEWORK|TOPIC_STATE_MODELING|LABEL_RULES"
        r"|META_process|REVIEW_LOG|AGENTS\.md|CLAUDE\.md"),
    "experiment number": re.compile(r"\b[Ee]xp(eriment)?s?\.? ?0?\d{3,4}\b"),
    "insight number": re.compile(r"\b[Ii]nsights? ?0?\d{3,4}\b"),
    "CHARMPheno name": re.compile(r"charmpheno", re.IGNORECASE),
    "All of Us": re.compile(r"All of Us|\bAoU\b"),
    "OMOP": re.compile(r"\bOMOP\b", re.IGNORECASE),
    "Mondo": re.compile(r"\bMondo\b|MONDO:", re.IGNORECASE),
    "Dataproc / workspace": re.compile(r"dataproc|/home/dataproc|workspace/", re.IGNORECASE),
    "CDR name": re.compile(r"\bC20\d\dQ\dR\d\b|\bR20\d\dQ\d(R\d)?\b"),
    # a letters-only top-level domain, so a package pin like `mathjax@3.2.2` is not one
    "e-mail address": re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)*\.[A-Za-z]{2,}\b"),
    "spec / plan label": re.compile(
        r"\bspec ?(R\d|20\d\d-|decision)|\bdecision \d\b|\bWP ?\d+\b"
        r"|[Cc]ode review [A-Z]\d|\bR1?\d(\.\d+)?:|scoping report"),
}


class PublishError(RuntimeError):
    pass


def _git(cwd: Path, *args: str, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise PublishError(f"git {' '.join(args)} (in {cwd}): {r.stderr.strip()}")
    return r.stdout


def version(pkg: Path) -> str:
    """The package version: `[project].version` or `[tool.poetry].version`."""
    meta = tomllib.loads((pkg / "pyproject.toml").read_text())
    v = meta.get("project", {}).get("version") or meta.get("tool", {}).get(
        "poetry", {}).get("version")
    if not v:
        raise PublishError("no version in spark-vi/pyproject.toml")
    return str(v)


# --------------------------------------------------------------------------- #
# Preconditions                                                                #
# --------------------------------------------------------------------------- #
def check_monorepo(root: Path) -> str:
    """The monorepo commit the snapshot is made from; refuses a dirty spark-vi/."""
    dirty = _git(root, "status", "--porcelain", "--", PACKAGE_DIR).strip()
    if dirty:
        raise PublishError(f"{PACKAGE_DIR}/ has uncommitted changes:\n{dirty}")
    return _git(root, "rev-parse", "HEAD").strip()


def check_public(public: Path) -> None:
    """Refuses a public checkout with local changes, or whose history has a commit
    this script did not make (no `Published-From:` trailer)."""
    if not (public / ".git").exists():
        raise PublishError(f"{public} is not a git checkout")
    if _git(public, "status", "--porcelain").strip():
        raise PublishError(f"{public} has local changes")
    if not _git(public, "rev-parse", "--verify", "-q", "HEAD", check=False).strip():
        return                                   # empty repository: first snapshot
    for sha in _git(public, "rev-list", "HEAD").split():
        body = _git(public, "log", "-1", "--format=%B", sha)
        changed = [f for f in _git(public, "show", "--name-only", "--format=",
                                   sha).split("\n") if f]
        if changed and all(f.startswith(WORKFLOWS) for f in changed):
            continue                       # a workflow edit made on the public side
        if TRAILER not in body:
            raise PublishError(
                f"{public}: commit {sha[:12]} was not made by this script; a snapshot "
                "would overwrite it. Bring that change into the monorepo first.")


# --------------------------------------------------------------------------- #
# Snapshot                                                                     #
# --------------------------------------------------------------------------- #
def tracked_files(root: Path) -> list[str]:
    """Paths (relative to spark-vi/) git tracks there, within ALLOWLIST."""
    out = []
    for line in _git(root, "ls-files", "-z", "--", PACKAGE_DIR).split("\0"):
        if not line:
            continue
        rel = line[len(PACKAGE_DIR) + 1:]
        if rel.split("/", 1)[0] in ALLOWLIST and not rel.startswith(WORKFLOWS):
            out.append(rel)
    return sorted(out)


def build_snapshot(root: Path, dest: Path) -> list[str]:
    """Copy the published files of spark-vi/ into `dest` (from the working tree,
    which `check_monorepo` has shown equals HEAD)."""
    files = tracked_files(root)
    for rel in files:
        src = root / PACKAGE_DIR / rel
        tgt = dest / rel
        tgt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, tgt)
    return files


@dataclass(frozen=True)
class Leak:
    path: str
    line_no: int
    kind: str
    line: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line_no}: [{self.kind}] {self.line.strip()[:160]}"


def load_allow(path: Path = ALLOW_FILE) -> list[tuple[str, str]]:
    """`(path, substring)` pairs: a hit on a line of `path` containing `substring` is
    allowed. File format: one `path :: substring` per line, `#` comments."""
    if not path.exists():
        return []
    pairs = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        p, sep, sub = line.partition("::")
        if not sep:
            raise PublishError(f"{path}: malformed line (want 'path :: substring'): {raw}")
        pairs.append((p.strip(), sub.strip()))
    return pairs


_CONTINUATION = re.compile(r"^\s*(#+|\*|>|//)?\s*")


def find_leaks(snapshot: Path, files: list[str], allow=()) -> list[Leak]:
    """Lines matching a leak pattern, minus allowed ones. A reference wrapped across
    two lines ("ADR" at the end of one, "0055" at the start of the next) is caught
    too: each line is also checked joined to the next (comment markers stripped)."""
    leaks = []
    for rel in files:
        try:
            text = (snapshot / rel).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue                                # binary: not scanned
        lines = text.splitlines()
        for i, line in enumerate(lines, 1):
            nxt = _CONTINUATION.sub("", lines[i]) if i < len(lines) else ""
            joined = f"{line.rstrip()} {nxt}"
            for kind, pat in LEAK_PATTERNS.items():
                hit = pat.search(line) or (nxt and pat.search(joined)
                                           and not pat.search(nxt))
                if hit and not any(rel == p and s in line for p, s in allow):
                    leaks.append(Leak(rel, i, kind, line))
    return leaks


def verify_snapshot(snapshot: Path) -> None:
    """Build the wheel and run the unit tier on the snapshot alone (its own tests,
    its own conftest, only it on the path)."""
    env = dict(os.environ, PYTHONPATH=str(snapshot))
    with tempfile.TemporaryDirectory() as out:
        r = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q",
                            "-w", out, str(snapshot)], capture_output=True, text=True)
        if r.returncode != 0:
            raise PublishError(f"wheel build failed:\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "tests"], cwd=snapshot, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise PublishError(f"unit tier failed on the snapshot:\n{r.stdout[-3000:]}")


def replace_tree(public: Path, snapshot: Path) -> None:
    """Make the public checkout's tree equal the snapshot (everything but .git and
    the public side's own workflows)."""
    for entry in public.iterdir():
        if entry.name == ".git":
            continue
        if entry.name == ".github":                 # keep .github/workflows/ only
            for sub in entry.iterdir():
                if sub.name == "workflows":
                    continue
                shutil.rmtree(sub) if sub.is_dir() else sub.unlink()
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    for src in snapshot.rglob("*"):
        if src.is_file():
            tgt = public / src.relative_to(snapshot)
            tgt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, tgt)


def stage(public: Path, *, root: Path = REPO_ROOT, dry_run: bool = False,
          run_tests: bool = True, report_leaks_only: bool = False,
          allow_file: Path = ALLOW_FILE) -> str | None:
    """Everything up to and including the snapshot commit and tag. Returns the tag
    made, or None (a dry run, or nothing changed)."""
    src_sha = check_monorepo(root)
    check_public(public)
    ver = version(root / PACKAGE_DIR)
    tag = f"v{ver}"
    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp)
        files = build_snapshot(root, snap)
        print(f"snapshot: {len(files)} files from {PACKAGE_DIR}/ at {src_sha[:12]}, "
              f"version {ver}")
        leaks = find_leaks(snap, files, load_allow(allow_file))
        if leaks:
            print(f"leak check: {len(leaks)} line(s)")
            for lk in leaks:
                print(f"  {lk}")
            if not report_leaks_only:
                raise PublishError(f"leak check failed: {len(leaks)} line(s), listed above")
        else:
            print("leak check: clean")
        _report_workflows(root, public)
        if dry_run:
            _print_diff(public, snap)
            return None
        if _git(public, "tag", "-l", tag).strip():
            raise PublishError(f"tag {tag} already exists in {public}; bump the version")
        if run_tests:
            verify_snapshot(snap)
            print("wheel build and unit tier: passed")
        replace_tree(public, snap)
    _git(public, "add", "-A")
    if not _git(public, "status", "--porcelain").strip():
        print("no changes since the last snapshot; nothing committed")
        return None
    if not _git(public, "rev-parse", "--verify", "-q", "HEAD", check=False).strip():
        _git(public, "symbolic-ref", "HEAD", f"refs/heads/{BRANCH}")   # unborn: name it
    _git(public, "commit", "-q", "-m",
         f"spark-vi {ver}\n\n{TRAILER} {src_sha}\n{ATTRIBUTION}")
    _git(public, "tag", "-a", tag, "-m", f"spark-vi {ver}")
    print(f"committed and tagged {tag} in {public}; run `push` to publish")
    return tag


def _report_workflows(root: Path, public: Path) -> None:
    """Say which monorepo workflows the public repository lacks or has differently:
    those are updated on GitHub by hand (see WORKFLOWS)."""
    src = root / PACKAGE_DIR / WORKFLOWS
    out = []
    for f in sorted(src.glob("*.y*ml")) if src.is_dir() else []:
        pub = public / WORKFLOWS / f.name
        if not pub.exists():
            out.append(f"  missing on the public side: {WORKFLOWS}{f.name}")
        elif pub.read_bytes() != f.read_bytes():
            out.append(f"  differs on the public side: {WORKFLOWS}{f.name}")
    if out:
        print("workflows (update these on GitHub by hand; the snapshot never pushes them):")
        print("\n".join(out))


def _print_diff(public: Path, snap: Path) -> None:
    def listing(d: Path) -> set[str]:
        return {str(p.relative_to(d)) for p in d.rglob("*")
                if p.is_file() and ".git" not in p.relative_to(d).parts}
    old = {f for f in listing(public) if not f.startswith(WORKFLOWS)}
    new = listing(snap)
    changed = sorted(p for p in old & new
                     if (public / p).read_bytes() != (snap / p).read_bytes())
    print(f"dry run: {len(new - old)} added, {len(changed)} changed, "
          f"{len(old - new)} removed")
    for label, items in (("A", sorted(new - old)), ("M", changed), ("D", sorted(old - new))):
        for p in items[:200]:
            print(f"  {label} {p}")


def push(public: Path) -> None:
    check_public(public)
    head = _git(public, "rev-parse", "--verify", "-q", "HEAD", check=False).strip()
    if not head:
        raise PublishError(f"{public}: nothing to push")
    _git(public, "push", "origin", f"{BRANCH}:{BRANCH}", "--follow-tags")
    print(f"pushed {BRANCH} and its tags from {public}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage", help="snapshot, check, commit and tag")
    s.add_argument("--public", type=Path, required=True,
                   help="a checkout of the public repository")
    s.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    s.add_argument("--skip-tests", action="store_true",
                   help="skip the wheel build and unit tier (tests of this script)")
    s.add_argument("--report-leaks-only", action="store_true",
                   help="list leak-check hits without failing (before the scrub)")
    p = sub.add_parser("push", help="push the snapshot commit and tag")
    p.add_argument("--public", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "stage":
            stage(a.public.resolve(), dry_run=a.dry_run, run_tests=not a.skip_tests,
                  report_leaks_only=a.report_leaks_only)
        else:
            push(a.public.resolve())
    except PublishError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
