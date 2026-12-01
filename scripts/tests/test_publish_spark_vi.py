"""scripts/publish_spark_vi.py on throwaway repositories: a fake monorepo with a
spark-vi/ subtree, a bare "public" repository and its checkout."""
import subprocess
from pathlib import Path

import pytest

import publish_spark_vi as pub


def _git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout


def _ident(cwd):
    _git(cwd, "config", "user.name", "Test")
    _git(cwd, "config", "user.email", "test@example.invalid")


@pytest.fixture()
def repos(tmp_path):
    mono = tmp_path / "mono"
    pkg = mono / "spark-vi"
    (pkg / "spark_vi").mkdir(parents=True)
    (pkg / "tests").mkdir()
    (pkg / "probes").mkdir()
    (pkg / "pyproject.toml").write_text('[project]\nname = "spark-vi"\nversion = "0.2.0"\n')
    (pkg / "README.md").write_text("# spark-vi\n")
    (pkg / "spark_vi" / "__init__.py").write_text('"""A clean module."""\n')
    (pkg / "tests" / "test_x.py").write_text("def test_x():\n    assert True\n")
    (pkg / "probes" / "debug.py").write_text("print('not published')\n")
    (mono / "other.txt").write_text("not in the package\n")
    _git(mono, "init", "-q")
    _ident(mono)
    _git(mono, "add", "-A")
    _git(mono, "commit", "-q", "-m", "init")
    (pkg / "untracked.txt").write_text("never committed\n")   # untracked: not copied
    bare = tmp_path / "public.git"
    _git(tmp_path, "init", "-q", "--bare", str(bare))
    public = tmp_path / "public"
    _git(tmp_path, "clone", "-q", str(bare), str(public))
    _ident(public)
    # untracked.txt makes `status --porcelain -- spark-vi` dirty; ignore it for the
    # clean-tree tests by removing it where needed.
    return mono, pkg, public, bare


def _stage(public, mono, **kw):
    kw.setdefault("run_tests", False)
    kw.setdefault("allow_file", Path("/nonexistent"))
    return pub.stage(public, root=mono, **kw)


def test_refuses_uncommitted_changes_in_the_package(repos):
    mono, pkg, public, _ = repos
    with pytest.raises(pub.PublishError, match="uncommitted"):
        _stage(public, mono)


def test_first_snapshot_copies_only_tracked_allowlisted_files(repos):
    mono, pkg, public, _ = repos
    (pkg / "untracked.txt").unlink()
    assert _stage(public, mono) == "v0.2.0"
    files = sorted(_git(public, "ls-files").split())
    assert files == ["README.md", "pyproject.toml", "spark_vi/__init__.py",
                     "tests/test_x.py"]                  # no probes/, nothing outside
    msg = _git(public, "log", "-1", "--format=%B")
    assert msg.startswith("spark-vi 0.2.0") and pub.TRAILER in msg
    assert _git(public, "rev-parse", "--abbrev-ref", "HEAD").strip() == pub.BRANCH
    assert _git(public, "tag", "-l").split() == ["v0.2.0"]


def test_second_snapshot_replaces_the_tree_and_needs_a_new_version(repos):
    mono, pkg, public, _ = repos
    (pkg / "untracked.txt").unlink()
    _stage(public, mono)
    (pkg / "README.md").unlink()
    (pkg / "CHANGELOG.md").write_text("# Changelog\n")
    _git(mono, "add", "-A")
    _git(mono, "commit", "-q", "-m", "change")
    with pytest.raises(pub.PublishError, match="already exists"):
        _stage(public, mono)                              # same version: refused
    (pkg / "pyproject.toml").write_text('[project]\nname = "spark-vi"\nversion = "0.2.1"\n')
    _git(mono, "commit", "-qam", "bump")
    assert _stage(public, mono) == "v0.2.1"
    files = set(_git(public, "ls-files").split())
    assert "README.md" not in files and "CHANGELOG.md" in files
    assert len(_git(public, "rev-list", "HEAD").split()) == 2


def test_refuses_a_public_commit_it_did_not_make(repos):
    mono, pkg, public, _ = repos
    (pkg / "untracked.txt").unlink()
    _stage(public, mono)
    (public / "hand_edit.txt").write_text("x\n")
    _git(public, "add", "-A")
    _git(public, "commit", "-q", "-m", "an edit made on the public side")
    with pytest.raises(pub.PublishError, match="not made by this script"):
        _stage(public, mono)


def test_refuses_local_changes_in_the_public_checkout(repos):
    mono, pkg, public, _ = repos
    (pkg / "untracked.txt").unlink()
    (public / "stray.txt").write_text("x\n")
    with pytest.raises(pub.PublishError, match="local changes"):
        _stage(public, mono)


def test_leak_check_blocks_and_the_allow_file_exempts(repos, tmp_path):
    mono, pkg, public, _ = repos
    (pkg / "untracked.txt").unlink()
    (pkg / "spark_vi" / "m.py").write_text(
        '"""See ADR 0055 and docs/decisions/x.md; exp 0170 ran on Dataproc."""\n'
        "OK = 1\n")
    _git(mono, "add", "-A")
    _git(mono, "commit", "-q", "-m", "leaky")
    with pytest.raises(pub.PublishError, match="leak check failed"):
        _stage(public, mono)
    assert not _git(public, "ls-files").strip()          # nothing written
    allow = tmp_path / "allow.txt"
    allow.write_text("# exemptions\nspark_vi/m.py :: See ADR 0055\n")
    assert _stage(public, mono, allow_file=allow) == "v0.2.0"


def test_leak_patterns_catch_the_kinds_we_care_about():
    hits = {k for line in [
        "(ADR 0047)", "docs/insights/0106.md", "exp 0176", "Insight 0106",
        "charmpheno.readout", "All of Us", "OMOP concept", "MONDO:0000001",
        "/home/dataproc/workspace/runs", "C2024Q3R5", "someone@example.org",
        "(spec R14.2)", "see RISKS_AND_MITIGATIONS.md"]
        for k, p in pub.LEAK_PATTERNS.items() if p.search(line)}
    assert hits == set(pub.LEAK_PATTERNS)
    clean = ["the ELBO", "expElogbeta", "Experiments show", "a DAG of 1000 nodes",
             "insight into", "adr_ok = 1", "the spec says", "R2 score", "wp = 3",
             "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"]
    assert not [line for line in clean for p in pub.LEAK_PATTERNS.values()
                if p.search(line)]


def test_a_reference_wrapped_across_lines_is_caught(tmp_path):
    (tmp_path / "m.py").write_text('"""A checkpoint saved before ADR\n    0055 does not load."""\n'
                                   "# see the\n# ADR\n# 0047 note\n")
    kinds = [(lk.line_no, lk.kind) for lk in pub.find_leaks(tmp_path, ["m.py"])]
    assert (1, "ADR reference") in kinds and (4, "ADR reference") in kinds


def test_workflows_stay_on_the_public_side(repos, capsys):
    """A snapshot never pushes .github/workflows/ (the app may not), keeps the
    public side's, accepts a public commit touching only them, and says when the
    monorepo's differ."""
    mono, pkg, public, _ = repos
    (pkg / "untracked.txt").unlink()
    wf = pkg / ".github" / "workflows"
    wf.mkdir(parents=True)
    (wf / "docs.yml").write_text("name: docs\n")
    (pkg / ".github" / "pull_request_template.md").write_text("template\n")
    _git(mono, "add", "-A")
    _git(mono, "commit", "-q", "-m", "workflows")
    _stage(public, mono)
    files = set(_git(public, "ls-files").split())
    assert ".github/pull_request_template.md" in files
    assert not any(f.startswith(".github/workflows/") for f in files)
    assert "missing on the public side: .github/workflows/docs.yml" in capsys.readouterr().out
    # the maintainer adds the workflow on GitHub (a commit without the trailer)
    (public / ".github" / "workflows").mkdir(parents=True)
    (public / ".github" / "workflows" / "docs.yml").write_text("name: docs\n")
    _git(public, "add", "-A")
    _git(public, "commit", "-q", "-m", "Add docs workflow")
    (pkg / "pyproject.toml").write_text('[project]\nname = "spark-vi"\nversion = "0.2.1"\n')
    _git(mono, "commit", "-qam", "bump")
    assert _stage(public, mono) == "v0.2.1"                    # not refused
    assert (public / ".github" / "workflows" / "docs.yml").exists()   # kept
    assert "workflows (update" not in capsys.readouterr().out         # in sync


def test_dry_run_writes_nothing(repos, capsys):
    mono, pkg, public, _ = repos
    (pkg / "untracked.txt").unlink()
    assert _stage(public, mono, dry_run=True) is None
    out = capsys.readouterr().out
    assert "dry run: 4 added" in out and "A spark_vi/__init__.py" in out
    assert not [p for p in public.iterdir() if p.name != ".git"]


def test_push_sends_the_branch_and_tag(repos):
    mono, pkg, public, bare = repos
    (pkg / "untracked.txt").unlink()
    _stage(public, mono)
    pub.push(public)
    assert "refs/heads/main" in _git(bare, "show-ref")
    assert "refs/tags/v0.2.0" in _git(bare, "show-ref")


def test_snapshot_of_the_real_package_lists_only_published_paths():
    """On this monorepo: nothing outside the allowlist, and probes/ / dist/ excluded."""
    files = pub.tracked_files(pub.REPO_ROOT)
    assert files and all(f.split("/", 1)[0] in pub.ALLOWLIST for f in files)
    assert not [f for f in files if f.startswith(("probes/", "dist/"))]
