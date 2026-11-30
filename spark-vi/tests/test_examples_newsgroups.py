"""The 20 Newsgroups examples (LDA, HDP) run end to end on their --small setting.

They download the corpus on first use (scikit-learn, the `examples` extra), so they
are skipped without scikit-learn or without network access to the corpus.
"""
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _corpus_reachable() -> bool:
    try:
        import sklearn  # noqa: F401
    except ImportError:
        return False
    cached = Path(os.environ.get("SPARK_VI_DATA", Path.home() / ".cache" / "spark-vi"))
    if any(cached.glob("scikit-learn/20news*")):
        return True
    try:
        socket.create_connection(("ndownloader.figshare.com", 443), timeout=5).close()
        return True
    except OSError:
        return False


pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not _corpus_reachable(),
                                 reason="needs scikit-learn and the 20 Newsgroups corpus "
                                        "(cached, or a network connection)")]


def _run(script: str) -> str:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, str(EXAMPLES / script), "--small"], env=env,
                       capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_lda_newsgroups_small_finds_the_hockey_topic():
    out = _run("lda_newsgroups.py")
    topics = [line for line in out.splitlines() if line.startswith("topic")]
    assert len(topics) == 4
    assert any("hockey" in t for t in topics)          # one of the 4 newsgroups
    assert "held-out NPMI" in out


def test_hdp_newsgroups_small_reports_the_used_topics():
    out = _run("hdp_newsgroups.py")
    assert "topics hold 95% of the corpus weight" in out
    assert any(line.startswith("topic") for line in out.splitlines())
