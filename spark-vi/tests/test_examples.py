"""The scripts under examples/ run as documented (the docs include them verbatim).

Each runs in a subprocess: the Spark quickstart starts and stops its own session,
which must not be the test session's.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _run(script: str, timeout: int = 900) -> str:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, str(EXAMPLES / script)], env=env,
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def _recovered_blocks(out: str) -> set:
    """The planted blocks recovered: each 'topic k: top words [...]' line should
    list exactly one block of 10 consecutive words."""
    blocks = set()
    for line in out.splitlines():
        if line.startswith("topic "):
            words = [int(w) for w in line.split("[", 1)[1].rstrip("]").split(",")]
            if len({w // 10 for w in words}) == 1:
                blocks.add(words[0] // 10)
    return blocks


@pytest.mark.slow
def test_quickstart_local_recovers_the_planted_topics():
    assert _recovered_blocks(_run("quickstart_local.py")) == set(range(5))


@pytest.mark.slow
def test_quickstart_spark_recovers_the_planted_topics():
    out = _run("quickstart_spark.py")
    assert _recovered_blocks(out) == set(range(5))
    assert "topicDistribution" in out
