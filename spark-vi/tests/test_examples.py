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


def _poliblog_available() -> bool:
    """poliblog5k is already in the example cache, or CRAN is reachable to fetch it."""
    import urllib.error
    import urllib.request
    sys.path.insert(0, str(EXAMPLES))
    try:
        import data_poliblog
        from _data import cache_dir
    finally:
        sys.path.remove(str(EXAMPLES))
    if (cache_dir("poliblog") / f"stm_{data_poliblog.STM_VERSION}.tar.gz").exists():
        return True
    try:
        urllib.request.urlopen(data_poliblog.STM_URLS[0], timeout=15).close()
        return True
    except urllib.error.HTTPError:   # CRAN answered (the loader also tries Archive/)
        return True
    except OSError:
        return False


@pytest.mark.slow
def test_stm_poliblog_small_runs():
    """The STM example end to end on 400 poliblog5k posts: topics with words, a
    rating effect, and scored documents."""
    pytest.importorskip("rdata", reason="needs the 'examples' extra (rdata)")
    pytest.importorskip("pandas", reason="needs the 'examples' extra (pandas)")
    if not _poliblog_available():
        pytest.skip("poliblog5k is not cached and CRAN (cran.r-project.org) is "
                    "unreachable")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, str(EXAMPLES / "stm_poliblog.py"), "--small"],
                       env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    out = r.stdout
    assert "fit: 400 documents, K=20" in out
    assert sum(line.startswith("topic ") and ":" in line
               for line in out.splitlines()) >= 20
    assert "rating effect (Liberal - Conservative)" in out
    assert "mean proportion" in out
