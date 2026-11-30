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


# ---- DAG-gated LDA ------------------------------------------------------------------

def _run_args(script: str, *args: str, timeout: int = 900) -> str:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, str(EXAMPLES / script), *args], env=env,
                       capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.mark.slow
def test_dag_gated_synthetic_recovers_the_planted_node_words():
    """Each node block's top five words against its node's five planted words."""
    out = _run_args("dag_gated_synthetic.py")
    hits = [int(line.rsplit(" ", 1)[1].split("/")[0])
            for line in out.splitlines() if line.startswith("node ")]
    assert len(hits) == 7, out
    assert min(hits) >= 4, out
    assert sum(h == 5 for h in hits) >= 6, out


def _ncbi_reachable() -> bool:
    import urllib.request
    try:
        for url in ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/einfo.fcgi"
                    "?tool=spark-vi-examples",
                    "https://nlmpubs.nlm.nih.gov/projects/mesh/"):
            urllib.request.urlopen(url, timeout=15).close()
        return True
    except Exception:
        return False


@pytest.mark.slow
def test_dag_gated_pubmed_small_runs():
    """The PubMed / MeSH example on 400 abstracts: the node set, node words and
    statistics print. Downloads the MeSH tree file and the abstracts on first use."""
    if not _ncbi_reachable():
        pytest.skip("NCBI E-utilities or the NLM MeSH server is unreachable: the "
                    "PubMed example downloads its data on first use")
    out = _run_args("dag_gated_pubmed.py", "--small")
    assert "descriptors kept" in out
    assert "Heart Failure (under Heart Diseases):" in out
    assert "median gated NPMI" in out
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
