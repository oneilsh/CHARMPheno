"""Fixtures for script-level tests."""
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Make scripts/ importable in tests so we can call functions directly.
sys.path.insert(0, str(REPO_ROOT / "scripts"))

# Python 3.12 compat: pin the Spark worker to the venv interpreter so it finds
# the same packages as the driver (e.g. numpy, formulaic).  Without this the
# executor falls back to the system Python, which lacks distutils (removed in
# 3.12) and fails to deserialize PySpark's own ML UDFs.
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


def _java_major() -> int | None:
    """Major version of the JVM PySpark will launch (JAVA_HOME, else `java` on PATH)."""
    java = os.path.join(os.environ["JAVA_HOME"], "bin", "java") if os.environ.get("JAVA_HOME") else "java"
    try:
        out = subprocess.run([java, "-version"], capture_output=True, text=True, timeout=30).stderr
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r'version "(\d+)(?:\.(\d+))?', out)
    if not m:
        return None
    major = int(m.group(1))
    return int(m.group(2) or 0) if major == 1 else major  # "1.8.0_x" -> 8


def _security_manager_opts() -> str:
    """`-Djava.security.manager=allow` where the JVM needs it, nothing where it breaks.

    Java 18+ refuses a runtime SecurityManager by default, and Hadoop's login path
    installs one, so local Spark needs the opt-in. Java 12+ knows the `allow` value. Java
    11 (the Dataproc image) reads `allow` as a class name and the JVM dies at startup with
    "Could not create SecurityManager", so there the flag must be left out. If the version
    cannot be read, keep the flag, as before.
    """
    major = _java_major()
    return "" if major is not None and major < 12 else "-Djava.security.manager=allow"


@pytest.fixture
def tmp_workdir(tmp_path, monkeypatch):
    """Run the test from inside a fresh tmp dir so relative-path defaults work."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(scope="session")
def spark():
    pyspark = pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    warnings.filterwarnings("ignore")
    os.environ["SPARK_LOCAL_IP"] = "127.0.0.1"
    session = (
        SparkSession.builder.master("local[2]")
        .appName("charmpheno-scripts-tests")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.memory", "2g")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.driver.extraJavaOptions", _security_manager_opts())
        .config("spark.executor.extraJavaOptions", _security_manager_opts())
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Every test that starts local Spark is `slow` (AGENTS.md, Testing); see
    spark-vi/tests/conftest.py for the rule. `tryfirst` so the mark exists before
    `-m` deselects."""
    for item in items:
        if "spark" in getattr(item, "fixturenames", ()):
            item.add_marker(pytest.mark.slow)
