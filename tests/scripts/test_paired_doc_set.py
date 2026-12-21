"""paired_doc_set.py: verdicts from fake run dirs (no Spark)."""
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "jobs" / "paired_doc_set.py"


def _run(d, fit=None, readouts=()):
    d.mkdir(parents=True, exist_ok=True)
    if fit is not None:
        (d / "fit_job_log.md").write_text(f"[dag-gated-lda] node set: {fit} docs\n")
    if readouts:
        (d / "readout_log.md").write_text("".join(
            f"stacked: max_c P_stack(c) AUC 0.8 ({n} persons)\n" for n in readouts))
    return d


def _verdict(base, new, mode="match"):
    out = subprocess.run([sys.executable, str(SCRIPT), str(base), "B", str(new), "N", mode],
                         capture_output=True, text=True, check=True).stdout
    return [l for l in out.splitlines() if l.startswith("DOCUMENT SET") or l.startswith("Document set")][0]


def test_matches(tmp_path):
    b = _run(tmp_path / "b", 100, [50]); n = _run(tmp_path / "n", 100, [50])
    assert "MATCHES" in _verdict(b, n)


def test_differs(tmp_path):
    b = _run(tmp_path / "b", 100, [50]); n = _run(tmp_path / "n", 100, [51])
    assert "DIFFERS FROM" in _verdict(b, n)


def test_fit_only_new_run_is_incomplete_not_differs(tmp_path):
    # The script-order shape: the check ran after the fit, before any readout existed.
    b = _run(tmp_path / "b", 100, [50]); n = _run(tmp_path / "n", 100)
    v = _verdict(b, n)
    assert "INCOMPLETE" in v and "DIFFERS" not in v
    assert "INCOMPLETE" in _verdict(b, n, "report")


def test_last_detection_line_wins(tmp_path):
    b = _run(tmp_path / "b", 100, [50]); n = _run(tmp_path / "n", 100, [999, 50])
    assert "MATCHES" in _verdict(b, n)
