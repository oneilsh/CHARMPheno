"""stm_sigma_trajectory: the allowed-set eigenvalue read (exps 0179/0180)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis" / "cloud"))
import stm_sigma_trajectory as tr  # noqa: E402

LABELS = np.array(["background"] * 3 + ["a"] * 2 + ["b"] * 2, dtype=object)


def _sigma(cross):
    # PD on each allowed set {0,1} ∪ block, reference 2 left out; `cross` is the
    # background<->a entry, indefinite on a's allowed set once |cross| > ~0.7.
    S = np.eye(7)
    S[0, 1] = S[1, 0] = 0.5
    for i in (0, 1):
        S[i, 3] = S[3, i] = cross
    S[2, 2] = 50.0                     # the reference's own entry must not matter
    S[2, 3] = S[3, 2] = 40.0
    return S


def test_allowed_set_eigs_excludes_the_reference_and_other_groups():
    S = np.stack([_sigma(0.1), _sigma(0.9)])
    groups, ev = tr.allowed_set_eigs(S, LABELS, ref=2)
    assert groups == ["a", "b"]
    assert ev[0, 0] > 0 and ev[1, 0] < 0      # a turns indefinite
    np.testing.assert_allclose(ev[:, 1], 0.5)  # b's set {0,1,5,6}: eigenvalues 0.5,1,1,1.5


def test_report_prints_the_allowed_set_read(tmp_path, capsys):
    from spark_vi.core.result import VIResult
    from spark_vi.io import save_result
    trace = [_sigma(c) for c in np.linspace(0.1, 0.9, 6)]
    res = VIResult(
        global_params={"lambda": np.ones((7, 5)), "Sigma": trace[-1]},
        elbo_trace=list(np.linspace(-10, -5, 6)), n_iterations=6, converged=False,
        metadata={"stm_hardening": {"reference_topic": True, "reference_index": 2,
                                    "gated_sigma": "pairwise"}},
        diagnostic_traces={"Sigma": trace, "topic_block_labels": [LABELS] * 6})
    save_result(res, tmp_path / "run")
    tr.report(tmp_path / "run", tau0=256.0, kappa=0.7, w=2, top=2)
    out = capsys.readouterr().out
    assert "allowed-set Σ smallest eigenvalue (reference 2; gated_sigma pairwise)" in out
    line_a = next(l for l in out.splitlines() if l.strip().startswith("a: min"))
    assert "iterations <= 0, first at iteration" in line_a
    line_b = next(l for l in out.splitlines() if l.strip().startswith("b: min"))
    assert "0/6 iterations <= 0" in line_b
