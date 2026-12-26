"""examples/dag_gated_schedule_sim.py, the gate-schedule simulator: a small run of
one late-background, per-block-clock variant returns finite metrics in range.

The full comparison (`main()`, 2 x 3 variants over seeds) takes minutes and is run by
hand; this only checks that the simulator and one variant run end to end.
"""
import importlib.util
import math
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "examples" / "dag_gated_schedule_sim.py"
_spec = importlib.util.spec_from_file_location("dag_gated_schedule_sim", _PATH)
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)


@pytest.mark.slow
def test_schedule_sim_runs_small():
    docs, dag, truth = sim.simulate(0, n_docs=400)
    out = sim.run_variant(docs, dag, truth, clock="block", background_open="last",
                          seed=0, iters=20)
    for key in ("leaf_recovery", "interior_recovery", "background_leak",
                "dead_blocks"):
        assert key in out, key
        assert math.isfinite(out[key]), (key, out[key])
    assert 0.0 <= out["background_leak"] <= 1.0
    assert 0.0 <= out["leaf_recovery"] <= 1.0
    assert 0.0 <= out["interior_recovery"] <= 1.0
