"""build_stm_args: the STM front-matter keys reach the fit driver's flags."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("run_experiment",
                                               ROOT / "scripts" / "run_experiment.py")
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)

BASE = dict(source_table="condition_era", doc_min_length=10, K=12, max_iter=5,
            vocab_size=1000, min_df=20, min_patient_count=20, subsampling_rate=0.1,
            tau0=256, kappa=0.7, save_interval=5, person_mod=4,
            covariate_formula="~ C(sex) + age", categorical_cols=["sex"],
            continuous_cols=["age"], background_k=8, foreground="a:2,b:2")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("WORKSPACE_CDR", "cdr")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "billing")


@pytest.mark.parametrize("value", ["factored", "pairwise"])
def test_gated_sigma_is_passed(value):
    argv = rx.build_stm_args(dict(BASE, gated_sigma=value), "/out")
    i = argv.index("--gated-sigma")
    assert argv[i + 1] == value


def test_gated_sigma_unset_leaves_the_driver_default():
    assert "--gated-sigma" not in rx.build_stm_args(dict(BASE), "/out")
