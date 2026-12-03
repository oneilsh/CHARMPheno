# tests/scripts/test_fit_stm_local.py
import sys
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis" / "local"))

import json
import numpy as np
from spark_vi.io import load_result


def _make_sim(tmp_path):
    from simulate_gated_omop import main as sim_main
    sim_main([
        "--n-patients", "300", "--seed", "5",
        "--background-k", "3", "--foreground", "rare_dx:2",
        "--group-props", "common:0.7,rare_dx:0.3",
        "--age-means", "common:55,rare_dx:72",
        "--n-background-concepts", "12", "--n-group-concepts", "6",
        "--codes-per-visit-mean", "6", "--output-dir", str(tmp_path)])
    return (tmp_path / "gated_omop_N300_seed5.parquet",
            tmp_path / "gated_person_N300_seed5.parquet")


@pytest.mark.slow
def test_fit_stm_local_writes_gated_checkpoint(tmp_path):
    from fit_stm_local import main as fit_main
    omop, person = _make_sim(tmp_path)
    out = tmp_path / "ckpt"
    rc = fit_main([
        "--omop", str(omop), "--person", str(person),
        "--K", "5", "--background-k", "3", "--foreground", "rare_dx:2",
        "--covariate-formula", "~ C(sex) + age",
        "--max-iter", "8", "--out-dir", str(out)])
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text())
    cm = manifest["metadata"]["corpus_manifest"]
    assert cm["topic_block_spec"]["background_k"] == 3
    assert cm["topic_block_spec"]["foreground"] == [["rare_dx", 2]]
    assert manifest["metadata"]["model_class"] == "stm"
    assert manifest["metadata"]["vocab"]            # top-level vocab present
    assert "name_by_id" in manifest["metadata"]     # top-level name_by_id present
    assert (out / "covariates.parquet").exists()
    lam = load_result(out).global_params["lambda"]
    assert lam.shape[0] == 5  # K rows


@pytest.mark.slow
def test_fit_recovers_planted_rare_foreground(tmp_path):
    from simulate_gated_omop import main as sim_main
    from fit_stm_local import main as fit_main
    from spark_vi.io import load_result

    sim_main([
        "--n-patients", "600", "--seed", "7",
        "--background-k", "3", "--foreground", "rare_dx:2",
        "--group-props", "common:0.7,rare_dx:0.3",
        "--age-means", "common:55,rare_dx:72",
        "--n-background-concepts", "12", "--n-group-concepts", "6",
        "--codes-per-visit-mean", "6", "--output-dir", str(tmp_path)])
    omop = tmp_path / "gated_omop_N600_seed7.parquet"
    person = tmp_path / "gated_person_N600_seed7.parquet"
    oracle = json.loads((tmp_path / "gated_oracle_N600_seed7.json").read_text())
    out = tmp_path / "ckpt"
    fit_main([
        "--omop", str(omop), "--person", str(person),
        "--K", "5", "--background-k", "3", "--foreground", "rare_dx:2",
        "--covariate-formula", "~ C(sex) + age",
        "--max-iter", "40", "--out-dir", str(out)])

    result = load_result(out)
    lam = result.global_params["lambda"]
    beta = lam / lam.sum(axis=1, keepdims=True)
    vocab = result.metadata["corpus_manifest"]["vocab"]  # index -> concept_id
    cid_to_idx = {int(c): i for i, c in enumerate(vocab)}
    rare_cids = oracle["group_concepts"]["rare_dx"]
    rare_cols = [cid_to_idx[c] for c in rare_cids if c in cid_to_idx]
    # foreground topics are indices 3,4 (after 3 background); at least one must
    # concentrate on the rare-dx distinctive concepts.
    fg_mass = beta[3:][:, rare_cols].sum(axis=1).max()
    bg_mass = beta[:3][:, rare_cols].sum(axis=1).max()
    assert fg_mass > 0.4, fg_mass
    assert bg_mass < 0.15, bg_mass


@pytest.mark.slow
def test_fit_stm_local_reference_topic_end_to_end(tmp_path):
    """--reference-topic threads through to the engine: the saved Gamma has its
    reference column zeroed and the metadata records the hardening config.
    --no-spectral-init is passed explicitly to isolate the reference-topic path."""
    import json
    import numpy as np
    from fit_stm_local import main as fit_main
    omop, person = _make_sim(tmp_path)
    out = tmp_path / "ckpt_ref"
    rc = fit_main([
        "--omop", str(omop), "--person", str(person),
        "--K", "5", "--background-k", "3", "--foreground", "rare_dx:2",
        "--covariate-formula", "~ C(sex) + age",
        "--reference-topic", "--no-spectral-init",
        "--max-iter", "8", "--out-dir", str(out)])
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text())
    hardening = manifest["metadata"]["stm_hardening"]
    # This test's job (per its name/docstring): the --reference-topic flag threads through
    # to the engine and the saved Gamma has its reference column zeroed. Assert exactly that
    # + the --no-spectral-init we set to isolate the path. The detailed Sigma-hardening schema
    # (the inverse-Wishart args were removed under ADR 0034 unit-diagonal; sigma_diag_shrink
    # was likewise replaced by estimate_sigma_diagonal / sigma_diagonal_pin) is exercised by
    # the dedicated Sigma/hardening tests -- coupling this test to that schema made it stale
    # twice, so it no longer over-asserts the full hardening dict.
    assert hardening["reference_topic"] is True
    assert hardening["spectral_init"] is False
    Gamma = load_result(out).global_params["Gamma"]
    ref = hardening["reference_index"]                # the last background topic (spark-vi 0.2.0)
    assert np.allclose(Gamma[:, ref], 0.0)             # reference column zeroed


@pytest.mark.slow
def test_fit_stm_local_spectral_init_end_to_end(tmp_path):
    """--spectral-init threads through to the engine: the fit completes on the
    gated sim corpus (exercising the block-aware anchor-word path) and the
    metadata records the hardening config."""
    import json
    from fit_stm_local import main as fit_main
    omop, person = _make_sim(tmp_path)
    out = tmp_path / "ckpt_spectral"
    rc = fit_main([
        "--omop", str(omop), "--person", str(person),
        "--K", "5", "--background-k", "3", "--foreground", "rare_dx:2",
        "--covariate-formula", "~ C(sex) + age",
        "--spectral-init",
        "--max-iter", "8", "--out-dir", str(out)])
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["metadata"]["stm_hardening"]["spectral_init"] is True


@pytest.mark.slow
def test_fit_stm_local_spectral_method_dense_end_to_end(tmp_path):
    """--spectral-method dense (the default) threads to the engine and the
    metadata records stm_hardening['spectral_method'] == 'dense'.
    Uses small N + few iters to stay cheap."""
    import json
    from fit_stm_local import main as fit_main
    omop, person = _make_sim(tmp_path)
    out = tmp_path / "ckpt_spectral_method_dense"
    rc = fit_main([
        "--omop", str(omop), "--person", str(person),
        "--K", "5", "--background-k", "3", "--foreground", "rare_dx:2",
        "--covariate-formula", "~ C(sex) + age",
        "--spectral-method", "dense",
        "--max-iter", "4", "--out-dir", str(out)])
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["metadata"]["stm_hardening"]["spectral_method"] == "dense"


@pytest.mark.slow
def test_fit_stm_local_full_sigma_end_to_end(tmp_path):
    """Full-Sigma pipeline smoke test with --min-pair-support 2.

    Runs fit_main on the existing gated sim (K=5, 8 iters) with the
    min-pair-support guard engaged. Asserts rc==0, Sigma is (K,K),
    and correlation.npy exists (written beside the checkpoint's manifest). Uses
    --no-spectral-init and --no-reference-topic to keep the path cheap and
    isolated to the full-covariance M-step arc."""
    import numpy as np
    from fit_stm_local import main as fit_main
    omop, person = _make_sim(tmp_path)
    out = tmp_path / "ckpt_full_sigma"
    rc = fit_main([
        "--omop", str(omop), "--person", str(person),
        "--K", "5", "--background-k", "3", "--foreground", "rare_dx:2",
        "--covariate-formula", "~ C(sex) + age",
        "--min-pair-support", "2",
        "--no-spectral-init", "--no-reference-topic",
        "--max-iter", "8", "--out-dir", str(out)])
    assert rc == 0
    Sigma = load_result(out).global_params["Sigma"]
    assert Sigma.shape == (5, 5)
    assert (out / "correlation.npy").exists()
