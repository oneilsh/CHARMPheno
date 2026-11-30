"""VIResult.save + load roundtrip via JSON + .npy sidecar files."""
import json as _json

import pytest
import numpy as np


def _pdir(out):
    """The params directory a save wrote: fresh per save, named by the manifest."""
    return out / _json.loads((out / "manifest.json").read_text())["params_dir"]


def test_export_roundtrip_preserves_params_exactly(tmp_path):
    from spark_vi.core import VIResult
    from spark_vi.io.export import save_result, load_result

    r = VIResult(
        global_params={
            "alpha": np.array(3.5),
            "lambda": np.array([[1.0, 2.0], [3.0, 4.0]]),
        },
        elbo_trace=[-100.0, -50.0, -10.0],
        n_iterations=3,
        converged=True,
        metadata={"model_class": "CountingModel", "git_sha": "abc123"},
    )
    out_dir = tmp_path / "result"
    save_result(r, out_dir)

    loaded = load_result(out_dir)
    np.testing.assert_array_equal(loaded.global_params["alpha"], r.global_params["alpha"])
    np.testing.assert_array_equal(loaded.global_params["lambda"], r.global_params["lambda"])
    assert loaded.elbo_trace == r.elbo_trace
    assert loaded.n_iterations == r.n_iterations
    assert loaded.converged is True
    assert loaded.metadata == r.metadata


def test_export_produces_inspectable_files(tmp_path):
    """Files on disk are plain JSON + .npy so a human can inspect them."""
    import json

    from spark_vi.core import VIResult
    from spark_vi.io.export import save_result

    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-1.0],
        n_iterations=1,
        converged=False,
        metadata={},
    )
    out = tmp_path / "x"
    save_result(r, out)

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["n_iterations"] == 1
    assert manifest["converged"] is False
    assert (_pdir(out) / "alpha.npy").is_file()


def test_export_writes_format_version_in_manifest(tmp_path):
    """Manifest carries a format_version field; load enforces it matches."""
    import json

    from spark_vi.core import VIResult
    from spark_vi.io.export import save_result

    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[],
        n_iterations=0,
        converged=False,
        metadata={},
    )
    out = tmp_path / "v"
    save_result(r, out)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["format_version"] == 2


def test_load_result_rejects_unknown_format_version(tmp_path):
    """A future format version that this build doesn't know yields a clear ValueError."""
    import json

    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[],
        n_iterations=0,
        converged=False,
        metadata={},
    )
    out = tmp_path / "future"
    save_result(r, out)

    # Tamper with the manifest to simulate a future format.
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["format_version"] = 999
    manifest_path.write_text(json.dumps(manifest))

    import pytest as _pytest

    with _pytest.raises(ValueError, match="format_version"):
        load_result(out)


def test_export_roundtrip_preserves_in_progress_checkpoint_state(tmp_path):
    """A VIResult with converged=False (an interim checkpoint) round-trips
    identically. Confirms the dual-purpose semantics: same dataclass, same
    save/load, for both completed runs and in-progress checkpoints.
    """
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    r = VIResult(
        global_params={"alpha": np.array(7.0), "beta": np.array(3.0)},
        elbo_trace=[-50.0, -42.0, -39.0],
        n_iterations=3,
        converged=False,
        metadata={"checkpoint": True, "model_class": "CountingModel"},
    )
    out = tmp_path / "interim"
    save_result(r, out)
    loaded = load_result(out)

    assert loaded.converged is False
    assert loaded.n_iterations == 3
    assert loaded.metadata["checkpoint"] is True
    np.testing.assert_array_equal(loaded.global_params["alpha"], r.global_params["alpha"])


def test_save_result_round_trips_scalar_diagnostic_traces(tmp_path):
    """Scalar-valued diagnostic traces (lists of floats) live inline in the
    manifest and round-trip exactly."""
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-10.0, -5.0, -1.0],
        n_iterations=3,
        converged=True,
        metadata={},
        diagnostic_traces={"gamma": [1.0, 2.0, 3.0]},
    )
    out = tmp_path / "scalar_trace"
    save_result(r, out)
    loaded = load_result(out)

    assert loaded.diagnostic_traces == {"gamma": [1.0, 2.0, 3.0]}
    # No traces/ directory should be created for purely scalar traces.
    assert not (out / "traces").exists() and not (_pdir(out) / "traces").exists()


def test_save_result_round_trips_object_array_diagnostic_traces(tmp_path):
    """Object-dtype array traces (e.g. STM's per-iter topic_block_labels — a
    length-K array of label strings) are classified 'array', stacked, and
    np.save-pickled. load_result must read them with allow_pickle=True; without
    it, np.load defaults to allow_pickle=False and the gated-model round-trip
    raises 'Object arrays cannot be loaded when allow_pickle=False'."""
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    labels = np.array(["background", "background", "rare"], dtype=object)
    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-1.0, -0.5],
        n_iterations=2,
        converged=True,
        metadata={},
        diagnostic_traces={"topic_block_labels": [labels.copy(), labels.copy()]},
    )
    out = tmp_path / "object_trace"
    save_result(r, out)
    loaded = load_result(out)

    got = loaded.diagnostic_traces["topic_block_labels"]
    assert len(got) == 2
    for row in got:
        assert list(row) == ["background", "background", "rare"]


def test_save_result_round_trips_vector_diagnostic_traces(tmp_path):
    """Vector-valued diagnostic traces emit traces/<name>.npy as a 2D array
    and round-trip element-wise."""
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    alpha_trace = [
        np.array([0.1, 0.2]),
        np.array([0.15, 0.25]),
        np.array([0.18, 0.28]),
    ]
    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-10.0, -5.0, -1.0],
        n_iterations=3,
        converged=True,
        metadata={},
        diagnostic_traces={"alpha": alpha_trace},
    )
    out = tmp_path / "vector_trace"
    save_result(r, out)

    # Sidecar file must exist and be 2D (n_iterations x dim).
    sidecar = _pdir(out) / "traces" / "alpha.npy"
    assert sidecar.is_file()
    on_disk = np.load(sidecar)
    assert on_disk.shape == (3, 2)

    loaded = load_result(out)
    assert list(loaded.diagnostic_traces.keys()) == ["alpha"]
    loaded_alpha = loaded.diagnostic_traces["alpha"]
    assert len(loaded_alpha) == len(alpha_trace)
    for got, want in zip(loaded_alpha, alpha_trace):
        np.testing.assert_array_equal(got, want)


def test_save_result_round_trips_mixed_scalar_and_vector_traces(tmp_path):
    """Both scalar and vector traces in the same VIResult round-trip via
    their respective storage strategies."""
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    alpha_trace = [np.array([0.1, 0.2]), np.array([0.15, 0.25])]
    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-10.0, -1.0],
        n_iterations=2,
        converged=True,
        metadata={},
        diagnostic_traces={"gamma": [1.0, 2.0], "alpha": alpha_trace},
    )
    out = tmp_path / "mixed_trace"
    save_result(r, out)
    loaded = load_result(out)

    assert loaded.diagnostic_traces["gamma"] == [1.0, 2.0]
    loaded_alpha = loaded.diagnostic_traces["alpha"]
    assert len(loaded_alpha) == 2
    for got, want in zip(loaded_alpha, alpha_trace):
        np.testing.assert_array_equal(got, want)


def test_load_result_legacy_manifest_without_diagnostic_traces(tmp_path):
    """Older checkpoints written before the diagnostic_traces field load as
    diagnostic_traces={} (forward-compatibility, no format_version bump)."""
    import json

    from spark_vi.io.export import load_result

    out = tmp_path / "legacy"
    out.mkdir()
    params_dir = out / "params"
    params_dir.mkdir()
    np.save(params_dir / "alpha.npy", np.array(1.0))

    legacy_manifest = {
        "format_version": 1,
        "elbo_trace": [-1.0],
        "n_iterations": 1,
        "converged": True,
        "metadata": {},
        "param_names": ["alpha"],
        # Note: no "diagnostic_traces" key.
    }
    (out / "manifest.json").write_text(json.dumps(legacy_manifest))

    loaded = load_result(out)
    assert loaded.diagnostic_traces == {}


def test_save_result_round_trips_zero_d_ndarray_as_scalar(tmp_path):
    """0-d ndarrays are semantically scalar and must be classified as such;
    treating them as "array" would corrupt the round-trip via np.stack."""
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-1.0, -0.5],
        n_iterations=2,
        converged=True,
        metadata={},
        diagnostic_traces={"foo": [np.array(1.5), np.array(2.5)]},
    )
    out = tmp_path / "zero_d"
    save_result(r, out)
    loaded = load_result(out)

    assert [float(x) for x in loaded.diagnostic_traces["foo"]] == [1.5, 2.5]
    # 0-d arrays are scalar-classified, so no traces/ sidecar is written.
    assert not (out / "traces").exists() and not (_pdir(out) / "traces").exists()


def test_save_result_round_trips_high_rank_arrays(tmp_path):
    """Per-iteration arrays of rank >= 2 (e.g. STM's (P, K) Gamma snapshots)
    persist as traces/<name>.npy of shape (n_iter, *dims) and round-trip
    element-wise. The framework persists whatever a model emits; suppressing
    heavy per-iter state is the model's responsibility (return {} / omit key)."""
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    gamma_trace = [
        np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]),       # (2, 3)
        np.array([[0.11, 0.21, 0.31], [0.41, 0.51, 0.61]]),
    ]
    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-1.0, -0.5],
        n_iterations=2,
        converged=True,
        metadata={},
        diagnostic_traces={"Gamma": gamma_trace},
    )
    out = tmp_path / "high_rank"
    save_result(r, out)

    sidecar = _pdir(out) / "traces" / "Gamma.npy"
    assert sidecar.is_file()
    assert np.load(sidecar).shape == (2, 2, 3)   # (n_iter, P, K)

    loaded = load_result(out)
    loaded_gamma = loaded.diagnostic_traces["Gamma"]
    assert len(loaded_gamma) == 2
    for got, want in zip(loaded_gamma, gamma_trace):
        np.testing.assert_array_equal(got, want)


def test_save_result_round_trips_json_diagnostic_traces(tmp_path):
    """Non-numeric traces (e.g. per-iter top-N term labels) round-trip
    inline in manifest.json under a {"json": [...]} marker, distinct from
    bare-list scalar traces."""
    import json

    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    top_terms = [
        ["pain", "fatigue", "nausea"],
        ["pain", "fatigue", "headache"],
        ["pain", "headache", "fatigue"],
    ]
    notes = [{"phase": "warmup"}, {"phase": "mid"}, {"phase": "late"}]

    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-10.0, -5.0, -1.0],
        n_iterations=3,
        converged=True,
        metadata={},
        diagnostic_traces={"top_terms": top_terms, "phase": notes},
    )
    out = tmp_path / "json_trace"
    save_result(r, out)
    loaded = load_result(out)

    assert loaded.diagnostic_traces["top_terms"] == top_terms
    assert loaded.diagnostic_traces["phase"] == notes
    assert not (out / "traces").exists() and not (_pdir(out) / "traces").exists()

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["diagnostic_traces"]["top_terms"] == {"json": top_terms}


def test_save_result_rejects_mixed_kind_traces(tmp_path):
    """A trace mixing scalar with json or with vector elements is rejected
    at save — homogeneity is a contract, not a coercion target."""
    import pytest as _pytest

    from spark_vi.core import VIResult
    from spark_vi.io.export import save_result

    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-1.0, -0.5],
        n_iterations=2,
        converged=True,
        metadata={},
        diagnostic_traces={"mixed": [1.0, "two"]},
    )
    with _pytest.raises(ValueError, match="mixed value kinds"):
        save_result(r, tmp_path / "mixed")


def test_save_result_rejects_non_json_serializable_trace(tmp_path):
    """Json-kind traces are validated at save with a clear error pointing
    at the offending trace, not at the eventual json.dumps call."""
    import pytest as _pytest

    from spark_vi.core import VIResult
    from spark_vi.io.export import save_result

    class _Opaque:
        pass

    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[-1.0],
        n_iterations=1,
        converged=True,
        metadata={},
        diagnostic_traces={"opaque": [_Opaque()]},
    )
    with _pytest.raises(ValueError, match="not JSON-serializable"):
        save_result(r, tmp_path / "opaque")


def test_save_result_round_trips_empty_diagnostic_trace(tmp_path):
    """An empty trace list round-trips as an empty list (no sidecar file)."""
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    r = VIResult(
        global_params={"alpha": np.array(1.0)},
        elbo_trace=[],
        n_iterations=0,
        converged=False,
        metadata={},
        diagnostic_traces={"foo": []},
    )
    out = tmp_path / "empty_trace"
    save_result(r, out)
    loaded = load_result(out)

    assert loaded.diagnostic_traces == {"foo": []}
    assert not (out / "traces").exists() and not (_pdir(out) / "traces").exists()


def test_save_result_writes_dict_valued_global_param_with_ragged_widths(tmp_path):
    """A dict-valued global param (the multi-domain per-domain lambda) writes
    one .npy per key even when the blocks have different widths (V_m differs
    per domain) -- there is no single array to write, so np.save is never
    handed the dict itself (which would silently pickle a 0-d object array
    that load_result's allow_pickle=False could never read back)."""
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    r = VIResult(
        global_params={"lambda": {0: np.ones((2, 3)), 1: np.ones((2, 4))},
                       "alpha": np.array(1.0)},
        elbo_trace=[-1.0],
        n_iterations=1,
        converged=False,
        metadata={},
    )
    out = tmp_path / "dict_lambda"
    save_result(r, out)
    assert not (_pdir(out) / "lambda.npy").exists()
    assert (_pdir(out) / "lambda_0.npy").exists()
    assert (_pdir(out) / "lambda_1.npy").exists()

    loaded = load_result(out)
    lam = loaded.global_params["lambda"]
    assert lam[0].shape == (2, 3)
    assert lam[1].shape == (2, 4)


def test_save_result_rejects_object_dtype_global_param(tmp_path):
    """An object-dtype ndarray param is the same silent-unreadable trap as a dict
    (np.save pickles it; load_result's allow_pickle=False cannot read it back)."""
    import pytest as _pytest

    from spark_vi.core import VIResult
    from spark_vi.io.export import UnsupportedGlobalParamError, save_result

    r = VIResult(
        global_params={"weird": np.array([{"a": 1}, {"b": 2}], dtype=object)},
        elbo_trace=[-1.0],
        n_iterations=1,
        converged=False,
        metadata={},
    )
    with _pytest.raises(UnsupportedGlobalParamError, match="OBJECT-dtype"):
        save_result(r, tmp_path / "obj")


def test_save_result_accepts_numpy_scalar_global_params(tmp_path):
    """A numpy SCALAR param must still save and load. 0-d array arithmetic returns
    np.float64 (np.array(0.0) + np.array(1.0) is not an ndarray), so models that
    keep a scalar in global_params hand save_result numpy scalars routinely -- the
    dict/object-dtype guard must not reject them."""
    from spark_vi.core import VIResult
    from spark_vi.io.export import load_result, save_result

    r = VIResult(
        global_params={"theta": np.array(0.0) + np.array(1.0), "n": 3},
        elbo_trace=[-1.0],
        n_iterations=1,
        converged=False,
        metadata={},
    )
    out = tmp_path / "scalars"
    save_result(r, out)
    loaded = load_result(out)
    assert float(loaded.global_params["theta"]) == 1.0
    assert int(loaded.global_params["n"]) == 3


def test_dict_param_round_trips_per_key(tmp_path):
    """A dict-valued global param (the multi-domain per-domain lambda) writes one
    .npy per key and loads back as a dict with INT keys in domain order."""
    import numpy as np
    from spark_vi.core.result import VIResult
    from spark_vi.io.export import load_result, save_result
    lam = {0: np.arange(6.0).reshape(2, 3), 1: np.arange(4.0).reshape(2, 2)}
    res = VIResult(global_params={"lambda": lam, "alpha": np.array([0.1, 0.2])},
                   elbo_trace=[-1.0], n_iterations=1, converged=False,
                   metadata={"model_class": "DagGatedOnlineLDA"})
    save_result(res, tmp_path / "r")
    assert (_pdir(tmp_path / "r") / "lambda_0.npy").exists()
    assert (_pdir(tmp_path / "r") / "lambda_1.npy").exists()
    assert not (_pdir(tmp_path / "r") / "lambda.npy").exists()
    back = load_result(tmp_path / "r")
    got = back.global_params["lambda"]
    assert isinstance(got, dict)
    assert list(got) == [0, 1]                     # int keys, domain order
    assert all(isinstance(k, int) for k in got)
    np.testing.assert_array_equal(got[0], lam[0])
    np.testing.assert_array_equal(got[1], lam[1])
    np.testing.assert_array_equal(back.global_params["alpha"], res.global_params["alpha"])


def test_dict_param_keys_recorded_in_manifest(tmp_path):
    """The manifest records the dict param's keys so load does not have to glob."""
    import json
    import numpy as np
    from spark_vi.core.result import VIResult
    from spark_vi.io.export import save_result
    res = VIResult(global_params={"lambda": {0: np.ones((2, 3)), 1: np.ones((2, 2))}},
                   elbo_trace=[], n_iterations=0, converged=False)
    save_result(res, tmp_path / "r")
    manifest = json.loads((tmp_path / "r" / "manifest.json").read_text())
    assert manifest["format_version"] == 2
    assert manifest["dict_param_keys"] == {"lambda": [0, 1]}
    assert manifest["param_names"] == ["lambda"]


def test_format_version_1_archive_still_loads(tmp_path):
    """A v1 archive has no dict_param_keys; its single-array lambda must still load."""
    import json
    import numpy as np
    out = tmp_path / "v1"
    (out / "params").mkdir(parents=True)
    np.save(out / "params" / "lambda.npy", np.ones((2, 5)))
    (out / "manifest.json").write_text(json.dumps({
        "format_version": 1, "elbo_trace": [-2.0], "n_iterations": 1,
        "converged": True, "metadata": {}, "param_names": ["lambda"],
        "diagnostic_traces": {},
    }))
    from spark_vi.io.export import load_result
    back = load_result(out)
    assert isinstance(back.global_params["lambda"], np.ndarray)
    assert back.global_params["lambda"].shape == (2, 5)


def test_unsupported_value_inside_a_dict_param_still_raises(tmp_path):
    """The guard must reach INSIDE a dict param: a non-numeric block is still
    unwritable, and the error must name the offending key, not just the param."""
    import numpy as np
    import pytest
    from spark_vi.core.result import VIResult
    from spark_vi.io.export import UnsupportedGlobalParamError, save_result
    res = VIResult(global_params={"lambda": {0: np.ones((2, 3)), 1: {"nested": 1}}},
                   elbo_trace=[], n_iterations=0, converged=False)
    with pytest.raises(UnsupportedGlobalParamError, match=r"lambda\[1\]"):
        save_result(res, tmp_path / "r")


def test_export_can_be_imported_before_core():
    """Regression (fix 2cb3c45c): spark_vi.io.export -> core.result -> core.__init__
    -> runner -> loop must not import export at module level, or importing export
    FIRST fails on a partially initialized module. A fresh interpreter, because
    this process has long since imported both."""
    import subprocess
    import sys

    code = ("import spark_vi.io.export as e; import spark_vi.core; "
            "assert callable(e.load_result)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_save_that_fails_midway_leaves_the_previous_checkpoint(tmp_path):
    """Files are staged then committed, manifest last: a save that dies after
    writing some params (here: an unsaveable second param) must leave the previous
    save loadable and unchanged, not a manifest over mixed-iteration params."""
    from spark_vi.core.result import VIResult
    from spark_vi.io.export import UnsupportedGlobalParamError, load_result, save_result

    first = VIResult(global_params={"a": np.zeros(3), "b": np.ones(2)},
                     elbo_trace=[-1.0], n_iterations=1, converged=False)
    save_result(first, tmp_path)
    broken = VIResult(global_params={"a": np.full(3, 7.0), "b": np.array([1, None], dtype=object)},
                      elbo_trace=[-1.0, -0.5], n_iterations=2, converged=False)
    with pytest.raises(UnsupportedGlobalParamError):
        save_result(broken, tmp_path)
    back = load_result(tmp_path)
    assert back.n_iterations == 1
    np.testing.assert_array_equal(back.global_params["a"], np.zeros(3))


# ---- a fresh params directory per save, local and remote ------------------------ #
def _res(n, fill, trace=False):
    from spark_vi.core.result import VIResult
    return VIResult(global_params={"a": np.full(3, fill), "lam": {0: np.full((2, 2), fill),
                                                                  1: np.full((2, 3), fill)}},
                    elbo_trace=[-1.0] * n, n_iterations=n, converged=False,
                    diagnostic_traces=({"v": [np.full(2, fill)] * n} if trace else {}))


def test_save_writes_a_fresh_params_dir_named_by_the_manifest(tmp_path):
    import json
    from spark_vi.io.export import load_result, save_result
    save_result(_res(1, 1.0, trace=True), tmp_path)
    man1 = json.loads((tmp_path / "manifest.json").read_text())
    d1 = man1["params_dir"]
    assert d1.startswith("params_1_") and (tmp_path / d1 / "a.npy").exists()
    assert man1["diagnostic_traces"]["v"] == {"file": f"{d1}/traces/v.npy"}
    assert not (tmp_path / "params").exists() and not (tmp_path / "traces").exists()
    save_result(_res(2, 2.0, trace=True), tmp_path)
    d2 = json.loads((tmp_path / "manifest.json").read_text())["params_dir"]
    assert d2.startswith("params_2_") and d2 != d1
    assert not (tmp_path / d1).exists()                     # previous removed after
    back = load_result(tmp_path)
    assert back.n_iterations == 2
    np.testing.assert_array_equal(back.global_params["a"], np.full(3, 2.0))
    np.testing.assert_array_equal(back.global_params["lam"][1], np.full((2, 3), 2.0))
    np.testing.assert_array_equal(back.diagnostic_traces["v"][1], np.full(2, 2.0))


def test_save_interrupted_before_the_manifest_keeps_the_previous(tmp_path, monkeypatch):
    """A crash after the new arrays but before the manifest: the old manifest still
    names the old, untouched directory; the next save removes the orphan."""
    import json
    import spark_vi.io.export as e
    from spark_vi.io import fs
    from spark_vi.io.export import load_result, save_result
    save_result(_res(1, 1.0), tmp_path)
    real = fs.write_bytes

    def dying(uri, data, *, atomic=True):
        if str(uri).endswith("manifest.json"):
            raise OSError("killed")
        real(uri, data, atomic=atomic)
    monkeypatch.setattr(e.fs, "write_bytes", dying)
    with pytest.raises(OSError):
        save_result(_res(2, 2.0), tmp_path)
    monkeypatch.setattr(e.fs, "write_bytes", real)
    back = load_result(tmp_path)
    assert back.n_iterations == 1
    np.testing.assert_array_equal(back.global_params["a"], np.full(3, 1.0))
    assert len([p for p in tmp_path.iterdir() if p.name.startswith("params_")]) == 2
    save_result(_res(3, 3.0), tmp_path)
    left = [p.name for p in tmp_path.iterdir() if p.name.startswith("params")]
    assert left == [json.loads((tmp_path / "manifest.json").read_text())["params_dir"]]


def test_save_over_an_old_layout_result_supersedes_it(tmp_path):
    """A directory in the layout earlier versions wrote locally (`params/`,
    `traces/`, no "params_dir"): it loads, and the next save removes it."""
    from spark_vi.io.export import load_result, save_result
    (tmp_path / "params").mkdir()
    (tmp_path / "traces").mkdir()
    np.save(tmp_path / "params" / "a.npy", np.zeros(3))
    (tmp_path / "manifest.json").write_text(_json.dumps({
        "format_version": 2, "elbo_trace": [-1.0], "n_iterations": 1,
        "converged": False, "metadata": {}, "param_names": ["a"],
        "diagnostic_traces": {}, "dict_param_keys": {}}))
    assert load_result(tmp_path).n_iterations == 1
    save_result(_res(2, 2.0), tmp_path)
    assert not (tmp_path / "params").exists() and not (tmp_path / "traces").exists()
    assert load_result(tmp_path).n_iterations == 2


def test_no_tmp_files_left_and_nothing_renamed_but_the_manifest(tmp_path, monkeypatch):
    """The arrays are written in place in their fresh directory; the only rename is
    the manifest's (temp file, then os.replace)."""
    import os
    from spark_vi.io.export import save_result
    renamed = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (renamed.append(str(b)), real(a, b))[1])
    save_result(_res(1, 1.0, trace=True), tmp_path)
    save_result(_res(2, 2.0, trace=True), tmp_path)
    assert renamed == [str(tmp_path / "manifest.json")] * 2
    assert not [p for p in tmp_path.rglob("*.tmp")]


def test_stale_params_dirs_never_names_current_or_other_files():
    from spark_vi.io.export import _stale_params_dirs
    names = ["manifest.json", "params", "traces", "params_1_ab", "params_2_cd",
             "paramsx", "other", "heads"]
    assert _stale_params_dirs(names, "params_2_cd") == ["params", "params_1_ab", "traces"]
