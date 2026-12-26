"""Tests for `analysis.sim.run`: paired statistics, verdicts and the selections.

Every test builds per-seed score dicts by hand, so the expected means, paired sds and
verdicts are computable from the numbers in the test. The score keys are the ones
`analysis.sim.run.KEYS` names; a dict built here carries only those keys.
"""
import math
from pathlib import Path

import numpy as np
import pytest

from analysis.sim.run import (KEYS, in_contention, paired, phase2_leaders,
                              starved_count, verdict)

SEEDS = range(5)
BASE_LEAK = [0.30, 0.31, 0.29, 0.30, 0.32]
BASE_CAP = [0.40, 0.42, 0.38, 0.41, 0.39]
BASE_LEAF = [0.70, 0.71, 0.69, 0.72, 0.70]


def _scores(leak, cap, leaf, starved=None, flat=None):
    starved = starved or [[] for _ in SEEDS]
    flat = flat or [[] for _ in SEEDS]
    return {s: {KEYS["leak"]: leak[s], KEYS["leak_all"]: leak[s] * 0.9,
                KEYS["capture"]: cap[s], KEYS["leaf"]: leaf[s],
                KEYS["starved_nodes"]: starved[s], KEYS["flat_nodes"]: flat[s]}
            for s in SEEDS}


def _shift(xs, ds):
    return [x + d for x, d in zip(xs, ds)]


BASE = _scores(BASE_LEAK, BASE_CAP, BASE_LEAF)
SMALL = [0.001, -0.002, 0.0, 0.002, -0.001]     # noise with mean 0, sd ~0.0016


# ---------------------------------------------------------------- paired

def test_paired_mean_sd_n():
    var = _scores(_shift(BASE_LEAK, [-0.05, -0.04, -0.06, -0.05, -0.05]),
                  BASE_CAP, BASE_LEAF)
    res = {"b": BASE, "v": var}
    m, sd, n = paired(res, "b", "v", KEYS["leak"])
    d = np.array([-0.05, -0.04, -0.06, -0.05, -0.05])
    assert n == 5
    assert m == pytest.approx(d.mean())
    assert sd == pytest.approx(d.std(ddof=1))


def test_paired_uses_common_finite_seeds_only():
    var = _scores(_shift(BASE_LEAK, [-0.1, -0.2, -0.3, -0.4, -0.5]), BASE_CAP, BASE_LEAF)
    var[3][KEYS["leak"]] = float("nan")
    del var[4]
    m, sd, n = paired({"b": BASE, "v": var}, "b", "v", KEYS["leak"])
    assert n == 3
    assert m == pytest.approx(-0.2)
    assert sd == pytest.approx(0.1)


def test_paired_accepts_a_callable_metric():
    st = [["x"], ["x", "y"], [], ["x"], ["x"]]
    var = _scores(BASE_LEAK, BASE_CAP, BASE_LEAF, starved=st, flat=[["x"]] * 5)
    m, sd, n = paired({"b": BASE, "v": var}, "b", "v", starved_count)
    # union of starved and flat per seed: 1, 2, 1, 1, 1
    assert (m, n) == (pytest.approx(1.2), 5)


def test_paired_one_seed_has_nan_sd():
    var = _scores(BASE_LEAK, BASE_CAP, BASE_LEAF)
    m, sd, n = paired({"b": {0: BASE[0]}, "v": {0: var[0]}}, "b", "v", KEYS["leak"])
    assert n == 1 and m == 0.0 and math.isnan(sd)


# ---------------------------------------------------------------- verdict

def test_verdict_win_on_leak_with_capture_held():
    var = _scores(_shift(BASE_LEAK, [-0.05, -0.051, -0.049, -0.05, -0.052]),
                  _shift(BASE_CAP, SMALL), _shift(BASE_LEAF, SMALL))
    v = verdict({"b": BASE, "v": var}, "b", "v")
    assert v.win
    assert v.improved == ["leak"]


def test_verdict_win_on_capture_with_leak_held():
    var = _scores(_shift(BASE_LEAK, SMALL),
                  _shift(BASE_CAP, [0.05, 0.06, 0.05, 0.055, 0.05]), BASE_LEAF)
    v = verdict({"b": BASE, "v": var}, "b", "v")
    assert v.win and v.improved == ["capture"]


def test_verdict_leak_win_but_capture_worse_by_more_than_one_sd_is_no_win():
    var = _scores(_shift(BASE_LEAK, [-0.05, -0.051, -0.049, -0.05, -0.052]),
                  _shift(BASE_CAP, [-0.05, -0.06, -0.04, -0.05, -0.055]), BASE_LEAF)
    v = verdict({"b": BASE, "v": var}, "b", "v")
    assert not v.win
    assert "leak" in v.improved
    assert any("capture worse" in r for r in v.reasons)


def test_verdict_leaf_drop_is_no_win():
    var = _scores(_shift(BASE_LEAK, [-0.05, -0.051, -0.049, -0.05, -0.052]), BASE_CAP,
                  _shift(BASE_LEAF, [-0.03, -0.031, -0.029, -0.03, -0.032]))
    v = verdict({"b": BASE, "v": var}, "b", "v")
    assert not v.win
    assert any("leaf" in r for r in v.reasons)


def test_verdict_starved_up_is_no_win():
    var = _scores(_shift(BASE_LEAK, [-0.05, -0.051, -0.049, -0.05, -0.052]), BASE_CAP,
                  BASE_LEAF, starved=[["n1"], [], [], [], []])
    v = verdict({"b": BASE, "v": var}, "b", "v")
    assert not v.win
    assert any("starved" in r for r in v.reasons)


def test_verdict_flat_counts_as_starved():
    var = _scores(_shift(BASE_LEAK, [-0.05, -0.051, -0.049, -0.05, -0.052]), BASE_CAP,
                  BASE_LEAF, flat=[["n1"]] * 5)
    assert not verdict({"b": BASE, "v": var}, "b", "v").win


def test_verdict_improvement_within_two_sd_is_no_win():
    # mean -0.02, sd ~0.0158: 1.3 sd, not 2
    var = _scores(_shift(BASE_LEAK, [-0.04, -0.01, -0.03, 0.0, -0.02]), BASE_CAP,
                  BASE_LEAF)
    v = verdict({"b": BASE, "v": var}, "b", "v")
    assert not v.win and v.improved == []


# ---------------------------------------------------------------- contention

def _timing_results(al_leak, last_leak, al_cap=None, last_cap=None):
    return {
        "start": BASE,
        "after_leaves": _scores(_shift(BASE_LEAK, al_leak),
                                _shift(BASE_CAP, al_cap or [0] * 5), BASE_LEAF),
        "last": _scores(_shift(BASE_LEAK, last_leak),
                        _shift(BASE_CAP, last_cap or [0] * 5), BASE_LEAF),
    }


KEYMAP = {"start": "start", "after_leaves": "after_leaves", "last": "last"}
CLEAR = [-0.05, -0.051, -0.049, -0.05, -0.052]          # a clear leak win


def test_contention_capped_at_two_winners_first():
    # both win; last within 1 sd of after_leaves on both: start + one more
    res = _timing_results(CLEAR, _shift(CLEAR, [0.001, -0.001, 0.0, 0.0, 0.001]))
    got = in_contention(res, KEYMAP)
    assert got[0] == "start"
    assert len(got) == 2


def test_contention_two_winners_larger_z_goes_on():
    # last wins more strongly than after_leaves
    al = [-0.02, -0.021, -0.019, -0.02, -0.022]
    res = _timing_results(al, [-0.08, -0.081, -0.079, -0.08, -0.082])
    assert in_contention(res, KEYMAP) == ["start", "last"]


def test_contention_near_best_non_winner_goes_on():
    # nothing wins (after_leaves noisy), but after_leaves is best on leak and start
    # is within 1 paired sd of it on both scores
    noisy = [-0.04, 0.02, -0.03, 0.01, -0.01]
    res = _timing_results(noisy, [0.05, 0.051, 0.049, 0.05, 0.052])
    assert in_contention(res, KEYMAP) == ["start", "after_leaves"]


def test_contention_only_start_when_others_clearly_worse():
    worse = [0.05, 0.051, 0.049, 0.05, 0.052]
    res = _timing_results(worse, _shift(worse, [0.01] * 5))
    assert in_contention(res, KEYMAP) == ["start"]


def test_contention_simpler_first_among_near_best_non_winners():
    # neither wins; both near the best (start): simplicity order picks after_leaves
    res = _timing_results([0.001, -0.002, 0.0, 0.002, -0.001],
                          [-0.001, 0.002, 0.0, -0.002, 0.001])
    assert in_contention(res, KEYMAP) == ["start", "after_leaves"]


# ---------------------------------------------------------------- phase-2 leaders

def test_phase2_leaders_take_the_winning_rule_per_timing_and_drop_the_baseline():
    win = _scores(_shift(BASE_LEAK, CLEAR), BASE_CAP, BASE_LEAF)
    res = {"start+balanced": BASE, "start+subtree": BASE, "start+intersection": win,
           "after_leaves+balanced": BASE, "after_leaves+subtree": BASE,
           "after_leaves+intersection": BASE}
    got = phase2_leaders(res, ["start", "after_leaves"],
                         ["balanced", "subtree", "intersection"])
    # start: intersection wins against start+balanced; after_leaves: nothing wins, so
    # balanced, which is a variant other than the baseline
    assert got == ["start+intersection", "after_leaves+balanced"]


def test_phase2_leaders_empty_when_only_start_and_nothing_wins():
    res = {"start+balanced": BASE, "start+subtree": BASE, "start+intersection": BASE}
    assert phase2_leaders(res, ["start"], ["balanced", "subtree", "intersection"]) == []


# ---------------------------------------------------------------- save / rescore

@pytest.mark.slow
@pytest.mark.gate_options
@pytest.mark.parametrize("rule", ["balanced", "intersection"])
def test_saved_params_rescore_to_the_same_scores(tiny_world, tmp_path, rule):
    from analysis.sim.fit import run_variant
    from analysis.sim.run import load_params, rebuild_fit, save_params
    from analysis.sim.score import score
    fit = run_variant(tiny_world, timing="after_leaves", seed_rule=rule, seed=3, iters=12)
    want = score(tiny_world, fit)
    save_params(tmp_path / "f.npz", fit.global_params)
    gp = load_params(tmp_path / "f.npz")
    assert set(gp) == set(fit.global_params)
    for k, v in fit.global_params.items():
        np.testing.assert_array_equal(gp[k], np.asarray(v))
    rec = {"settings": fit.settings, "fit_s": fit.wall_s, "iters": fit.iters}
    got = score(tiny_world, rebuild_fit(tiny_world, gp, rec))
    for k in ("leak", "leak_all", "shared_capture", "spec_capture_leaf", "starved",
              "flat", "js_mean"):
        assert got[k] == pytest.approx(want[k], nan_ok=True), k


# ---------------------------------------------------------------- fix round

def test_zero_sd_improvement_wins_and_z_is_infinite():
    # every seed improves leak by exactly 0.05: paired sd 0
    base = _scores([0.30] * 5, BASE_CAP, BASE_LEAF)
    var = _scores([0.25] * 5, BASE_CAP, BASE_LEAF)
    v = verdict({"b": base, "v": var}, "b", "v")
    assert v.diffs["leak"][1] == 0.0
    assert v.win and v.improved == ["leak"] and v.z == math.inf


def test_zero_sd_float_noise_is_not_an_improvement():
    # a constant difference of 1e-15 (sd 0) is below the absolute tolerance
    base = _scores([0.30] * 5, [0.40] * 5, [0.70] * 5)
    var = _scores([0.30 - 1e-15] * 5, [0.40 - 1e-15] * 5, [0.70 - 1e-15] * 5)
    v = verdict({"b": base, "v": var}, "b", "v")
    assert v.improved == []
    assert not any("worse" in r or "leaf" in r for r in v.reasons)
    assert v.z == 0.0


def test_verdict_table_z_agrees_with_the_verdict_at_zero_sd():
    from analysis.sim.run import results_markdown
    base = _scores([0.30] * 5, BASE_CAP, BASE_LEAF)
    var = _scores([0.25] * 5, BASE_CAP, BASE_LEAF)
    md = results_markdown({"b": base, "v": var}, "b", ["v"], [])
    row = [ln for ln in md.splitlines() if ln.startswith("| v |") and "win" in ln][0]
    assert "yes (∞ sd)" in row and "**win**" in row


def test_fallback_leader_counts_zero_sd_improvements():
    from analysis.sim.run import fallback_leader
    base = _scores([0.30] * 5, [0.40] * 5, BASE_LEAF)
    exact = _scores([0.30] * 5, [0.45] * 5, BASE_LEAF)          # +0.05, sd 0
    noisy = _scores(_shift([0.30] * 5, [-0.04, -0.06, -0.05, -0.03, -0.07]),
                    [0.40] * 5, BASE_LEAF)                      # z about 3.2
    assert fallback_leader({"b": base, "exact": exact, "noisy": noisy}, "b") == "exact"
    assert fallback_leader({"b": base, "noisy": noisy}, "b") == "noisy"


def test_phase2_leaders_tie_breaks_by_rule_order_not_name():
    # subtree and intersection win equally (same z): the earlier rule in the order
    # goes on, whatever the names sort to
    win = _scores(_shift(BASE_LEAK, CLEAR), BASE_CAP, BASE_LEAF)
    res = {"after_leaves+balanced": BASE, "after_leaves+subtree": win,
           "after_leaves+intersection": win}
    assert phase2_leaders(res, ["after_leaves"]) == ["after_leaves+subtree"]
    assert phase2_leaders(res, ["after_leaves"],
                          ("balanced", "intersection", "subtree")) == [
        "after_leaves+intersection"]


def test_contention_excludes_best_on_one_score_but_worse_on_the_other():
    # the phase-1 configuration: after_leaves best on leak (no win), but 1-2 paired sd
    # worse than start on capture, so not "near the best on both scores"
    al_leak = [-0.004, 0.0, -0.002, -0.003, 0.0]
    al_cap = [-0.002, -0.008, -0.005, -0.003, -0.007]      # mean -0.005, sd ~0.0025
    res = _timing_results(al_leak, [0.05, 0.055, 0.052, 0.054, 0.058],
                          al_cap=al_cap, last_cap=[-0.013] * 5)
    m, sd, _ = paired(res, "start", "after_leaves", KEYS["capture"])
    assert 1.0 < -m / sd < 2.5
    assert in_contention(res, KEYMAP) == ["start"]


def test_reused_record_must_match_its_task(tmp_world_setting):
    import json as _json
    from analysis.sim.run import RecordMismatch, run_tasks, world_stamp
    runs, kw, thr, world, task = tmp_world_setting
    stored = {k: v for k, v in task.items() if k != "out"}
    stored["world_kw"] = dict(kw, n_docs=4000)
    out = Path(task["out"])
    out.parent.mkdir(parents=True)
    out.write_text(_json.dumps({"task": stored, "world": world_stamp(world),
                                "score": {}}))
    with pytest.raises(RecordMismatch, match="n_docs"):
        run_tasks([task], workers=1, log=lambda m: None)
    stored["world_kw"] = kw
    out.write_text(_json.dumps({"task": stored, "world": world_stamp(world),
                                "score": {"leak": 0.1}}))
    assert run_tasks([task], workers=1, log=lambda m: None)[0]["score"] == {"leak": 0.1}


def test_the_real_default_layout_is_unchanged(tmp_path):
    from analysis.sim.run import DEFAULT_WORLD, make_task
    kw = dict(DEFAULT_WORLD, target_nodes=list(DEFAULT_WORLD["target_nodes"]))
    task = make_task(tmp_path, "default", kw, 18, 4, "start+balanced", 0)
    assert task["out"] == str(tmp_path / "default" / "warm4" / "start+balanced"
                              / "seed0.json")


def test_smoke_settings_get_their_own_run_path(tmp_path):
    from analysis.sim.run import DEFAULT_WORLD, make_task
    kw = dict(DEFAULT_WORLD, target_nodes=list(DEFAULT_WORLD["target_nodes"]))
    real = make_task(tmp_path, "default", kw, 18, 4, "start+balanced", 0)["out"]
    smoke_iters = make_task(tmp_path, "default", kw, 18, 4, "start+balanced", 0,
                            iters=8)["out"]
    smoke_docs = make_task(tmp_path, "default", dict(kw, n_docs=4000), 18, 4,
                           "start+balanced", 0)["out"]
    assert len({real, smoke_iters, smoke_docs}) == 3
    assert "default@" in smoke_iters and "default@" in smoke_docs


# ---------------------------------------------------------------- final-review fixes

@pytest.fixture
def tmp_world_setting(tmp_path, monkeypatch):
    """A runs directory whose tasks build the tiny world (the conftest sources), in
    process (`workers=1`), with the worker's world cache emptied. Returns
    `(runs, world_kw, threshold, world, task)`."""
    import analysis.sim.run as R
    from analysis.sim.world import build_world
    from .conftest import TINY_KW, tiny_sources
    monkeypatch.setattr(R, "_SOURCES", tiny_sources())
    monkeypatch.setattr(R, "_WORLDS", {})
    monkeypatch.setattr(R, "_DONE", set())
    kw = dict(TINY_KW, n_docs=600, branches=list(TINY_KW["branches"]),
              target_nodes=list(TINY_KW["target_nodes"]))
    thr = build_world(tiny_sources(), seed=0, threshold=None,
                      **dict(kw, target_nodes=tuple(kw["target_nodes"])))
    thr = int(thr.meta["threshold"])
    world = R._world(kw, 0, thr)
    task = R.make_task(tmp_path, "tiny", kw, thr, 4, "start+balanced", 0)
    return tmp_path, kw, thr, world, task


def _write_record(task, world_stamp, score=None):
    import json as _json
    out = Path(task["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_json.dumps({"task": {k: v for k, v in task.items() if k != "out"},
                                "world": world_stamp, "score": score or {"leak": 0.1}}))
    return out


def test_world_constant_change_makes_reuse_raise(tmp_world_setting, monkeypatch):
    # A record stamped with the world's fingerprint; then a world constant changes
    # (document length), which leaves V, the kept nodes and the threshold as they
    # were: only the fingerprint can tell, and reuse must refuse the record.
    import analysis.sim.run as R
    import analysis.sim.world as W
    runs, kw, thr, world, task = tmp_world_setting
    stamp = R.world_stamp(world)
    assert set(stamp) == {"threshold", "n_kept", "V", "fingerprint"}
    _write_record(task, stamp)
    assert R.run_tasks([task], workers=1, log=lambda m: None)[0]["score"] == {"leak": 0.1}
    monkeypatch.setattr(W, "DOC_LEN_MEDIAN", W.DOC_LEN_MEDIAN + 7)
    monkeypatch.setattr(R, "_WORLDS", {})
    monkeypatch.setattr(R, "_DONE", set())
    changed = R._world(kw, 0, thr)
    assert {k: changed.meta[k] for k in ("threshold", "n_kept", "V")} == {
        k: stamp[k] for k in ("threshold", "n_kept", "V")}
    with pytest.raises(R.RecordMismatch, match="fingerprint"):
        R.run_tasks([task], workers=1, log=lambda m: None)
    # and on rescore
    with pytest.raises(R.RecordMismatch, match="fingerprint"):
        R.check_world(_json_load(task["out"]), changed, task["out"])


def _json_load(path):
    import json as _json
    return _json.loads(Path(path).read_text())


def test_record_without_fingerprint_is_checked_weakly(tmp_world_setting):
    import analysis.sim.run as R
    runs, kw, thr, world, task = tmp_world_setting
    weak = {k: v for k, v in R.world_stamp(world).items() if k != "fingerprint"}
    _write_record(task, weak)
    logs = []
    R.run_tasks([task], workers=1, log=logs.append)
    assert any("weak" in m for m in logs)
    assert R.check_world(_json_load(task["out"]), world, task["out"]) == "weak"
    _write_record(task, dict(weak, V=weak["V"] + 1))
    R._DONE.clear()
    with pytest.raises(R.RecordMismatch, match="V"):
        R.run_tasks([task], workers=1, log=lambda m: None)
    _write_record(task, None)
    R._DONE.clear()
    with pytest.raises(R.RecordMismatch, match="world"):
        R.run_tasks([task], workers=1, log=lambda m: None)


def test_world_fingerprint_follows_vocab_parents_and_lengths(tiny_world):
    import copy
    from analysis.sim.world import world_fingerprint
    fp = world_fingerprint(tiny_world)
    assert fp == world_fingerprint(copy.copy(tiny_world))
    w = copy.copy(tiny_world)
    w.vocab = tiny_world.vocab[::-1].copy()
    assert world_fingerprint(w) != fp
    w = copy.copy(tiny_world)
    w.docs = list(tiny_world.docs[1:]) + [tiny_world.docs[0]]
    assert world_fingerprint(w) != fp


def test_verdict_raises_when_a_pass_rule_metric_drops_a_seed():
    for key in ("leak", "capture", "leaf"):
        var = _scores(_shift(BASE_LEAK, CLEAR), BASE_CAP, BASE_LEAF)
        var[2][KEYS[key]] = float("nan")
        with pytest.raises(ValueError, match=key):
            verdict({"b": BASE, "v": var}, "b", "v")
    var = _scores(_shift(BASE_LEAK, CLEAR), BASE_CAP, BASE_LEAF)
    del var[4]                                  # a seed missing from the variant
    with pytest.raises(ValueError, match="seed"):
        verdict({"b": BASE, "v": var}, "b", "v")


def test_out_refuses_to_append_a_phase_heading_twice(tmp_path):
    from analysis.sim.run import _append
    doc = tmp_path / "doc.md"
    doc.write_text("# exp\n")
    _append(doc, "## Phase 1 results: x\n\nbody")
    with pytest.raises(FileExistsError, match="Phase 1"):
        _append(doc, "## Phase 1 results: x\n\nbody again")
    assert doc.read_text().count("## Phase 1 results: x") == 1
    _append(doc, "## Phase 1 results: x\n\nbody again", force=True)
    assert doc.read_text().count("## Phase 1 results: x") == 2


def test_tables_only_never_fits(tmp_world_setting, monkeypatch):
    import analysis.sim.run as R
    runs, kw, thr, world, task = tmp_world_setting
    monkeypatch.setattr(R, "MODE", "tables")
    monkeypatch.setattr(R, "run_task", lambda t: pytest.fail("tables-only fitted"))
    with pytest.raises(FileNotFoundError, match="tables"):
        R.run_tasks([task], workers=1, log=lambda m: None)
    _write_record(task, R.world_stamp(world), {"leak": 0.2})
    assert R.run_tasks([task], workers=1, log=lambda m: None)[0]["score"] == {"leak": 0.2}


def test_tables_only_refuses_out(capsys):
    from analysis.sim.run import main
    with pytest.raises(SystemExit):
        main(["--phase", "1", "--tables-only", "--out", "x.md"])
    assert "stdout" in capsys.readouterr().err


def test_score_diff_ignores_wall_times_and_matches_nan():
    from analysis.sim.run import score_diff
    a = {"leak": 0.1, "js_by_height": {"0": float("nan")}, "starved_nodes": [3],
         "score_s": 4.0, "attribution_s": 3.0}
    b = {"leak": 0.1, "js_by_height": {"0": float("nan")}, "starved_nodes": [3],
         "score_s": 9.0, "attribution_s": 1.0}
    assert score_diff(a, b) == ([], 0.0)
    bad, worst = score_diff(a, dict(b, leak=0.1 + 1e-6, starved_nodes=[3, 4]))
    assert bad == ["leak", "starved_nodes"] and worst == pytest.approx(1e-6)


# ---------------------------------------------------------------- corpus-seeded background (exp 0196)

def test_variant_names_carry_the_background_seed():
    from analysis.sim.run import parse_variant, vkey
    assert parse_variant("start+balanced") == ("start", "balanced", "random")
    assert parse_variant("start+balanced+bgcorpus") == ("start", "balanced", "corpus")
    assert vkey("start", "balanced") == "start+balanced"
    assert vkey("start", "balanced", "random") == "start+balanced"
    assert vkey("start", "balanced", "corpus") == "start+balanced+bgcorpus"
    with pytest.raises(ValueError):
        parse_variant("start+balanced+bgmean")


def test_corpus_task_has_its_own_path_and_bg_seed(tmp_path):
    from analysis.sim.run import DEFAULT_WORLD, make_task
    kw = dict(DEFAULT_WORLD, target_nodes=list(DEFAULT_WORLD["target_nodes"]))
    base = make_task(tmp_path, "default", kw, 18, 4, "start+balanced", 0)
    corp = make_task(tmp_path, "default", kw, 18, 4, "start+balanced+bgcorpus", 0)
    assert "bg_seed" not in base            # baseline tasks equal exp 0195's records
    assert corp["bg_seed"] == "corpus"
    assert corp["timing"] == "start" and corp["rule"] == "balanced"
    assert corp["out"] == str(tmp_path / "default" / "warm4" / "start+balanced+bgcorpus"
                              / "seed0.json")


def test_check_record_distinguishes_the_background_seed(tmp_path):
    from analysis.sim.run import (DEFAULT_WORLD, RecordMismatch, check_record,
                                  make_task)
    kw = dict(DEFAULT_WORLD, target_nodes=list(DEFAULT_WORLD["target_nodes"]))
    base = make_task(tmp_path, "default", kw, 18, 4, "start+balanced", 0)
    corp = make_task(tmp_path, "default", kw, 18, 4, "start+balanced+bgcorpus", 0)
    strip = lambda t: {k: v for k, v in t.items() if k != "out"}
    with pytest.raises(RecordMismatch, match="bg_seed"):
        check_record({"task": strip(base)}, corp, "p")
    with pytest.raises(RecordMismatch, match="bg_seed"):
        check_record({"task": strip(corp)}, base, "p")
    check_record({"task": strip(corp)}, corp, "p")
    # an explicit "random" is the default
    check_record({"task": dict(strip(base), bg_seed="random")}, base, "p")


def test_to_results_keys_corpus_records_apart():
    from analysis.sim.run import to_results
    recs = [{"task": {"timing": "start", "rule": "balanced", "seed": 0},
             "score": {"leak": 0.1}},
            {"task": {"timing": "start", "rule": "balanced", "seed": 0,
                      "bg_seed": "corpus"}, "score": {"leak": 0.2}}]
    res = to_results(recs)
    assert res["start+balanced"][0]["leak"] == 0.1
    assert res["start+balanced+bgcorpus"][0]["leak"] == 0.2


def test_bgseed_phase_design():
    from analysis.sim.run import BGSEED_SETTINGS, BGSEED_VARIANTS, PHASE_TITLES
    assert BGSEED_VARIANTS == ("start+balanced", "start+balanced+bgcorpus")
    got = [(w, over, warm, n) for _, w, over, warm, n in BGSEED_SETTINGS]
    assert got == [("default", {}, 4, 5), ("default", {}, 1, 3),
                   ("ml30", {"multilabel_rate": 0.30}, 4, 3)]
    assert "bgseed" in PHASE_TITLES


def test_bgseed_phase_runs_and_tables(tmp_world_setting, monkeypatch, capsys):
    # the phase over the tiny world: fits replaced by canned records, the tables and
    # the summary carry the corpus variant
    import json as _json
    import analysis.sim.run as R
    runs, kw, thr, world, task = tmp_world_setting
    monkeypatch.setattr(R, "BGSEED_SETTINGS",
                        (("tiny warm 4", "tiny", {}, 4, 3),))
    monkeypatch.setattr(R, "_world_kw", lambda args, over: dict(kw, **over))
    monkeypatch.setattr(R, "threshold_for", lambda *a, **k: thr)
    stamp = R.world_stamp(world)

    def fake_run(t):
        corp = t.get("bg_seed") == "corpus"
        s = t["seed"]
        sc = {R.KEYS["leak"]: 0.10 - (0.02 if corp else 0) + 0.001 * s,
              R.KEYS["leak_all"]: 0.05, R.KEYS["capture"]: 0.3 + 0.001 * s,
              R.KEYS["leaf"]: 0.98, R.KEYS["starved_nodes"]: [],
              R.KEYS["flat_nodes"]: []}
        rec = {"task": {k: v for k, v in t.items() if k != "out"}, "world": stamp,
               "score": sc, "fit_s": 1.0, "total_s": 2.0}
        Path(t["out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(t["out"]).write_text(_json.dumps(rec))
        return dict(rec, _world_check="strong")
    monkeypatch.setattr(R, "run_task", fake_run)
    R.main(["--phase", "bgseed", "--runs", str(runs), "--workers", "1"])
    out = capsys.readouterr().out
    assert PHASE_TITLES_BG in out
    assert "start+balanced+bgcorpus" in out and "**win**" in out
    summ = _json.loads((runs / "phasebgseed_summary.json").read_text())
    assert summ["verdicts"]["tiny warm 4"]["win"] is True


PHASE_TITLES_BG = "## Background corpus seed results"


def test_rebuild_fit_rebuilds_the_corpus_class(tiny_world):
    from analysis.sim.fit import CorpusBackgroundLDA
    from analysis.sim.run import rebuild_fit
    from spark_vi.models.topic.dag_gated_lda import DagGatedOnlineLDA
    st = {"seed_rule": "balanced", "seed": 0}
    old = rebuild_fit(tiny_world, {}, {"settings": st, "fit_s": 1, "iters": 2})
    assert type(old.model) is DagGatedOnlineLDA          # exp 0195 records: no bg_seed
    new = rebuild_fit(tiny_world, {}, {"settings": dict(st, bg_seed="corpus"),
                                       "fit_s": 1, "iters": 2})
    assert type(new.model) is CorpusBackgroundLDA
