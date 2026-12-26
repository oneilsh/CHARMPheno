"""Tests for `analysis.sim.run`: paired statistics, verdicts and the selections.

Every test builds per-seed score dicts by hand, so the expected means, paired sds and
verdicts are computable from the numbers in the test. The score keys are the ones
`analysis.sim.run.KEYS` names; a dict built here carries only those keys.
"""
import math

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
