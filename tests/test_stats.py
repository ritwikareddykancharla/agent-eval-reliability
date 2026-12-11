import math

import numpy as np
import pytest

from evalrel import stats


def test_pass_hat_k_task_matches_combinatorics():
    assert stats.pass_hat_k_task(5, 5, 5) == 1.0
    assert stats.pass_hat_k_task(4, 5, 5) == 0.0
    assert stats.pass_hat_k_task(3, 5, 1) == pytest.approx(0.6)
    assert stats.pass_hat_k_task(3, 5, 2) == pytest.approx(3 / 10)  # C(3,2)/C(5,2)
    with pytest.raises(ValueError):
        stats.pass_hat_k_task(1, 2, 3)


def test_pass_k_is_non_increasing_and_has_intervals():
    m = {"a": [1, 1, 1, 1, 1], "b": [1, 0, 1, 1, 0], "c": [0, 0, 0, 0, 0], "d": [1, 1, 0, 1, 1]}
    rows = stats.pass_k_table(m, [1, 2, 3, 4, 5])
    vals = [r["value"] for r in rows]
    assert vals == sorted(vals, reverse=True)
    assert vals[0] == pytest.approx(np.mean([1, 0.6, 0, 0.8]))
    for r in rows:
        assert r["lo"] <= r["value"] <= r["hi"]


def test_flip_rate_and_within_variance():
    m = {"a": [1, 1, 1], "b": [1, 0, 1], "c": [0, 0, 0], "d": [0, 1, 0]}
    assert stats.flip_rate(m) == 0.5
    # per task c(n-c)/(n(n-1)): 0, 2/6, 0, 2/6
    assert stats.within_task_variance(m) == pytest.approx((1 / 3 + 1 / 3) / 4)


def test_variance_components_all_deterministic_tasks():
    m = {"a": [1, 1, 1], "b": [0, 0, 0]}
    vc = stats.variance_components(m)
    assert vc.within_task == 0
    assert vc.between_task == pytest.approx(0.5)


def test_wilson_bounds():
    lo, hi = stats.wilson(0, 10)
    assert lo == 0 and 0.2 < hi < 0.35
    lo, hi = stats.wilson(10, 10)
    assert hi == pytest.approx(1.0) and 0.65 < lo < 0.8
    assert all(math.isnan(x) for x in stats.wilson(0, 0))


def test_cohen_kappa_known_values():
    assert stats.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert stats.cohen_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == -1.0
    # a judge that always says pass has kappa 0
    assert stats.cohen_kappa([1, 0, 1, 0, 1], [1, 1, 1, 1, 1]) == pytest.approx(0.0)


def test_agreement_metrics_precision_recall():
    truth = [1, 1, 1, 0, 0, 0]
    pred = [1, 1, 0, 1, 0, 0]
    a = stats.agreement_metrics(truth, pred)
    assert (a["tp"], a["fp"], a["fn"], a["tn"]) == (2, 1, 1, 2)
    assert a["precision_pass"] == pytest.approx(2 / 3)
    assert a["recall_pass"] == pytest.approx(2 / 3)
    assert a["recall_fail"] == pytest.approx(2 / 3)


def test_paired_diff_sign_and_ci():
    a = {f"t{i}": [0, 0, 0] for i in range(20)}
    b = {f"t{i}": [1, 1, 1] for i in range(20)}
    d = stats.paired_diff(a, b)
    assert d["diff"] == 1.0 and d["lo"] == 1.0 and d["n_tasks"] == 20


def test_power_is_near_alpha_at_zero_effect():
    ps = np.linspace(0.2, 0.8, 40)
    p0 = stats.power_paired(ps, 0.0, 40, 3, n_sim=4000, seed=1)
    assert 0.02 < p0 < 0.09


def test_mdd_shrinks_with_more_tasks_and_trials():
    rng = np.random.default_rng(0)
    ps = rng.uniform(0.2, 0.9, 40)
    m40 = stats.min_detectable_difference(ps, 40, 1, n_sim=800, seed=3)
    m160 = stats.min_detectable_difference(ps, 160, 1, n_sim=800, seed=3)
    m40k5 = stats.min_detectable_difference(ps, 40, 5, n_sim=800, seed=3)
    assert m160 < m40
    assert m40k5 < m40


def test_shift_for_reaches_target_mean():
    ps = np.array([0.1, 0.5, 0.9])
    s = stats._shift_for(ps, 0.05)
    lp = np.log(ps / (1 - ps))
    assert (1 / (1 + np.exp(-(lp + s)))).mean() - ps.mean() == pytest.approx(0.05, abs=1e-6)


def test_mdd_for_a_drop_exists_when_baseline_is_near_ceiling():
    ps = np.full(40, 0.92)
    assert math.isnan(stats.min_detectable_difference(ps, 40, 1, n_sim=400, seed=2, direction=1))
    drop = stats.min_detectable_difference(ps, 40, 1, n_sim=400, seed=2, direction=-1)
    assert 0 < drop < 0.5
