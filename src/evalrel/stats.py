"""Statistics used by every study: pass^k, bootstrap and Wilson intervals, flip rates, variance
components, judge agreement, and the minimum detectable difference by simulation."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

Matrix = dict[str, list[int]]  # task -> list of 0/1 outcomes, one per trial


# --------------------------------------------------------------------------- pass^k
def pass_hat_k_task(c: int, n: int, k: int) -> float:
    """Unbiased estimate of P(all k of k fresh trials pass) from c passes in n trials (tau-bench)."""
    if k > n:
        raise ValueError("k cannot exceed the number of trials")
    return math.comb(c, k) / math.comb(n, k)


def pass_hat_k(matrix: Matrix, k: int) -> float:
    return float(np.mean([pass_hat_k_task(sum(v), len(v), k) for v in matrix.values()]))


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    stat: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap over the first axis (tasks)."""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    if arr.ndim == 1 and stat is np.mean:
        boots = arr[idx].mean(axis=1)
    else:
        boots = np.array([stat(arr[i]) for i in idx])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def pass_k_table(matrix: Matrix, ks: Sequence[int], *, seed: int = 0) -> list[dict[str, float]]:
    rows = []
    for k in ks:
        per_task = np.array([pass_hat_k_task(sum(v), len(v), k) for v in matrix.values()])
        lo, hi = bootstrap_ci(per_task, seed=seed + k)
        rows.append({"k": k, "value": float(per_task.mean()), "lo": lo, "hi": hi})
    return rows


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


# --------------------------------------------------------------------------- noise
def flip_rate(matrix: Matrix) -> float:
    """Share of tasks that both passed and failed across identical runs."""
    return float(np.mean([0 < sum(v) < len(v) for v in matrix.values()]))


def within_task_variance(matrix: Matrix) -> float:
    """Mean over tasks of the unbiased per-task Bernoulli variance c(n-c)/(n(n-1))."""
    vals = [sum(v) * (len(v) - sum(v)) / (len(v) * (len(v) - 1)) for v in matrix.values() if len(v) > 1]
    return float(np.mean(vals))


@dataclass
class VarianceComponents:
    between_task: float  # variance of true per-task success probabilities
    within_task: float  # mean trial-to-trial Bernoulli variance
    se_pass1: float  # standard error of pass^1 with this many tasks and trials


def variance_components(matrix: Matrix) -> VarianceComponents:
    ps = np.array([np.mean(v) for v in matrix.values()])
    k = int(np.mean([len(v) for v in matrix.values()]))
    w = within_task_variance(matrix)
    b = max(0.0, float(np.var(ps, ddof=1)) - w / k)
    t = len(ps)
    return VarianceComponents(b, w, math.sqrt(b / t + w / (t * k)))


def bootstrap_stat_over_tasks(
    matrix: Matrix, fn: Callable[[Matrix], float], *, n_boot: int = 4000, seed: int = 0
) -> tuple[float, float]:
    keys = list(matrix)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        vals.append(fn({f"{i}": matrix[keys[j]] for i, j in enumerate(pick)}))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


# --------------------------------------------------------------------------- paired comparisons
def paired_diff(a: Matrix, b: Matrix, *, seed: int = 0) -> dict[str, float]:
    """Mean per-task difference in success rate (b - a) over shared tasks, with a bootstrap 95% CI."""
    keys = sorted(set(a) & set(b))
    d = np.array([np.mean(b[t]) - np.mean(a[t]) for t in keys])
    lo, hi = bootstrap_ci(d, seed=seed)
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "n_tasks": len(keys)}


def paired_diff_values(a: dict[str, float], b: dict[str, float], *, seed: int = 0) -> dict[str, float]:
    keys = sorted(set(a) & set(b))
    d = np.array([b[t] - a[t] for t in keys])
    lo, hi = bootstrap_ci(d, seed=seed)
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "n_tasks": len(keys)}


def paired_pass_k_diff(a: Matrix, b: Matrix, k: int, *, seed: int = 0) -> dict[str, float]:
    keys = sorted(set(a) & set(b))
    d = np.array([pass_hat_k_task(sum(b[t]), len(b[t]), k) - pass_hat_k_task(sum(a[t]), len(a[t]), k) for t in keys])
    lo, hi = bootstrap_ci(d, seed=seed)
    return {"diff": float(d.mean()), "lo": lo, "hi": hi, "n_tasks": len(keys)}


# --------------------------------------------------------------------------- minimum detectable difference
def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1 - p))


def _shift_for(ps: np.ndarray, delta: float) -> float:
    """Logit shift that moves the mean success probability by `delta` (negative for a drop)."""
    lp = _logit(np.clip(ps, 1e-3, 1 - 1e-3))
    base = ps.mean()
    lo, hi = (0.0, 12.0) if delta >= 0 else (-12.0, 0.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(lp + mid)))).mean() - base < delta:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def shrunk_task_probs(matrix: Matrix, prior_strength: float = 1.0) -> np.ndarray:
    """Per-task success probabilities with a Beta(a,b) prior centred on the pooled rate. Without it,
    tasks observed 5/5 or 0/5 would be treated as having no trial-to-trial noise at all."""
    pooled = np.mean([np.mean(v) for v in matrix.values()])
    a, b = prior_strength * pooled, prior_strength * (1 - pooled)
    return np.array([(sum(v) + a) / (len(v) + a + b) for v in matrix.values()])


def power_paired(
    ps: np.ndarray, delta: float, n_tasks: int, k: int, *, n_sim: int = 2000, seed: int = 0, z_crit: float = 1.959964
) -> float:
    """Power of a two-sided paired z-test on per-task success-rate differences when agent B's
    success probability on every task is agent A's shifted by a constant on the logit scale,
    chosen so the mean rises by `delta`. Tasks are drawn with replacement from `ps`."""
    rng = np.random.default_rng(seed)
    shift = _shift_for(ps, delta)
    lp = _logit(np.clip(ps, 1e-3, 1 - 1e-3))
    pb_all = 1 / (1 + np.exp(-(lp + shift)))
    idx = rng.integers(0, len(ps), size=(n_sim, n_tasks))
    pa, pb = ps[idx], pb_all[idx]
    ca = rng.binomial(k, pa)
    cb = rng.binomial(k, pb)
    d = (cb - ca) / k
    mean = d.mean(axis=1)
    sd = d.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        zstat = np.where(sd > 0, mean / (sd / math.sqrt(n_tasks)), 0.0)
    return float(np.mean(np.abs(zstat) > z_crit))


def min_detectable_difference(
    ps: np.ndarray,
    n_tasks: int,
    k: int,
    *,
    power: float = 0.8,
    n_sim: int = 2000,
    seed: int = 0,
    step: float = 0.01,
    direction: int = 1,
) -> float:
    """Smallest change in mean pass^1 (in steps of `step`) detected with the given power.
    `direction=1` looks for a rise, `-1` for a drop (a regression). NaN if no change within the
    room between the current mean and 1 (or 0) reaches the power."""
    room = (1 - float(ps.mean())) if direction > 0 else float(ps.mean())
    delta = step
    while delta < room - 1e-9:
        if power_paired(ps, direction * delta, n_tasks, k, n_sim=n_sim, seed=seed) >= power:
            return round(delta, 4)
        delta += step
    return float("nan")


# --------------------------------------------------------------------------- judges
def confusion(truth: Sequence[int], pred: Sequence[int]) -> dict[str, int]:
    tp = sum(1 for t, p in zip(truth, pred, strict=True) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(truth, pred, strict=True) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(truth, pred, strict=True) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(truth, pred, strict=True) if t == 0 and p == 0)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    pa1, pb1 = sum(a) / n, sum(b) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement_metrics(truth: Sequence[int], pred: Sequence[int]) -> dict[str, float]:
    """Precision and recall of the verdict "pass" against ground truth, plus kappa and accuracy."""
    c = confusion(truth, pred)
    n = len(truth)
    prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else float("nan")
    rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else float("nan")
    fail_recall = c["tn"] / (c["tn"] + c["fp"]) if c["tn"] + c["fp"] else float("nan")
    return {
        **c,
        "n": n,
        "accuracy": (c["tp"] + c["tn"]) / n if n else float("nan"),
        "precision_pass": prec,
        "precision_pass_ci": list(wilson(c["tp"], c["tp"] + c["fp"])),
        "recall_pass": rec,
        "recall_pass_ci": list(wilson(c["tp"], c["tp"] + c["fn"])),
        "recall_fail": fail_recall,
        "recall_fail_ci": list(wilson(c["tn"], c["tn"] + c["fp"])),
        "kappa": cohen_kappa(list(truth), list(pred)),
        "judged_pass_rate": (c["tp"] + c["fp"]) / n if n else float("nan"),
        "true_pass_rate": (c["tp"] + c["fn"]) / n if n else float("nan"),
    }


def kappa_ci(truth: Sequence[int], pred: Sequence[int], *, n_boot: int = 4000, seed: int = 0) -> tuple[float, float]:
    t, p = np.asarray(truth), np.asarray(pred)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        vals.append(cohen_kappa(t[i].tolist(), p[i].tolist()))
    vals = [v for v in vals if not math.isnan(v)]
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def percentile(xs: Sequence[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=float), q)) if len(xs) else float("nan")
