from dataclasses import dataclass
import numpy as np


@dataclass
class SummaryStats:
    n: int
    mean: float
    std: float
    sem: float
    median: float
    q25: float
    q75: float
    iqr: float
    p95: float
    min_val: float
    max_val: float
    ci95_low: float
    ci95_high: float


def _as_valid_1d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("values must be a non-empty 1D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite numbers")
    return arr


def bootstrap_mean_ci(
    values: np.ndarray,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    batch_size: int = 500,
) -> tuple[float, float]:
    """Compute a percentile bootstrap confidence interval for the sample mean."""
    arr = _as_valid_1d(values)
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must lie strictly between 0 and 1")
    if arr.size == 1:
        return float(arr[0]), float(arr[0])

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    n = arr.size
    start = 0
    while start < n_resamples:
        end = min(start + batch_size, n_resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = arr[idx].mean(axis=1)
        start = end

    alpha = 1.0 - ci
    low, high = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(low), float(high)


def summarize_sample(
    values: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 0,
) -> SummaryStats:
    """Compute parametric, robust quantile, and bootstrap-CI summaries."""
    arr = _as_valid_1d(values)
    n = arr.size
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    sem = float(std / np.sqrt(n)) if n > 1 else 0.0
    q25, median, q75, p95 = np.percentile(arr, [25.0, 50.0, 75.0, 95.0])
    ci_low, ci_high = bootstrap_mean_ci(arr, n_resamples=n_resamples, ci=0.95, seed=seed)

    return SummaryStats(
        n=n,
        mean=mean,
        std=std,
        sem=sem,
        median=float(median),
        q25=float(q25),
        q75=float(q75),
        iqr=float(q75 - q25),
        p95=float(p95),
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
        ci95_low=ci_low,
        ci95_high=ci_high,
    )


def running_mean_and_sem(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute cumulative mean and standard error of the mean via Welford's algorithm."""
    arr = _as_valid_1d(values)
    n = arr.size
    counts = np.arange(1, n + 1, dtype=np.int64)
    means = np.empty(n, dtype=np.float64)
    sems = np.empty(n, dtype=np.float64)

    mean = 0.0
    m2 = 0.0
    for i, x in enumerate(arr, start=1):
        delta = x - mean
        mean += delta / i
        delta2 = x - mean
        m2 += delta * delta2
        means[i - 1] = mean
        if i > 1:
            variance = max(m2 / (i - 1), 0.0)
            sems[i - 1] = np.sqrt(variance / i)
        else:
            sems[i - 1] = np.nan

    return counts, means, sems


def fit_scaling_exponent(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """Fit y ~ C * x^p in log-log space and return (slope p, intercept ln C)."""
    x_arr = _as_valid_1d(xs)
    y_arr = _as_valid_1d(ys)
    if x_arr.size != y_arr.size or x_arr.size < 2:
        raise ValueError("xs and ys must have equal length >= 2")
    if np.any(x_arr <= 0.0) or np.any(y_arr <= 0.0):
        raise ValueError("xs and ys must be strictly positive for log-log fitting")

    slope, intercept = np.polyfit(np.log(x_arr), np.log(y_arr), deg=1)
    return float(slope), float(intercept)


def compare_distributions(values_a: np.ndarray, values_b: np.ndarray) -> dict[str, float]:
    """Compare two paired error samples (lower is better)."""
    a = _as_valid_1d(values_a)
    b = _as_valid_1d(values_b)
    if a.size != b.size:
        raise ValueError("values_a and values_b must have equal length")

    med_a = float(np.median(a))
    med_b = float(np.median(b))
    ratio = med_a / med_b if med_b > 0.0 else float("nan")
    return {
        "median_a": med_a,
        "median_b": med_b,
        "median_ratio_a_over_b": float(ratio),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "a_better_fraction": float(np.mean(a < b)),
    }
