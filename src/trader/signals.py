"""Signal processing and stationary feature engineering for price series."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from trader.random_walk import DT_DAILY, DT_MINUTE, MINUTES_PER_DAY

FeatureSet = Literal["v1", "v2"]
DEFAULT_FEATURE_SET: FeatureSet = "v2"
VALID_FEATURE_SETS: tuple[str, ...] = ("v1", "v2")

EPSILON: float = 1e-8
VR_LAG: int = 5
VR_EPSILON: float = 1e-12
RSI_WINDOW: int = 14
BB_WINDOW: int = 20
BB_NUM_STD: float = 2.0
SMA_SHORT_WINDOW: int = 10
SMA_LONG_WINDOW: int = 50
PULLBACK_WINDOW: int = 20
PULLBACK_MEAN_WINDOW: int = 30
FAST_REGIME_WINDOW: int = 20
_MIN_MULTISCALE_DT: float = 1.0 / 86_400.0

# Multi-scale calendar horizons (in days) used for minute/sub-minute dt.
# "v1": legacy 39-feature (14d warmup) schema for backward compatibility.
# "v2": 49-feature (200d warmup) schema adding 50d/200d macro horizons.
# See docs/signals.md for design rationale, scaling math, and causality guarantees.
_MULTISCALE_RETURN_HORIZONS_V1: tuple[tuple[str, float], ...] = (
    ("1m", DT_MINUTE),
    ("5m", 5.0 / MINUTES_PER_DAY),
    ("15m", 15.0 / MINUTES_PER_DAY),
    ("1h", 1.0 / 24.0),
    ("4h", 4.0 / 24.0),
    ("1d", 1.0),
    ("1w", 7.0),
    ("2w", 14.0),
)
_MULTISCALE_RETURN_HORIZONS_V2: tuple[tuple[str, float], ...] = (
    *_MULTISCALE_RETURN_HORIZONS_V1,
    ("50d", 50.0),
    ("200d", 200.0),
)
_MULTISCALE_RSI_HORIZONS_DAYS: tuple[tuple[str, float], ...] = (
    ("1h", 1.0 / 24.0),
    ("1d", 1.0),
    ("14d", 14.0),
)
_MULTISCALE_BB_HORIZONS_DAYS: tuple[tuple[str, float], ...] = (
    ("1h", 1.0 / 24.0),
    ("1d", 1.0),
    ("1w", 7.0),
)
_MULTISCALE_EMA_HORIZONS_V1: tuple[tuple[str, float], ...] = (
    ("1h", 1.0 / 24.0),
    ("1d", 1.0),
    ("1w", 7.0),
    ("2w", 14.0),
)
_MULTISCALE_EMA_HORIZONS_V2: tuple[tuple[str, float], ...] = (
    *_MULTISCALE_EMA_HORIZONS_V1,
    ("50d", 50.0),
    ("200d", 200.0),
)
_MULTISCALE_EMA_CROSSES_V1: tuple[tuple[str, str], ...] = (
    ("1h", "1d"),
    ("1d", "1w"),
    ("1w", "2w"),
)
_MULTISCALE_EMA_CROSSES_V2: tuple[tuple[str, str], ...] = (
    *_MULTISCALE_EMA_CROSSES_V1,
    ("2w", "50d"),
    ("50d", "200d"),
)
_MULTISCALE_VR_SPECS_DAYS: tuple[tuple[str, float, float], ...] = (
    ("15m_1d", 15.0 / MINUTES_PER_DAY, 1.0),
    ("4h_1w", 4.0 / 24.0, 7.0),
    ("1d_2w", 1.0, 14.0),
)
_MULTISCALE_AUTOCORR_SPECS_DAYS: tuple[tuple[str, float, float], ...] = (
    ("15m_1d", 15.0 / MINUTES_PER_DAY, 1.0),
    ("1h_1w", 1.0 / 24.0, 7.0),
    ("1d_2w", 1.0, 14.0),
)
_MULTISCALE_PULLBACK_SPECS_V1: tuple[tuple[str, float], ...] = (
    ("4h", 4.0 / 24.0),
    ("1d", 1.0),
    ("1w", 7.0),
)
_MULTISCALE_PULLBACK_SPECS_V2: tuple[tuple[str, float], ...] = (
    *_MULTISCALE_PULLBACK_SPECS_V1,
    ("50d", 50.0),
)


def subsample_data(df: pd.DataFrame, freq: str = "h") -> pd.DataFrame:
    """Subsamples the price data to a lower frequency.

    Args:
        df: DataFrame with a 'timestamp' column or DatetimeIndex and prices.
        freq: The target pandas offset alias (e.g., 'h' for hourly, 'D' for daily).

    Returns:
        The subsampled DataFrame with a reset index.
    """
    target_freq = "h" if freq == "H" else freq
    working_df = df.set_index("timestamp") if "timestamp" in df.columns else df
    return working_df.resample(target_freq, label="right").last().dropna().reset_index()


def _validate_price_inputs(
    prices: Sequence[float] | np.ndarray,
    log_ret_window: int,
    zscore_window: int,
    dt: float,
) -> np.ndarray:
    """Validate price series, rolling window parameters, and time step size."""
    if log_ret_window < 1:
        raise ValueError(f"log_ret_window must be >= 1, got {log_ret_window}.")
    if zscore_window < 2:
        raise ValueError(f"zscore_window must be >= 2, got {zscore_window}.")
    if zscore_window < log_ret_window:
        raise ValueError(
            f"zscore_window ({zscore_window}) must be >= "
            f"log_ret_window ({log_ret_window})."
        )
    if isinstance(dt, (bool, np.bool_)) or not isinstance(
        dt, (int, float, np.integer, np.floating)
    ):
        raise ValueError(  # noqa: TRY004
            f"dt must be a real number (not bool), got {type(dt).__name__}."
        )
    dt_val = float(dt)
    if (
        not math.isfinite(dt_val)
        or dt_val <= 0.0
        or dt_val > DT_DAILY
        or (dt_val != DT_DAILY and not (_MIN_MULTISCALE_DT <= dt_val <= DT_MINUTE))
    ):
        raise ValueError(
            f"Unsupported dt={dt}. Supported resolutions are daily (dt == 1.0) "
            "or minute/sub-minute (1/86400 <= dt <= 1/1440)."
        )

    prices_arr = np.asarray(prices, dtype=np.float64)
    if prices_arr.ndim != 1 or prices_arr.size == 0:
        raise ValueError("prices must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(prices_arr)):
        raise ValueError("All prices must be finite (no NaN or Inf values).")
    if np.any(prices_arr <= 0.0):
        raise ValueError("All prices must be strictly positive.")
    return prices_arr


def _steps_for_days(days: float, dt: float, minimum: int = 1) -> int:
    """Convert a calendar horizon in days to an integer bar count for step size dt."""
    return max(minimum, round(days / dt))


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Compute O(N) causal trailing rolling mean via pandas Cython engine."""
    if values.shape[0] < window:
        return np.full(values.shape[0], np.nan, dtype=np.float64)
    return (
        pd.Series(values, dtype=np.float64)
        .rolling(window=window, min_periods=window)
        .mean()
        .to_numpy(dtype=np.float64)
    )


def _rolling_var(values: np.ndarray, window: int, ddof: int = 1) -> np.ndarray:
    """Compute O(N) causal trailing rolling variance via pandas Cython engine."""
    if values.shape[0] < window:
        return np.full(values.shape[0], np.nan, dtype=np.float64)
    raw = (
        pd.Series(values, dtype=np.float64)
        .rolling(window=window, min_periods=window)
        .var(ddof=ddof)
        .to_numpy(dtype=np.float64)
    )
    return np.maximum(raw, 0.0)


def _rolling_std(values: np.ndarray, window: int, ddof: int = 1) -> np.ndarray:
    """Compute O(N) causal trailing rolling std via pandas Cython engine."""
    return np.sqrt(_rolling_var(values, window=window, ddof=ddof))


def _rolling_max(values: np.ndarray, window: int) -> np.ndarray:
    """Compute O(N) causal trailing rolling maximum via pandas Cython engine."""
    if values.shape[0] < window:
        return np.full(values.shape[0], np.nan, dtype=np.float64)
    return (
        pd.Series(values, dtype=np.float64)
        .rolling(window=window, min_periods=window)
        .max()
        .to_numpy(dtype=np.float64)
    )


def _compute_ema(values: np.ndarray, span: int) -> np.ndarray:
    """Compute O(N) causal exponential moving average with full-span warmup."""
    if values.shape[0] < span:
        return np.full(values.shape[0], np.nan, dtype=np.float64)
    return (
        pd.Series(values, dtype=np.float64)
        .ewm(span=span, min_periods=span, adjust=False)
        .mean()
        .to_numpy(dtype=np.float64)
    )


def _compute_rolling_return_moments(
    log_ret: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute O(N) trailing mean, std, and sample variance of 1-step log returns."""
    n = log_ret.shape[0]
    roll_mean = np.full(n, np.nan, dtype=np.float64)
    roll_var = np.full(n, np.nan, dtype=np.float64)
    if n > window:
        ret_series = pd.Series(log_ret[1:], dtype=np.float64)
        roller = ret_series.rolling(window=window, min_periods=window)
        roll_mean[1:] = roller.mean().to_numpy(dtype=np.float64)
        roll_var[1:] = np.maximum(roller.var(ddof=1).to_numpy(dtype=np.float64), 0.0)
    roll_std = np.sqrt(roll_var)
    return roll_mean, roll_std, roll_var


def _compute_log_prices_and_returns(
    prices_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute log prices and 1-step log returns (with leading NaN)."""
    n = prices_arr.shape[0]
    log_prices = np.log(prices_arr)
    log_ret = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        log_ret[1:] = np.diff(log_prices)
    return log_prices, log_ret


def _compute_log_return_stats(
    prices_arr: np.ndarray,
    zscore_window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute log prices, 1-step log returns, and trailing W-step moments."""
    log_prices, log_ret = _compute_log_prices_and_returns(prices_arr)
    roll_mean, roll_std, roll_var = _compute_rolling_return_moments(
        log_ret, window=zscore_window
    )
    return log_prices, log_ret, roll_mean, roll_std, roll_var


def _compute_normalized_log_returns(
    log_ret: np.ndarray,
    roll_mean: np.ndarray,
    roll_std: np.ndarray,
    log_ret_window: int,
) -> np.ndarray:
    """Compute k-step rolling log returns standardized by trailing W-step Z-score."""
    n = log_ret.shape[0]
    r_window = np.full((n, log_ret_window), np.nan, dtype=np.float64)
    if n >= log_ret_window:
        r_window[log_ret_window - 1 :] = sliding_window_view(
            log_ret, window_shape=log_ret_window
        )

    return (r_window - roll_mean[:, np.newaxis]) / (roll_std[:, np.newaxis] + EPSILON)


def _compute_log_variance_ratio(
    log_prices: np.ndarray,
    var_1: np.ndarray,
    window: int,
    lag: int = VR_LAG,
) -> tuple[np.ndarray, int]:
    """Compute O(N) clipped causal log q-step Variance Ratio over trailing window."""
    n = log_prices.shape[0]
    var_q = np.full(n, np.nan, dtype=np.float64)
    vr_count = max(window - lag + 1, 2)
    first_valid = lag + vr_count - 1
    if n > first_valid:
        r_q = log_prices[lag:] - log_prices[:-lag]
        var_q[lag:] = _rolling_var(r_q, window=vr_count, ddof=1)

    vr_q = (var_q + lag * VR_EPSILON) / (lag * (var_1 + VR_EPSILON))
    return np.clip(np.log(vr_q), -1.0, 1.0), first_valid


def _compute_expanding_variance(values: np.ndarray) -> np.ndarray:
    """Compute O(N) causal expanding sample variance (ddof=1) via pandas."""
    if values.shape[0] < 2:
        return np.full(values.shape[0], np.nan, dtype=np.float64)
    raw = (
        pd.Series(values, dtype=np.float64)
        .expanding(min_periods=2)
        .var(ddof=1)
        .to_numpy(dtype=np.float64)
    )
    return np.maximum(raw, 0.0)


def _compute_expanding_return_variance(log_ret: np.ndarray) -> np.ndarray:
    """Compute O(N) causal expanding sample variance of 1-step log returns."""
    exp_var_1 = np.full(log_ret.shape[0], np.nan, dtype=np.float64)
    if log_ret.shape[0] > 2:
        exp_var_1[1:] = _compute_expanding_variance(log_ret[1:])
    return exp_var_1


def _lagged_return_pairs(
    log_prices: np.ndarray,
    lag: int,
) -> tuple[pd.Series, pd.Series]:
    """Build consecutive non-overlapping lag-q log return series (u, v)."""
    r_q = log_prices[lag:] - log_prices[:-lag]
    return (
        pd.Series(r_q[:-lag], dtype=np.float64),
        pd.Series(r_q[lag:], dtype=np.float64),
    )


def _clipped_pearson_corr(
    cov: np.ndarray,
    var_u: np.ndarray,
    var_v: np.ndarray,
    eps: float | np.ndarray,
) -> np.ndarray:
    """Compute epsilon-stabilized Pearson correlation clipped to [-1, 1]."""
    safe_var_u = np.maximum(var_u, 0.0)
    safe_var_v = np.maximum(var_v, 0.0)
    return np.clip(cov / (np.sqrt(safe_var_u * safe_var_v) + eps), -1.0, 1.0)


def _compute_rolling_autocorr(
    log_prices: np.ndarray,
    window: int,
    lag: int = 1,
) -> tuple[np.ndarray, int]:
    """Compute O(N) causal trailing lag-q return autocorrelation."""
    n = log_prices.shape[0]
    result = np.full(n, np.nan, dtype=np.float64)
    pair_count = max(window - 2 * lag + 1, 2)
    first_valid = 2 * lag + pair_count - 1
    if n > first_valid:
        u, v = _lagged_return_pairs(log_prices, lag)
        u_win = u.rolling(window=pair_count, min_periods=pair_count)
        v_win = v.rolling(window=pair_count, min_periods=pair_count)
        eps = VR_EPSILON / max(pair_count - 1, 1)
        result[2 * lag :] = _clipped_pearson_corr(
            u_win.cov(v).to_numpy(dtype=np.float64),
            u_win.var(ddof=1).to_numpy(dtype=np.float64),
            v_win.var(ddof=1).to_numpy(dtype=np.float64),
            eps=eps,
        )
    return result, first_valid


def _compute_expanding_autocorr(
    log_prices: np.ndarray,
    lag: int = 1,
) -> tuple[np.ndarray, int]:
    """Compute O(N) causal expanding lag-q return autocorrelation."""
    n = log_prices.shape[0]
    result = np.full(n, np.nan, dtype=np.float64)
    first_valid = 2 * lag + 1
    if n > first_valid:
        u, v = _lagged_return_pairs(log_prices, lag)
        u_win = u.expanding(min_periods=2)
        v_win = v.expanding(min_periods=2)
        counts = np.arange(1, len(u) + 1, dtype=np.float64)
        eps = VR_EPSILON / np.maximum(counts - 1.0, 1.0)
        result[2 * lag :] = _clipped_pearson_corr(
            u_win.cov(v).to_numpy(dtype=np.float64),
            u_win.var(ddof=1).to_numpy(dtype=np.float64),
            v_win.var(ddof=1).to_numpy(dtype=np.float64),
            eps=eps,
        )
    return result, first_valid


def _compute_expanding_log_variance_ratio(
    log_prices: np.ndarray,
    exp_var_1: np.ndarray,
    lag: int = VR_LAG,
) -> np.ndarray:
    """Compute O(N) clipped causal expanding log q-step Variance Ratio."""
    n = log_prices.shape[0]
    exp_var_q = np.full(n, np.nan, dtype=np.float64)
    if n > lag + 1:
        r_q = log_prices[lag:] - log_prices[:-lag]
        exp_var_q[lag:] = _compute_expanding_variance(r_q)

    vr_q = (exp_var_q + lag * VR_EPSILON) / (lag * (exp_var_1 + VR_EPSILON))
    return np.clip(np.log(vr_q), -1.0, 1.0)


def _compute_mean_pullback(
    prices_arr: np.ndarray,
    pullback_window: int = PULLBACK_WINDOW,
    mean_window: int = PULLBACK_MEAN_WINDOW,
) -> tuple[np.ndarray, int]:
    """Compute O(N) trailing mean of rolling fractional pullback from local peak."""
    roll_peak = _rolling_max(prices_arr, pullback_window)
    pullback = (roll_peak - prices_arr) / (roll_peak + EPSILON)
    mean_pullback = _rolling_mean(pullback, mean_window)
    first_valid = pullback_window + mean_window - 2
    return mean_pullback, first_valid


def _compute_centered_rsi(
    prices_arr: np.ndarray,
    window: int = RSI_WINDOW,
) -> np.ndarray:
    """Compute zero-centered Wilder RSI in [-0.5, 0.5] over ``window`` bars."""
    prices_series = pd.Series(prices_arr, dtype=np.float64)
    delta = prices_series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    alpha = 1.0 / window
    avg_gain = gain.ewm(alpha=alpha, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, min_periods=window, adjust=False).mean()

    rs = avg_gain.to_numpy(dtype=np.float64) / (
        avg_loss.to_numpy(dtype=np.float64) + EPSILON
    )
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi / 100.0) - 0.5


def _compute_bollinger_pct_b(
    prices_arr: np.ndarray,
    window: int = BB_WINDOW,
) -> np.ndarray:
    """Compute zero-centered Bollinger Band %B over ``window`` bars."""
    sma = _rolling_mean(prices_arr, window)
    std = _rolling_std(prices_arr, window, ddof=1)
    upper = sma + BB_NUM_STD * std
    lower = sma - BB_NUM_STD * std
    return (prices_arr - lower) / (upper - lower + EPSILON) - 0.5


def _compute_daily_features(
    prices_arr: np.ndarray,
    log_ret_window: int,
    zscore_window: int,
) -> tuple[np.ndarray, list[str], int]:
    """Compute the legacy daily-resolution stationary feature set (dt == 1.0)."""
    log_prices, log_ret, roll_mean, roll_std, var_1 = _compute_log_return_stats(
        prices_arr, zscore_window=zscore_window
    )
    norm_log_ret_window = _compute_normalized_log_returns(
        log_ret, roll_mean, roll_std, log_ret_window=log_ret_window
    )
    rsi_centered = _compute_centered_rsi(prices_arr, window=RSI_WINDOW)
    bb_pct_b = _compute_bollinger_pct_b(prices_arr, window=BB_WINDOW)

    sma10 = _rolling_mean(prices_arr, SMA_SHORT_WINDOW)
    sma50 = _rolling_mean(prices_arr, SMA_LONG_WINDOW)
    dist_sma10 = (prices_arr - sma10) / (sma10 + EPSILON)
    dist_sma50 = (prices_arr - sma50) / (sma50 + EPSILON)
    sma_cross_ratio = (sma10 - sma50) / (sma50 + EPSILON)

    log_vr_5, vr_first = _compute_log_variance_ratio(
        log_prices, var_1, window=zscore_window, lag=VR_LAG
    )
    drift_to_noise = np.clip(roll_mean / (roll_std + EPSILON), -1.0, 1.0)
    mean_pullback_20, pb_first = _compute_mean_pullback(
        prices_arr,
        pullback_window=PULLBACK_WINDOW,
        mean_window=PULLBACK_MEAN_WINDOW,
    )
    roll_mean_20, roll_std_20, var_1_20 = _compute_rolling_return_moments(
        log_ret, window=FAST_REGIME_WINDOW
    )
    log_vr_5_20, vr_fast_first = _compute_log_variance_ratio(
        log_prices, var_1_20, window=FAST_REGIME_WINDOW, lag=VR_LAG
    )
    drift_to_noise_20 = np.clip(roll_mean_20 / (roll_std_20 + EPSILON), -1.0, 1.0)

    exp_var_1 = _compute_expanding_return_variance(log_ret)
    exp_std = np.sqrt(exp_var_1)
    autocorr_1, ac_first = _compute_rolling_autocorr(
        log_prices, window=zscore_window, lag=1
    )
    exp_autocorr_1, exp_ac_first = _compute_expanding_autocorr(log_prices, lag=1)
    exp_log_vr_5 = _compute_expanding_log_variance_ratio(
        log_prices, exp_var_1, lag=VR_LAG
    )

    feature_matrix = np.column_stack(
        [
            norm_log_ret_window,
            rsi_centered,
            bb_pct_b,
            dist_sma10,
            dist_sma50,
            sma_cross_ratio,
            log_vr_5,
            drift_to_noise,
            mean_pullback_20,
            log_vr_5_20,
            drift_to_noise_20,
            roll_std_20,
            roll_std,
            exp_std,
            autocorr_1,
            exp_autocorr_1,
            exp_log_vr_5,
        ]
    )
    feature_names = [
        *[f"norm_log_ret_lag_{lag}" for lag in range(log_ret_window - 1, 0, -1)],
        "norm_log_ret",
        "rsi_centered",
        "bb_pct_b",
        "dist_sma10",
        "dist_sma50",
        "sma_cross_ratio",
        "log_vr_5",
        "drift_to_noise",
        "mean_pullback_20",
        "log_vr_5_20",
        "drift_to_noise_20",
        "roll_std_20",
        "roll_std",
        "exp_std",
        "autocorr_1",
        "exp_autocorr_1",
        "exp_log_vr_5",
    ]
    start_step = max(
        zscore_window,
        FAST_REGIME_WINDOW,
        RSI_WINDOW,
        BB_WINDOW - 1,
        SMA_SHORT_WINDOW - 1,
        SMA_LONG_WINDOW - 1,
        pb_first,
        vr_first,
        vr_fast_first,
        ac_first,
        exp_ac_first,
        VR_LAG + 1,
    )
    return feature_matrix, feature_names, start_step


def _validate_feature_set(feature_set: str) -> FeatureSet:
    """Validate that ``feature_set`` is a known multi-scale schema version."""
    if feature_set not in VALID_FEATURE_SETS:
        raise ValueError(
            f"Unsupported feature_set={feature_set!r}. "
            f"Available: {list(VALID_FEATURE_SETS)}."
        )
    return feature_set  # type: ignore[return-value]


def _compute_multiscale_features(
    prices_arr: np.ndarray,
    dt: float,
    *,
    feature_set: FeatureSet = DEFAULT_FEATURE_SET,
) -> tuple[np.ndarray, list[str], int]:
    """Compute O(N) multi-scale stationary features for minute/sub-minute dt."""
    include_macro = feature_set == "v2"
    n = prices_arr.shape[0]
    inv_dt = 1.0 / dt
    sqrt_inv_dt = math.sqrt(inv_dt)

    w_1h = _steps_for_days(1.0 / 24.0, dt, minimum=2)
    w_1d = _steps_for_days(1.0, dt, minimum=2)
    w_1w = _steps_for_days(7.0, dt, minimum=2)
    w_2w = _steps_for_days(14.0, dt, minimum=2)

    log_prices, log_ret = _compute_log_prices_and_returns(prices_arr)

    # Reuse 1-step rolling moments across returns, drift-to-noise, vol, and VR.
    _, std_1h, _ = _compute_rolling_return_moments(log_ret, window=w_1h)
    mean_1d, std_1d, var_1d = _compute_rolling_return_moments(log_ret, window=w_1d)
    mean_1w, std_1w, var_1w = _compute_rolling_return_moments(log_ret, window=w_1w)
    mean_2w, std_2w, var_2w = _compute_rolling_return_moments(log_ret, window=w_2w)
    moments_by_window: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "1d": (mean_1d, std_1d, var_1d),
        "1w": (mean_1w, std_1w, var_1w),
        "2w": (mean_2w, std_2w, var_2w),
    }

    warmup_candidates: list[int] = [w_1h, w_1d, w_1w, w_2w]
    std_50d: np.ndarray | None = None
    if include_macro:
        w_50d = _steps_for_days(50.0, dt, minimum=2)
        w_200d = _steps_for_days(200.0, dt, minimum=2)
        mean_50d, std_50d, var_50d = _compute_rolling_return_moments(
            log_ret, window=w_50d
        )
        mean_200d, std_200d, var_200d = _compute_rolling_return_moments(
            log_ret, window=w_200d
        )
        moments_by_window["50d"] = (mean_50d, std_50d, var_50d)
        moments_by_window["200d"] = (mean_200d, std_200d, var_200d)
        warmup_candidates.extend([w_50d, w_200d])

    exp_var_1 = _compute_expanding_return_variance(log_ret)
    exp_vol = np.sqrt(exp_var_1) * sqrt_inv_dt

    columns: list[np.ndarray] = []
    feature_names: list[str] = []

    return_horizons = (
        _MULTISCALE_RETURN_HORIZONS_V2
        if include_macro
        else _MULTISCALE_RETURN_HORIZONS_V1
    )
    ema_horizons = (
        _MULTISCALE_EMA_HORIZONS_V2 if include_macro else _MULTISCALE_EMA_HORIZONS_V1
    )
    ema_crosses = (
        _MULTISCALE_EMA_CROSSES_V2 if include_macro else _MULTISCALE_EMA_CROSSES_V1
    )
    pullback_specs = (
        _MULTISCALE_PULLBACK_SPECS_V2
        if include_macro
        else _MULTISCALE_PULLBACK_SPECS_V1
    )

    # 1. Multi-horizon Brownian-scaled log returns (no drift subtraction).
    for label, days in return_horizons:
        lag = _steps_for_days(days, dt, minimum=1)
        r_h = np.full(n, np.nan, dtype=np.float64)
        if n > lag:
            r_h[lag:] = log_prices[lag:] - log_prices[:-lag]
        norm_r_h = r_h / (std_1w * math.sqrt(lag) + EPSILON)
        columns.append(norm_r_h)
        feature_names.append(f"norm_log_ret_{label}")
        warmup_candidates.append(lag)

    # 2. Multi-scale zero-centered Wilder RSI.
    for label, days in _MULTISCALE_RSI_HORIZONS_DAYS:
        rsi_w = _steps_for_days(days, dt, minimum=1)
        columns.append(_compute_centered_rsi(prices_arr, window=rsi_w))
        feature_names.append(f"rsi_{label}_centered")
        warmup_candidates.append(rsi_w)

    # 3. Multi-scale zero-centered Bollinger Band %B.
    for label, days in _MULTISCALE_BB_HORIZONS_DAYS:
        bb_w = _steps_for_days(days, dt, minimum=2)
        columns.append(_compute_bollinger_pct_b(prices_arr, window=bb_w))
        feature_names.append(f"bb_pct_b_{label}")
        warmup_candidates.append(bb_w - 1)

    # 4. Multi-scale EMA trend distances and spreads.
    emas: dict[str, np.ndarray] = {}
    for label, days in ema_horizons:
        span = _steps_for_days(days, dt, minimum=1)
        ema_arr = _compute_ema(prices_arr, span=span)
        emas[label] = ema_arr
        columns.append((prices_arr - ema_arr) / (ema_arr + EPSILON))
        feature_names.append(f"dist_ema_{label}")
        warmup_candidates.append(span - 1)

    for fast_label, slow_label in ema_crosses:
        ema_fast = emas[fast_label]
        ema_slow = emas[slow_label]
        columns.append((ema_fast - ema_slow) / (ema_slow + EPSILON))
        feature_names.append(f"ema_cross_{fast_label}_{slow_label}")

    # 5. Multi-scale clipped log Variance Ratios + expanding 1d VR.
    for label, lag_days, win_days in _MULTISCALE_VR_SPECS_DAYS:
        vr_lag = _steps_for_days(lag_days, dt, minimum=1)
        vr_win = _steps_for_days(win_days, dt, minimum=2)
        win_label = label.split("_", maxsplit=1)[1]
        _, _, var_1_win = moments_by_window[win_label]
        vr_col, vr_first = _compute_log_variance_ratio(
            log_prices, var_1_win, window=vr_win, lag=vr_lag
        )
        columns.append(vr_col)
        feature_names.append(f"log_vr_{label}")
        warmup_candidates.append(vr_first)

    columns.append(
        _compute_expanding_log_variance_ratio(log_prices, exp_var_1, lag=w_1d)
    )
    feature_names.append("exp_log_vr_1d")
    warmup_candidates.append(w_1d + 1)

    # 6. Multi-scale dailyized drift-to-noise ratios (granularity-invariant).
    for label, (roll_mean, roll_std, _) in moments_by_window.items():
        dtn = np.clip(
            (roll_mean * inv_dt) / (roll_std * sqrt_inv_dt + EPSILON), -1.0, 1.0
        )
        columns.append(dtn)
        feature_names.append(f"drift_to_noise_{label}")

    # 7. Multi-scale dailyized realized volatility (granularity-invariant).
    vol_cols = [
        std_1h * sqrt_inv_dt,
        std_1d * sqrt_inv_dt,
        std_1w * sqrt_inv_dt,
    ]
    vol_names = ["vol_1h", "vol_1d", "vol_1w"]
    if include_macro and std_50d is not None:
        vol_cols.append(std_50d * sqrt_inv_dt)
        vol_names.append("vol_50d")
    vol_cols.append(exp_vol)
    vol_names.append("exp_vol")
    columns.extend(vol_cols)
    feature_names.extend(vol_names)

    # 8. Multi-scale lagged return autocorrelation + expanding 1d autocorrelation.
    for label, lag_days, win_days in _MULTISCALE_AUTOCORR_SPECS_DAYS:
        ac_lag = _steps_for_days(lag_days, dt, minimum=1)
        ac_win = _steps_for_days(win_days, dt, minimum=2)
        ac_col, ac_first = _compute_rolling_autocorr(
            log_prices, window=ac_win, lag=ac_lag
        )
        columns.append(ac_col)
        feature_names.append(f"autocorr_{label}")
        warmup_candidates.append(ac_first)

    exp_ac_1d, exp_ac_first = _compute_expanding_autocorr(log_prices, lag=w_1d)
    columns.append(exp_ac_1d)
    feature_names.append("exp_autocorr_1d")
    warmup_candidates.append(exp_ac_first)

    # 9. Multi-scale mean fractional pullback from rolling peak.
    for label, days in pullback_specs:
        pb_win = _steps_for_days(days, dt, minimum=1)
        pb_col, pb_first = _compute_mean_pullback(
            prices_arr, pullback_window=pb_win, mean_window=pb_win
        )
        columns.append(pb_col)
        feature_names.append(f"mean_pullback_{label}")
        warmup_candidates.append(pb_first)

    feature_matrix = np.column_stack(columns)
    start_step = max(warmup_candidates)
    return feature_matrix, feature_names, start_step


def compute_stationary_price_features(
    prices: Sequence[float] | np.ndarray,
    log_ret_window: int = 10,
    zscore_window: int = 60,
    *,
    dt: float = DT_DAILY,
    feature_set: str = DEFAULT_FEATURE_SET,
) -> tuple[np.ndarray, list[str], int]:
    """Compute causal, stationary technical features from a 1D price signal.

    When ``dt == 1.0`` (default daily resolution), computes the legacy daily
    feature vector of length ``log_ret_window + 16`` using bar-count windows
    ``log_ret_window`` and ``zscore_window`` for full backwards compatibility.

    When ``1/86400 <= dt <= 1/1440`` (minute or sub-minute resolution, e.g.,
    ``dt = 1 / 1440`` for 1-minute data), computes a multi-scale vector selected
    by ``feature_set``:
    - ``"v1"``: legacy 39-feature schema (14d warmup = 20,160 steps at 1m).
    - ``"v2"`` (default): 49-feature schema adding 50d/200d macro horizons
      (200d warmup = 288,000 steps at 1m).

    Args:
        prices: Strictly positive, finite 1D sequence of asset prices.
        log_ret_window: Lookback horizon ``k`` for stacked log returns (daily mode).
        zscore_window: Trailing estimation window ``W`` (``W >= k``) for daily
            log-return Z-score, ``log_vr_5``, ``drift_to_noise``, ``roll_std``,
            and ``autocorr_1``.
        dt: Time step size in days: ``1.0`` (daily) or ``1/86400 <= dt <= 1/1440``
            (minute/sub-minute). Defaults to ``DT_DAILY`` (``1.0``).
        feature_set: Multi-scale feature schema version (``"v1"`` or ``"v2"``).
            Defaults to ``"v2"``.

    Returns:
        A tuple ``(feature_matrix, feature_names, start_step)`` where warmup
        rows ``[:start_step]`` contain ``NaN`` and rows ``[start_step:]`` are
        guaranteed finite.
    """
    validated_set = _validate_feature_set(feature_set)
    prices_arr = _validate_price_inputs(prices, log_ret_window, zscore_window, dt=dt)
    dt_val = float(dt)
    if dt_val == DT_DAILY:
        return _compute_daily_features(
            prices_arr,
            log_ret_window=log_ret_window,
            zscore_window=zscore_window,
        )
    return _compute_multiscale_features(
        prices_arr, dt=dt_val, feature_set=validated_set
    )


def build_stationary_features(
    df: pd.DataFrame,
    price_col: str = "close",
    log_ret_window: int = 10,
    zscore_window: int = 60,
    *,
    dt: float = DT_DAILY,
    feature_set: str = DEFAULT_FEATURE_SET,
) -> pd.DataFrame:
    """Build stationary, zero-centered price features as a clean DataFrame.

    Args:
        df: Input DataFrame containing ``price_col``.
        price_col: Name of the column containing strictly positive prices.
        log_ret_window: Lookback horizon ``k`` for daily rolling log returns.
        zscore_window: Trailing estimation window ``W`` (``W >= k``) for daily mode.
        dt: Time step size in days: ``1.0`` (daily) or ``1/86400 <= dt <= 1/1440``
            (minute/sub-minute). Defaults to ``DT_DAILY`` (``1.0``).
        feature_set: Multi-scale feature schema version (``"v1"`` or ``"v2"``).
            Defaults to ``"v2"``.

    Returns:
        DataFrame indexed like ``df`` with warmup ``NaN`` rows dropped.
    """
    if price_col not in df.columns:
        raise KeyError(f"Column '{price_col}' not found in DataFrame.")

    feature_matrix, feature_names, _ = compute_stationary_price_features(
        df[price_col].to_numpy(dtype=np.float64),
        log_ret_window=log_ret_window,
        zscore_window=zscore_window,
        dt=dt,
        feature_set=feature_set,
    )
    features = pd.DataFrame(feature_matrix, index=df.index, columns=feature_names)
    return features.dropna()
