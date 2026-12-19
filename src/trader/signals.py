"""Signal processing and stationary feature engineering for price series."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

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
) -> np.ndarray:
    """Validate price series and rolling window parameters."""
    if log_ret_window < 1:
        raise ValueError(f"log_ret_window must be >= 1, got {log_ret_window}.")
    if zscore_window < 2:
        raise ValueError(f"zscore_window must be >= 2, got {zscore_window}.")
    if zscore_window < log_ret_window:
        raise ValueError(
            f"zscore_window ({zscore_window}) must be >= "
            f"log_ret_window ({log_ret_window})."
        )

    prices_arr = np.asarray(prices, dtype=np.float64)
    if prices_arr.ndim != 1 or prices_arr.size == 0:
        raise ValueError("prices must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(prices_arr)):
        raise ValueError("All prices must be finite (no NaN or Inf values).")
    if np.any(prices_arr <= 0.0):
        raise ValueError("All prices must be strictly positive.")
    return prices_arr


def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Compute trailing rolling mean using vectorized NumPy sliding windows."""
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    if values.shape[0] >= window:
        result[window - 1 :] = sliding_window_view(values, window_shape=window).mean(
            axis=1
        )
    return result


def _rolling_std(values: np.ndarray, window: int, ddof: int = 1) -> np.ndarray:
    """Compute trailing rolling std using vectorized NumPy sliding windows."""
    result = np.full(values.shape[0], np.nan, dtype=np.float64)
    if values.shape[0] >= window:
        result[window - 1 :] = sliding_window_view(values, window_shape=window).std(
            axis=1, ddof=ddof
        )
    return result


def _compute_rolling_return_moments(
    log_ret: np.ndarray,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute trailing window mean, std, and sample variance of 1-step log returns."""
    n = log_ret.shape[0]
    roll_mean = np.full(n, np.nan, dtype=np.float64)
    roll_std = np.full(n, np.nan, dtype=np.float64)
    roll_var = np.full(n, np.nan, dtype=np.float64)
    if n > window:
        w_views = sliding_window_view(log_ret[1:], window_shape=window)
        roll_mean[window:] = w_views.mean(axis=1)
        roll_var[window:] = w_views.var(axis=1, ddof=1)
        roll_std[window:] = np.sqrt(roll_var[window:])
    return roll_mean, roll_std, roll_var


def _compute_log_return_stats(
    prices_arr: np.ndarray,
    zscore_window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute log prices, 1-step log returns, and trailing W-step moments."""
    n = prices_arr.shape[0]
    log_prices = np.log(prices_arr)
    log_ret = np.full(n, np.nan, dtype=np.float64)
    if n > 1:
        log_ret[1:] = np.diff(log_prices)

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
    zscore_window: int,
    lag: int = VR_LAG,
) -> np.ndarray:
    """Compute clipped causal log q-step Variance Ratio over the trailing W window."""
    n = log_prices.shape[0]
    var_q = np.full(n, np.nan, dtype=np.float64)
    vr_count = max(zscore_window - lag + 1, 2)
    first_valid = lag + vr_count - 1
    if n > first_valid:
        r_q = log_prices[lag:] - log_prices[:-lag]
        var_q[first_valid:] = sliding_window_view(r_q, window_shape=vr_count).var(
            axis=1, ddof=1
        )

    vr_q = (var_q + lag * VR_EPSILON) / (lag * (var_1 + VR_EPSILON))
    return np.clip(np.log(vr_q), -1.0, 1.0)


def _compute_expanding_variance(values: np.ndarray) -> np.ndarray:
    """Compute causal expanding sample variance (ddof=1) for a 1D array."""
    m = values.shape[0]
    result = np.full(m, np.nan, dtype=np.float64)
    if m < 2:
        return result
    shifted = values - values[0]
    counts = np.arange(1, m + 1, dtype=np.float64)
    csum = np.cumsum(shifted)
    csum_sq = np.cumsum(shifted * shifted)
    num = csum_sq[1:] - (csum[1:] * csum[1:]) / counts[1:]
    result[1:] = np.maximum(num / (counts[1:] - 1.0), 0.0)
    return result


def _compute_rolling_autocorr_1(
    log_ret: np.ndarray,
    window: int,
) -> np.ndarray:
    """Compute causal trailing lag-1 autocorrelation of 1-step log returns."""
    n = log_ret.shape[0]
    result = np.full(n, np.nan, dtype=np.float64)
    if n > window:
        views = sliding_window_view(log_ret[1:], window_shape=window)
        u = views[:, :-1]
        v = views[:, 1:]
        u_c = u - u.mean(axis=1, keepdims=True)
        v_c = v - v.mean(axis=1, keepdims=True)
        num = np.sum(u_c * v_c, axis=1)
        den = (
            np.sqrt(np.sum(u_c * u_c, axis=1) * np.sum(v_c * v_c, axis=1))
            + VR_EPSILON
        )
        result[window:] = np.clip(num / den, -1.0, 1.0)
    return result


def _compute_expanding_autocorr_1(log_ret: np.ndarray) -> np.ndarray:
    """Compute causal expanding lag-1 autocorrelation of 1-step log returns."""
    n = log_ret.shape[0]
    result = np.full(n, np.nan, dtype=np.float64)
    if n <= 3:
        return result
    u = log_ret[1:-1]
    v = log_ret[2:]
    du = u - u[0]
    dv = v - v[0]
    counts = np.arange(1, u.shape[0] + 1, dtype=np.float64)
    su = np.cumsum(du)
    sv = np.cumsum(dv)
    su2 = np.cumsum(du * du)
    sv2 = np.cumsum(dv * dv)
    suv = np.cumsum(du * dv)
    cov_num = suv[1:] - (su[1:] * sv[1:]) / counts[1:]
    var_u = np.maximum(su2[1:] - (su[1:] * su[1:]) / counts[1:], 0.0)
    var_v = np.maximum(sv2[1:] - (sv[1:] * sv[1:]) / counts[1:], 0.0)
    result[3:] = np.clip(cov_num / (np.sqrt(var_u * var_v) + VR_EPSILON), -1.0, 1.0)
    return result


def _compute_expanding_log_variance_ratio(
    log_prices: np.ndarray,
    exp_var_1: np.ndarray,
    lag: int = VR_LAG,
) -> np.ndarray:
    """Compute clipped causal expanding log q-step Variance Ratio."""
    n = log_prices.shape[0]
    exp_var_q = np.full(n, np.nan, dtype=np.float64)
    if n > lag + 1:
        r_q = log_prices[lag:] - log_prices[:-lag]
        exp_var_q[lag + 1 :] = _compute_expanding_variance(r_q)[1:]

    vr_q = (exp_var_q + lag * VR_EPSILON) / (lag * (exp_var_1 + VR_EPSILON))
    return np.clip(np.log(vr_q), -1.0, 1.0)


def _compute_mean_pullback(
    prices_arr: np.ndarray,
    pullback_window: int = PULLBACK_WINDOW,
    mean_window: int = PULLBACK_MEAN_WINDOW,
) -> np.ndarray:
    """Compute trailing mean of rolling fractional pullback from local peak."""
    n = prices_arr.shape[0]
    pullback = np.full(n, np.nan, dtype=np.float64)
    if n >= pullback_window:
        roll_peak = sliding_window_view(prices_arr, window_shape=pullback_window).max(
            axis=1
        )
        slice_prices = prices_arr[pullback_window - 1 :]
        pullback[pullback_window - 1 :] = (roll_peak - slice_prices) / (
            roll_peak + EPSILON
        )

    mean_pullback = np.full(n, np.nan, dtype=np.float64)
    first_valid = pullback_window + mean_window - 2
    if n > first_valid:
        valid_pullback = pullback[pullback_window - 1 :]
        mean_pullback[first_valid:] = sliding_window_view(
            valid_pullback, window_shape=mean_window
        ).mean(axis=1)
    return mean_pullback


def _compute_centered_rsi(prices_arr: np.ndarray) -> np.ndarray:
    """Compute zero-centered 14-period Wilder RSI in [-0.5, 0.5]."""
    prices_series = pd.Series(prices_arr, dtype=np.float64)
    delta = prices_series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    alpha = 1.0 / RSI_WINDOW
    avg_gain = gain.ewm(alpha=alpha, min_periods=RSI_WINDOW, adjust=False).mean()
    avg_loss = loss.ewm(alpha=alpha, min_periods=RSI_WINDOW, adjust=False).mean()

    rs = avg_gain.to_numpy(dtype=np.float64) / (
        avg_loss.to_numpy(dtype=np.float64) + EPSILON
    )
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return (rsi / 100.0) - 0.5


def compute_stationary_price_features(
    prices: Sequence[float] | np.ndarray,
    log_ret_window: int = 10,
    zscore_window: int = 60,
) -> tuple[np.ndarray, list[str], int]:
    """Compute stationary technical features from a 1D price signal.

    Constructs:
    1. Rolling window of ``log_ret_window`` 1-step log returns standardized via
       trailing ``zscore_window`` mean and sample standard deviation.
    2. Zero-centered 14-period Wilder RSI in ``[-0.5, 0.5]``.
    3. Zero-centered 20-period Bollinger Band %B (``%B - 0.5``).
    4. Fractional distances from 10/50-period SMAs and 10/50 SMA spread.
    5. Causal regime-detection features: clipped log 5-step Variance Ratio
       (``log_vr_5``), clipped trailing drift-to-noise ratio
       (``drift_to_noise``), trailing 30-step mean of 20-period fractional
       pullback (``mean_pullback_20``), fast 20-step regime features
       (``log_vr_5_20``, ``drift_to_noise_20``), realized volatility
       (``roll_std_20``, ``roll_std``, ``exp_std``), lag-1 return
       autocorrelation (``autocorr_1``, ``exp_autocorr_1``), and expanding
       log Variance Ratio (``exp_log_vr_5``).

    Args:
        prices: Strictly positive, finite 1D sequence of asset prices.
        log_ret_window: Lookback horizon ``k`` for stacked log returns.
        zscore_window: Trailing estimation window ``W`` (``W >= k``) for
            log-return Z-score, ``log_vr_5``, ``drift_to_noise``, ``roll_std``,
            and ``autocorr_1``.

    Returns:
        A tuple ``(feature_matrix, feature_names, start_step)`` where
        ``feature_matrix`` has shape ``(len(prices), log_ret_window + 16)`` with
        warmup rows ``[:start_step]`` containing ``NaN`` and rows ``[start_step:]``
        guaranteed finite.
    """
    prices_arr = _validate_price_inputs(prices, log_ret_window, zscore_window)

    log_prices, log_ret, roll_mean, roll_std, var_1 = _compute_log_return_stats(
        prices_arr, zscore_window=zscore_window
    )
    norm_log_ret_window = _compute_normalized_log_returns(
        log_ret, roll_mean, roll_std, log_ret_window=log_ret_window
    )
    rsi_centered = _compute_centered_rsi(prices_arr)

    sma20 = _rolling_mean(prices_arr, BB_WINDOW)
    std20 = _rolling_std(prices_arr, BB_WINDOW, ddof=1)
    upper = sma20 + BB_NUM_STD * std20
    lower = sma20 - BB_NUM_STD * std20
    bb_pct_b = (prices_arr - lower) / (upper - lower + EPSILON) - 0.5

    sma10 = _rolling_mean(prices_arr, SMA_SHORT_WINDOW)
    sma50 = _rolling_mean(prices_arr, SMA_LONG_WINDOW)
    dist_sma10 = (prices_arr - sma10) / (sma10 + EPSILON)
    dist_sma50 = (prices_arr - sma50) / (sma50 + EPSILON)
    sma_cross_ratio = (sma10 - sma50) / (sma50 + EPSILON)

    log_vr_5 = _compute_log_variance_ratio(
        log_prices, var_1, zscore_window=zscore_window, lag=VR_LAG
    )
    drift_to_noise = np.clip(roll_mean / (roll_std + EPSILON), -1.0, 1.0)
    mean_pullback_20 = _compute_mean_pullback(
        prices_arr,
        pullback_window=PULLBACK_WINDOW,
        mean_window=PULLBACK_MEAN_WINDOW,
    )
    roll_mean_20, roll_std_20, var_1_20 = _compute_rolling_return_moments(
        log_ret, window=FAST_REGIME_WINDOW
    )
    log_vr_5_20 = _compute_log_variance_ratio(
        log_prices, var_1_20, zscore_window=FAST_REGIME_WINDOW, lag=VR_LAG
    )
    drift_to_noise_20 = np.clip(roll_mean_20 / (roll_std_20 + EPSILON), -1.0, 1.0)

    exp_var_1 = np.full(prices_arr.shape[0], np.nan, dtype=np.float64)
    if prices_arr.shape[0] > 2:
        exp_var_1[2:] = _compute_expanding_variance(log_ret[1:])[1:]
    exp_std = np.sqrt(exp_var_1)
    autocorr_1 = _compute_rolling_autocorr_1(log_ret, window=zscore_window)
    exp_autocorr_1 = _compute_expanding_autocorr_1(log_ret)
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
        PULLBACK_WINDOW + PULLBACK_MEAN_WINDOW - 2,
        VR_LAG + 1,
    )
    return feature_matrix, feature_names, start_step


def build_stationary_features(
    df: pd.DataFrame,
    price_col: str = "close",
    log_ret_window: int = 10,
    zscore_window: int = 60,
) -> pd.DataFrame:
    """Build stationary, zero-centered price features as a clean DataFrame.

    Args:
        df: Input DataFrame containing ``price_col``.
        price_col: Name of the column containing strictly positive prices.
        log_ret_window: Lookback horizon ``k`` for the rolling log-return vector.
        zscore_window: Trailing estimation window ``W`` (``W >= k``) for Z-score.

    Returns:
        DataFrame indexed like ``df`` with warmup ``NaN`` rows dropped.
    """
    if price_col not in df.columns:
        raise KeyError(f"Column '{price_col}' not found in DataFrame.")

    feature_matrix, feature_names, _ = compute_stationary_price_features(
        df[price_col].to_numpy(dtype=np.float64),
        log_ret_window=log_ret_window,
        zscore_window=zscore_window,
    )
    features = pd.DataFrame(feature_matrix, index=df.index, columns=feature_names)
    return features.dropna()
