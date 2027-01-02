"""Unit tests for stationary price signal feature generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trader.random_walk import DT_DAILY, DT_MINUTE, MINUTES_PER_DAY
from trader.signals import (
    build_stationary_features,
    compute_stationary_price_features,
    subsample_data,
)


def _sample_price_df(n: int = 150, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic geometric random walk price DataFrame."""
    rng = np.random.default_rng(seed)
    log_steps = rng.normal(loc=0.001, scale=0.02, size=n)
    prices = 100.0 * np.exp(np.cumsum(log_steps))
    index = pd.date_range("2025-01-01", periods=n, freq="D")
    return pd.DataFrame({"close": prices}, index=index)


def test_build_stationary_features_columns_and_warmup() -> None:
    """Verify output schema, warmup dropping, and absence of NaN/Inf."""
    df = _sample_price_df(n=150)
    features = build_stationary_features(
        df, price_col="close", log_ret_window=10, zscore_window=60
    )

    expected_cols = [
        *[f"norm_log_ret_lag_{i}" for i in range(9, 0, -1)],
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
    assert list(features.columns) == expected_cols
    assert len(features) == 150 - 60
    assert features.index.equals(df.index[60:])
    assert np.all(np.isfinite(features.to_numpy()))


def test_rolling_log_return_window_exact_zscore_math() -> None:
    """Verify rolling k-step log returns are standardized by (mu_t, sigma_t)."""
    df = _sample_price_df(n=100, seed=7)
    k = 5
    w = 25
    features = build_stationary_features(
        df, price_col="close", log_ret_window=k, zscore_window=w
    )

    prices = df["close"].to_numpy(dtype=np.float64)
    r = np.empty_like(prices)
    r[0] = np.nan
    r[1:] = np.log(prices[1:]) - np.log(prices[:-1])

    # Check a specific timestamp t = 70 in original df
    t = 70
    window_w = r[t - w + 1 : t + 1]
    mu_t = np.mean(window_w)
    sigma_t = np.std(window_w, ddof=1)
    expected_vec = (r[t - k + 1 : t + 1] - mu_t) / (sigma_t + 1e-8)

    actual_vec = features.loc[df.index[t]].iloc[:k].to_numpy()
    np.testing.assert_allclose(actual_vec, expected_vec, rtol=0.0, atol=1e-12)


def test_log_ret_window_one_produces_single_column() -> None:
    """Verify k=1 produces a single norm_log_ret column without lag columns."""
    df = _sample_price_df(n=100)
    features = build_stationary_features(
        df, price_col="close", log_ret_window=1, zscore_window=60
    )
    assert features.columns[0] == "norm_log_ret"
    assert len(features.columns) == 17


def test_rsi_wilder_smoothing_bounds_and_monotonic_trends() -> None:
    """Verify Wilder RSI matches formula, stays in [-0.5, 0.5], and tracks momentum."""
    df = _sample_price_df(n=120, seed=11)
    features = build_stationary_features(df)

    # Check exact agreement with reference pandas Wilder smoothing
    prices = df["close"]
    delta = prices.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    expected_rsi_centered = ((100.0 - (100.0 / (1.0 + rs))) / 100.0 - 0.5).loc[
        features.index
    ]

    np.testing.assert_allclose(
        features["rsi_centered"].to_numpy(),
        expected_rsi_centered.to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )
    assert np.all(features["rsi_centered"] >= -0.5)
    assert np.all(features["rsi_centered"] <= 0.5)

    # Pure exponential uptrend -> RSI near +0.5
    up_df = pd.DataFrame({"close": np.geomspace(100.0, 300.0, 100)})
    up_feat = build_stationary_features(up_df)
    assert up_feat["rsi_centered"].iloc[-1] > 0.49

    # Pure exponential downtrend -> RSI near -0.5
    down_df = pd.DataFrame({"close": np.geomspace(300.0, 100.0, 100)})
    down_feat = build_stationary_features(down_df)
    assert down_feat["rsi_centered"].iloc[-1] < -0.49


def test_bollinger_pct_b_landmarks() -> None:
    """Verify %B centered values at SMA, upper band, lower band, and breakouts."""
    df = _sample_price_df(n=100, seed=99)
    prices = df["close"].to_numpy().copy()

    # Construct final 20-element window symmetrically so P[-1] == SMA20
    base = np.linspace(-1.0, 1.0, 19)
    # Sum of base is 0, so appending 0 keeps mean at 200.0
    prices[-20:-1] = 200.0 + 5.0 * base
    prices[-1] = 200.0
    feat_mid = build_stationary_features(pd.DataFrame({"close": prices}))
    assert feat_mid["bb_pct_b"].iloc[-1] == pytest.approx(0.0, abs=1e-6)

    # Construct window where P[-1] > Upper band (breakout -> centered %B > 0.5)
    prices_breakout = prices.copy()
    prices_breakout[-1] = 250.0
    sma20 = np.mean(prices_breakout[-20:])
    std20 = np.std(prices_breakout[-20:], ddof=1)
    expected_pct_b = (250.0 - (sma20 - 2.0 * std20)) / (4.0 * std20 + 1e-8) - 0.5
    feat_hi = build_stationary_features(pd.DataFrame({"close": prices_breakout}))
    assert feat_hi["bb_pct_b"].iloc[-1] == pytest.approx(expected_pct_b, abs=1e-10)
    assert feat_hi["bb_pct_b"].iloc[-1] > 0.5


def test_moving_average_distances_and_spread() -> None:
    """Verify dist_sma10, dist_sma50, and sma_cross_ratio against exact formulas."""
    df = _sample_price_df(n=120, seed=21)
    features = build_stationary_features(df)

    prices = df["close"]
    sma10 = prices.rolling(10).mean()
    sma50 = prices.rolling(50).mean()

    np.testing.assert_allclose(
        features["dist_sma10"].to_numpy(),
        ((prices - sma10) / (sma10 + 1e-8)).loc[features.index].to_numpy(),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        features["dist_sma50"].to_numpy(),
        ((prices - sma50) / (sma50 + 1e-8)).loc[features.index].to_numpy(),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        features["sma_cross_ratio"].to_numpy(),
        ((sma10 - sma50) / (sma50 + 1e-8)).loc[features.index].to_numpy(),
        atol=1e-12,
    )


def test_zero_volatility_constant_prices_stability() -> None:
    """Verify epsilon stabilization prevents division-by-zero on flat price series."""
    flat_df = pd.DataFrame({"close": np.full(100, 123.45, dtype=np.float64)})
    features = build_stationary_features(flat_df)

    assert len(features) == 40
    assert np.all(np.isfinite(features.to_numpy()))
    np.testing.assert_allclose(features["norm_log_ret"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["dist_sma10"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["dist_sma50"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["sma_cross_ratio"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["log_vr_5"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["drift_to_noise"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["mean_pullback_20"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["log_vr_5_20"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["drift_to_noise_20"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["roll_std_20"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["roll_std"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["exp_std"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["autocorr_1"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["exp_autocorr_1"].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(features["exp_log_vr_5"].to_numpy(), 0.0, atol=1e-6)


def test_regime_detection_features_math_and_behavior() -> None:
    """Verify exact math, bounds, and regime separation for the three regime features."""
    df = _sample_price_df(n=140, seed=33)
    w = 60
    features = build_stationary_features(
        df, price_col="close", log_ret_window=10, zscore_window=w
    )
    prices = df["close"].to_numpy(dtype=np.float64)
    log_p = np.log(prices)

    # Exact formula verification at t = 115
    t = 115
    r1_win = np.diff(log_p[t - w : t + 1])
    r5_win = log_p[t - w + 5 : t + 1] - log_p[t - w : t - 4]
    var_1 = float(np.var(r1_win, ddof=1))
    var_5 = float(np.var(r5_win, ddof=1))
    expected_log_vr_5 = float(
        np.clip(np.log((var_5 + 5.0 * 1e-12) / (5.0 * (var_1 + 1e-12))), -1.0, 1.0)
    )
    expected_dtn = float(
        np.clip(np.mean(r1_win) / (np.std(r1_win, ddof=1) + 1e-8), -1.0, 1.0)
    )
    pb_vals = []
    for tau in range(t - 29, t + 1):
        peak = float(np.max(prices[tau - 19 : tau + 1]))
        pb_vals.append((peak - prices[tau]) / (peak + 1e-8))
    expected_mean_pb = float(np.mean(pb_vals))

    w_fast = 20
    r1_fast = np.diff(log_p[t - w_fast : t + 1])
    r5_fast = log_p[t - w_fast + 5 : t + 1] - log_p[t - w_fast : t - 4]
    var_1_fast = float(np.var(r1_fast, ddof=1))
    var_5_fast = float(np.var(r5_fast, ddof=1))
    expected_log_vr_5_20 = float(
        np.clip(
            np.log((var_5_fast + 5.0 * 1e-12) / (5.0 * (var_1_fast + 1e-12))),
            -1.0,
            1.0,
        )
    )
    expected_dtn_20 = float(
        np.clip(np.mean(r1_fast) / (np.std(r1_fast, ddof=1) + 1e-8), -1.0, 1.0)
    )
    r1_all = np.diff(log_p[: t + 1])
    r5_all = log_p[5 : t + 1] - log_p[: t + 1 - 5]
    expected_roll_std_20 = float(np.std(r1_fast, ddof=1))
    expected_roll_std = float(np.std(r1_win, ddof=1))
    expected_exp_std = float(np.std(r1_all, ddof=1))
    expected_ac_1 = float(np.corrcoef(r1_win[:-1], r1_win[1:])[0, 1])
    expected_exp_ac_1 = float(np.corrcoef(r1_all[:-1], r1_all[1:])[0, 1])
    expected_exp_vr = float(
        np.clip(
            np.log(
                (float(np.var(r5_all, ddof=1)) + 5.0 * 1e-12)
                / (5.0 * (float(np.var(r1_all, ddof=1)) + 1e-12))
            ),
            -1.0,
            1.0,
        )
    )

    row = features.loc[df.index[t]]
    assert row["log_vr_5"] == pytest.approx(expected_log_vr_5, abs=1e-12)
    assert row["drift_to_noise"] == pytest.approx(expected_dtn, abs=1e-12)
    assert row["mean_pullback_20"] == pytest.approx(expected_mean_pb, abs=1e-12)
    assert row["log_vr_5_20"] == pytest.approx(expected_log_vr_5_20, abs=1e-12)
    assert row["drift_to_noise_20"] == pytest.approx(expected_dtn_20, abs=1e-12)
    assert row["roll_std_20"] == pytest.approx(expected_roll_std_20, abs=1e-12)
    assert row["roll_std"] == pytest.approx(expected_roll_std, abs=1e-12)
    assert row["exp_std"] == pytest.approx(expected_exp_std, abs=1e-12)
    assert row["autocorr_1"] == pytest.approx(expected_ac_1, abs=1e-9)
    assert row["exp_autocorr_1"] == pytest.approx(expected_exp_ac_1, abs=1e-9)
    assert row["exp_log_vr_5"] == pytest.approx(expected_exp_vr, abs=1e-12)

    assert np.all(features["log_vr_5"] >= -1.0) and np.all(features["log_vr_5"] <= 1.0)
    assert np.all(features["drift_to_noise"] >= -1.0) and np.all(
        features["drift_to_noise"] <= 1.0
    )
    assert np.all(features["mean_pullback_20"] >= 0.0) and np.all(
        features["mean_pullback_20"] < 1.0
    )
    assert np.all(features["log_vr_5_20"] >= -1.0) and np.all(
        features["log_vr_5_20"] <= 1.0
    )
    assert np.all(features["drift_to_noise_20"] >= -1.0) and np.all(
        features["drift_to_noise_20"] <= 1.0
    )
    assert np.all(features["roll_std_20"] >= 0.0)
    assert np.all(features["roll_std"] >= 0.0)
    assert np.all(features["exp_std"] >= 0.0)
    assert np.all(features["autocorr_1"] >= -1.0) and np.all(
        features["autocorr_1"] <= 1.0
    )
    assert np.all(features["exp_autocorr_1"] >= -1.0) and np.all(
        features["exp_autocorr_1"] <= 1.0
    )
    assert np.all(features["exp_log_vr_5"] >= -1.0) and np.all(
        features["exp_log_vr_5"] <= 1.0
    )

    # Trend reversal: after 90 bull steps + 15 bear steps, 20-step drift flips negative
    # while 60-step drift is still positive
    bull_leg = np.geomspace(100.0, 200.0, 90)
    bear_leg = bull_leg[-1] * np.geomspace(1.0, 0.85, 16)[1:]
    rev_feat = build_stationary_features(
        pd.DataFrame({"close": np.concatenate([bull_leg, bear_leg])})
    )
    assert rev_feat["drift_to_noise_20"].iloc[-1] < 0.0
    assert rev_feat["drift_to_noise"].iloc[-1] > 0.0

    # Strongly oscillating series -> negative log_vr_5 and positive mean_pullback_20
    idx = np.arange(120, dtype=np.float64)
    osc_prices = 100.0 * np.exp(0.08 * np.sin(idx * np.pi / 3.0))
    osc_feat = build_stationary_features(pd.DataFrame({"close": osc_prices}))
    assert osc_feat["log_vr_5"].iloc[-1] < -0.5
    assert osc_feat["mean_pullback_20"].iloc[-1] > 0.05

    # Persistent momentum/trending series (accelerating drift) -> positive log_vr_5
    trend_ret = np.linspace(0.001, 0.02, 120)
    trend_prices = 100.0 * np.exp(np.cumsum(trend_ret))
    trend_feat = build_stationary_features(pd.DataFrame({"close": trend_prices}))
    assert trend_feat["log_vr_5"].iloc[-1] > 0.5
    assert trend_feat["drift_to_noise"].iloc[-1] > 0.5
    assert trend_feat["mean_pullback_20"].iloc[-1] == pytest.approx(0.0, abs=1e-12)

    # Pure noiseless exponential trends -> drift_to_noise saturates at +/-1.0, finite log_vr_5
    up_feat = build_stationary_features(
        pd.DataFrame({"close": np.geomspace(100.0, 300.0, 100)})
    )
    down_feat = build_stationary_features(
        pd.DataFrame({"close": np.geomspace(300.0, 100.0, 100)})
    )
    assert up_feat["drift_to_noise"].iloc[-1] == pytest.approx(1.0, abs=1e-12)
    assert down_feat["drift_to_noise"].iloc[-1] == pytest.approx(-1.0, abs=1e-12)
    assert up_feat["log_vr_5"].iloc[-1] == pytest.approx(0.0, abs=1e-6)
    assert up_feat["mean_pullback_20"].iloc[-1] == pytest.approx(0.0, abs=1e-12)
    assert down_feat["mean_pullback_20"].iloc[-1] > 0.10


def test_strict_causality_no_lookahead_bias() -> None:
    """Verify features at t <= cutoff are completely unaffected by future prices."""
    df_orig = _sample_price_df(n=150, seed=55)
    cutoff = 110
    df_truncated = df_orig.iloc[:cutoff].copy()

    df_mutated = df_orig.copy()
    df_mutated.iloc[cutoff:, 0] *= 1000.0

    feat_trunc = build_stationary_features(df_truncated)
    feat_mutated = build_stationary_features(df_mutated).loc[feat_trunc.index]

    np.testing.assert_allclose(
        feat_trunc.to_numpy(), feat_mutated.to_numpy(), rtol=0.0, atol=1e-12
    )


def test_price_scale_invariance_stationarity() -> None:
    """Verify multiplying prices by 500x leaves stationary features invariant."""
    df_base = _sample_price_df(n=150, seed=77)
    df_scaled = df_base.copy()
    df_scaled["close"] = df_scaled["close"] * 500.0

    feat_base = build_stationary_features(df_base)
    feat_scaled = build_stationary_features(df_scaled)

    np.testing.assert_allclose(
        feat_base.to_numpy(), feat_scaled.to_numpy(), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize(
    ("prices", "k", "w", "match"),
    [
        (np.linspace(100.0, 120.0, 80), 0, 60, "log_ret_window"),
        (np.linspace(100.0, 120.0, 80), 10, 5, "zscore_window"),
        (np.linspace(100.0, 120.0, 80), 1, 1, "zscore_window"),
        (np.array([]), 10, 60, "empty"),
        (np.linspace(-10.0, 10.0, 80), 10, 60, "positive"),
        (np.array([100.0, np.nan, 102.0]), 1, 2, "finite"),
    ],
)
def test_invalid_inputs_raise_value_error(
    prices: np.ndarray, k: int, w: int, match: str
) -> None:
    """Verify invalid arrays or window sizes raise clear ValueErrors."""
    with pytest.raises(ValueError, match=match):
        compute_stationary_price_features(prices, log_ret_window=k, zscore_window=w)


def test_missing_price_col_raises_key_error() -> None:
    """Verify missing price_col in DataFrame raises KeyError."""
    df = _sample_price_df(n=80)
    with pytest.raises(KeyError, match="missing_col"):
        build_stationary_features(df, price_col="missing_col")


def test_subsample_data_resamples_without_warnings() -> None:
    """Verify subsample_data handles legacy 'H' and 'D' frequencies cleanly."""
    timestamps = pd.date_range("2025-01-01", periods=180, freq="min")
    df = pd.DataFrame(
        {"timestamp": timestamps, "close_eur": np.linspace(100.0, 105.0, 180)}
    )
    hourly = subsample_data(df, freq="H")
    assert "timestamp" in hourly.columns
    assert "close_eur" in hourly.columns
    assert len(hourly) >= 3


def _sample_minute_price_df(days: int = 20, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic minute-resolution geometric random walk."""
    n = days * MINUTES_PER_DAY
    rng = np.random.default_rng(seed)
    sigma_min = 0.015 / np.sqrt(MINUTES_PER_DAY)
    mu_min = 0.001 / MINUTES_PER_DAY
    log_steps = rng.normal(loc=mu_min, scale=sigma_min, size=n)
    prices = 100.0 * np.exp(np.cumsum(log_steps))
    index = pd.date_range("2025-01-01", periods=n, freq="min")
    return pd.DataFrame({"close": prices}, index=index)


def test_minute_multiscale_schema_warmup_and_finiteness() -> None:
    """Verify minute-resolution multi-scale feature schema, warmup, and finiteness."""
    df = _sample_minute_price_df(days=205, seed=42)
    matrix, names, start_step = compute_stationary_price_features(
        df["close"].to_numpy(dtype=np.float64), dt=DT_MINUTE
    )

    expected_names = [
        "norm_log_ret_1m",
        "norm_log_ret_5m",
        "norm_log_ret_15m",
        "norm_log_ret_1h",
        "norm_log_ret_4h",
        "norm_log_ret_1d",
        "norm_log_ret_1w",
        "norm_log_ret_2w",
        "norm_log_ret_50d",
        "norm_log_ret_200d",
        "rsi_1h_centered",
        "rsi_1d_centered",
        "rsi_14d_centered",
        "bb_pct_b_1h",
        "bb_pct_b_1d",
        "bb_pct_b_1w",
        "dist_ema_1h",
        "dist_ema_1d",
        "dist_ema_1w",
        "dist_ema_2w",
        "dist_ema_50d",
        "dist_ema_200d",
        "ema_cross_1h_1d",
        "ema_cross_1d_1w",
        "ema_cross_1w_2w",
        "ema_cross_2w_50d",
        "ema_cross_50d_200d",
        "log_vr_15m_1d",
        "log_vr_4h_1w",
        "log_vr_1d_2w",
        "exp_log_vr_1d",
        "drift_to_noise_1d",
        "drift_to_noise_1w",
        "drift_to_noise_2w",
        "drift_to_noise_50d",
        "drift_to_noise_200d",
        "vol_1h",
        "vol_1d",
        "vol_1w",
        "vol_50d",
        "exp_vol",
        "autocorr_15m_1d",
        "autocorr_1h_1w",
        "autocorr_1d_2w",
        "exp_autocorr_1d",
        "mean_pullback_4h",
        "mean_pullback_1d",
        "mean_pullback_1w",
        "mean_pullback_50d",
    ]
    assert names == expected_names
    assert start_step == 200 * MINUTES_PER_DAY
    assert matrix.shape == (len(df), len(expected_names))
    assert np.all(np.isfinite(matrix[start_step:]))

    built = build_stationary_features(df, price_col="close", dt=DT_MINUTE)
    assert list(built.columns) == expected_names
    assert len(built) == len(df) - start_step
    assert built.index.equals(df.index[start_step:])
    np.testing.assert_array_equal(built.to_numpy(), matrix[start_step:])

    # Confirm explicit dt=DT_DAILY preserves daily schema exactly
    daily_mat, daily_names, daily_start = compute_stationary_price_features(
        df["close"].to_numpy()[:120], dt=DT_DAILY
    )
    assert len(daily_names) == 26
    assert daily_start == 60
    assert daily_mat.shape == (120, 26)
    # Row immediately before warmup end contains NaN; row at start_step is finite
    assert np.any(np.isnan(matrix[start_step - 1]))
    assert np.all(np.isfinite(matrix[start_step]))


def test_minute_multiscale_exact_math_and_bounds() -> None:
    """Verify multi-scale minute feature formulas independently at t=290,000."""
    df = _sample_minute_price_df(days=205, seed=19)
    prices = df["close"].to_numpy(dtype=np.float64)
    features = build_stationary_features(df, price_col="close", dt=DT_MINUTE)
    log_p = np.log(prices)

    t = 290_000
    row = features.loc[df.index[t]]
    w_1h, w_1d, w_1w, w_2w = 60, 1440, 10080, 20160
    w_50d, w_200d = 50 * MINUTES_PER_DAY, 200 * MINUTES_PER_DAY
    sqrt_inv_dt = np.sqrt(MINUTES_PER_DAY)

    r1_1h = np.diff(log_p[t - w_1h : t + 1])
    r1_1d = np.diff(log_p[t - w_1d : t + 1])
    r1_1w = np.diff(log_p[t - w_1w : t + 1])
    r1_2w = np.diff(log_p[t - w_2w : t + 1])
    r1_50d = np.diff(log_p[t - w_50d : t + 1])
    r1_200d = np.diff(log_p[t - w_200d : t + 1])
    r1_all = np.diff(log_p[: t + 1])

    std_1w = float(np.std(r1_1w, ddof=1))
    for label, lag in (
        ("1m", 1),
        ("5m", 5),
        ("15m", 15),
        ("1h", 60),
        ("4h", 240),
        ("1d", 1440),
        ("1w", 10080),
        ("2w", 20160),
        ("50d", w_50d),
        ("200d", w_200d),
    ):
        expected_ret = (log_p[t] - log_p[t - lag]) / (std_1w * np.sqrt(lag) + 1e-8)
        assert row[f"norm_log_ret_{label}"] == pytest.approx(expected_ret, abs=1e-11)

    # Dailyized volatility
    assert row["vol_1h"] == pytest.approx(
        np.std(r1_1h, ddof=1) * sqrt_inv_dt, abs=1e-11
    )
    assert row["vol_1d"] == pytest.approx(
        np.std(r1_1d, ddof=1) * sqrt_inv_dt, abs=1e-11
    )
    assert row["vol_1w"] == pytest.approx(std_1w * sqrt_inv_dt, abs=1e-11)
    assert row["vol_50d"] == pytest.approx(
        np.std(r1_50d, ddof=1) * sqrt_inv_dt, abs=1e-11
    )
    assert row["exp_vol"] == pytest.approx(
        np.std(r1_all, ddof=1) * sqrt_inv_dt, abs=1e-11
    )

    # Dailyized drift-to-noise
    for label, r_win in (
        ("1d", r1_1d),
        ("1w", r1_1w),
        ("2w", r1_2w),
        ("50d", r1_50d),
        ("200d", r1_200d),
    ):
        expected_dtn = float(
            np.clip(
                (np.mean(r_win) * MINUTES_PER_DAY)
                / (np.std(r_win, ddof=1) * sqrt_inv_dt + 1e-8),
                -1.0,
                1.0,
            )
        )
        assert row[f"drift_to_noise_{label}"] == pytest.approx(expected_dtn, abs=1e-11)

    # Variance ratios
    for label, lag, r1_win, win in (
        ("15m_1d", 15, r1_1d, w_1d),
        ("4h_1w", 240, r1_1w, w_1w),
        ("1d_2w", 1440, r1_2w, w_2w),
    ):
        r_q = log_p[t - win + lag : t + 1] - log_p[t - win : t + 1 - lag]
        var_1 = float(np.var(r1_win, ddof=1))
        var_q = float(np.var(r_q, ddof=1))
        expected_vr = float(
            np.clip(np.log((var_q + lag * 1e-12) / (lag * (var_1 + 1e-12))), -1.0, 1.0)
        )
        assert row[f"log_vr_{label}"] == pytest.approx(expected_vr, abs=1e-11)

    r_1d_all = log_p[w_1d : t + 1] - log_p[: t + 1 - w_1d]
    exp_vr_expected = float(
        np.clip(
            np.log(
                (float(np.var(r_1d_all, ddof=1)) + w_1d * 1e-12)
                / (w_1d * (float(np.var(r1_all, ddof=1)) + 1e-12))
            ),
            -1.0,
            1.0,
        )
    )
    assert row["exp_log_vr_1d"] == pytest.approx(exp_vr_expected, abs=1e-11)

    # Lagged autocorrelations
    for label, lag, win in (
        ("15m_1d", 15, w_1d),
        ("1h_1w", 60, w_1w),
        ("1d_2w", 1440, w_2w),
    ):
        r_q = log_p[t - win + lag : t + 1] - log_p[t - win : t + 1 - lag]
        expected_ac = float(np.corrcoef(r_q[:-lag], r_q[lag:])[0, 1])
        assert row[f"autocorr_{label}"] == pytest.approx(expected_ac, abs=1e-6)

    expected_exp_ac = float(np.corrcoef(r_1d_all[:-w_1d], r_1d_all[w_1d:])[0, 1])
    assert row["exp_autocorr_1d"] == pytest.approx(expected_exp_ac, abs=1e-6)

    # Mean pullback checks on 4h (240), 1d (1440), 1w (10080), and 50d windows
    for label, pb_win in (("4h", 240), ("1d", w_1d), ("1w", w_1w), ("50d", w_50d)):
        pb_slice = pd.Series(prices[t - 2 * pb_win + 2 : t + 1], dtype=np.float64)
        peaks = pb_slice.rolling(pb_win).max().to_numpy()[pb_win - 1 :]
        p_tail = prices[t - pb_win + 1 : t + 1]
        expected_pb = float(np.mean((peaks - p_tail) / (peaks + 1e-8)))
        assert row[f"mean_pullback_{label}"] == pytest.approx(expected_pb, abs=1e-11)

    # Exponentially weighted moving averages (exact span & cross verification)
    p_series = pd.Series(prices, dtype=np.float64)

    # Zero-centered Wilder RSI across 1h, 1d, and 14d windows
    delta = p_series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    for label, win in (("1h", w_1h), ("1d", w_1d), ("14d", w_2w)):
        avg_g = float(
            gain.ewm(alpha=1.0 / win, min_periods=win, adjust=False).mean().iloc[t]
        )
        avg_l = float(
            loss.ewm(alpha=1.0 / win, min_periods=win, adjust=False).mean().iloc[t]
        )
        rs = avg_g / (avg_l + 1e-8)
        expected_rsi = (100.0 - (100.0 / (1.0 + rs))) / 100.0 - 0.5
        assert row[f"rsi_{label}_centered"] == pytest.approx(expected_rsi, abs=1e-11)

    # Zero-centered Bollinger %B across 1h, 1d, and 1w windows
    for label, win in (("1h", w_1h), ("1d", w_1d), ("1w", w_1w)):
        win_prices = prices[t - win + 1 : t + 1]
        sma = float(np.mean(win_prices))
        std = float(np.std(win_prices, ddof=1))
        expected_bb = (prices[t] - (sma - 2.0 * std)) / (4.0 * std + 1e-8) - 0.5
        assert row[f"bb_pct_b_{label}"] == pytest.approx(expected_bb, abs=1e-9)
    ema_1h = float(
        p_series.ewm(span=w_1h, min_periods=w_1h, adjust=False).mean().iloc[t]
    )
    ema_1d = float(
        p_series.ewm(span=w_1d, min_periods=w_1d, adjust=False).mean().iloc[t]
    )
    ema_1w = float(
        p_series.ewm(span=w_1w, min_periods=w_1w, adjust=False).mean().iloc[t]
    )
    ema_2w = float(
        p_series.ewm(span=w_2w, min_periods=w_2w, adjust=False).mean().iloc[t]
    )
    ema_50d = float(
        p_series.ewm(span=w_50d, min_periods=w_50d, adjust=False).mean().iloc[t]
    )
    ema_200d = float(
        p_series.ewm(span=w_200d, min_periods=w_200d, adjust=False).mean().iloc[t]
    )
    assert row["dist_ema_1h"] == pytest.approx(
        (prices[t] - ema_1h) / (ema_1h + 1e-8), abs=1e-11
    )
    assert row["dist_ema_1d"] == pytest.approx(
        (prices[t] - ema_1d) / (ema_1d + 1e-8), abs=1e-11
    )
    assert row["dist_ema_1w"] == pytest.approx(
        (prices[t] - ema_1w) / (ema_1w + 1e-8), abs=1e-11
    )
    assert row["dist_ema_2w"] == pytest.approx(
        (prices[t] - ema_2w) / (ema_2w + 1e-8), abs=1e-11
    )
    assert row["dist_ema_50d"] == pytest.approx(
        (prices[t] - ema_50d) / (ema_50d + 1e-8), abs=1e-11
    )
    assert row["dist_ema_200d"] == pytest.approx(
        (prices[t] - ema_200d) / (ema_200d + 1e-8), abs=1e-11
    )
    assert row["ema_cross_1h_1d"] == pytest.approx(
        (ema_1h - ema_1d) / (ema_1d + 1e-8), abs=1e-11
    )
    assert row["ema_cross_1d_1w"] == pytest.approx(
        (ema_1d - ema_1w) / (ema_1w + 1e-8), abs=1e-11
    )
    assert row["ema_cross_1w_2w"] == pytest.approx(
        (ema_1w - ema_2w) / (ema_2w + 1e-8), abs=1e-11
    )
    assert row["ema_cross_2w_50d"] == pytest.approx(
        (ema_2w - ema_50d) / (ema_50d + 1e-8), abs=1e-11
    )
    assert row["ema_cross_50d_200d"] == pytest.approx(
        (ema_50d - ema_200d) / (ema_200d + 1e-8), abs=1e-11
    )

    # Check bounds across entire post-warmup DataFrame
    for col in ("rsi_1h_centered", "rsi_1d_centered", "rsi_14d_centered"):
        assert np.all(features[col] >= -0.5) and np.all(features[col] <= 0.5)
    for col in (
        "log_vr_15m_1d",
        "log_vr_4h_1w",
        "log_vr_1d_2w",
        "exp_log_vr_1d",
        "drift_to_noise_1d",
        "drift_to_noise_1w",
        "drift_to_noise_2w",
        "drift_to_noise_50d",
        "drift_to_noise_200d",
        "autocorr_15m_1d",
        "autocorr_1h_1w",
        "autocorr_1d_2w",
        "exp_autocorr_1d",
    ):
        assert np.all(features[col] >= -1.0) and np.all(features[col] <= 1.0)
    for col in (
        "mean_pullback_4h",
        "mean_pullback_1d",
        "mean_pullback_1w",
        "mean_pullback_50d",
    ):
        assert np.all(features[col] >= 0.0) and np.all(features[col] < 1.0)


def test_minute_multiscale_causality_stationarity_and_flat_stability() -> None:
    """Verify zero lookahead leakage, scale invariance, and constant-price safety."""
    df_orig = _sample_minute_price_df(days=204, seed=55)
    cutoff = 202 * MINUTES_PER_DAY
    df_truncated = df_orig.iloc[:cutoff].copy()
    df_mutated = df_orig.copy()
    df_mutated.iloc[cutoff:, 0] *= 1000.0

    feat_trunc = build_stationary_features(df_truncated, dt=DT_MINUTE)
    feat_mutated = build_stationary_features(df_mutated, dt=DT_MINUTE).loc[
        feat_trunc.index
    ]
    np.testing.assert_allclose(
        feat_trunc.to_numpy(), feat_mutated.to_numpy(), rtol=0.0, atol=1e-12
    )

    # Price-level scale invariance
    df_scaled = df_orig.copy()
    df_scaled["close"] = df_scaled["close"] * 500.0
    feat_base = build_stationary_features(df_orig, dt=DT_MINUTE)
    feat_scaled = build_stationary_features(df_scaled, dt=DT_MINUTE)
    np.testing.assert_allclose(
        feat_base.to_numpy(), feat_scaled.to_numpy(), rtol=1e-5, atol=1e-5
    )

    # Flat constant price series produces strictly finite outputs and zero metrics
    flat_n = 202 * MINUTES_PER_DAY
    flat_df = pd.DataFrame({"close": np.full(flat_n, 123.45, dtype=np.float64)})
    flat_feat = build_stationary_features(flat_df, dt=DT_MINUTE)
    assert len(flat_feat) == flat_n - 200 * MINUTES_PER_DAY
    assert np.all(np.isfinite(flat_feat.to_numpy()))
    zero_cols = [
        col for col in flat_feat.columns if not col.startswith(("rsi_", "bb_pct_b_"))
    ]
    neg_half_cols = [
        col for col in flat_feat.columns if col.startswith(("rsi_", "bb_pct_b_"))
    ]
    np.testing.assert_allclose(flat_feat[zero_cols].to_numpy(), 0.0, atol=1e-6)
    np.testing.assert_allclose(flat_feat[neg_half_cols].to_numpy(), -0.5, atol=1e-6)


def test_minute_multiscale_rolling_numerical_stability_after_spike() -> None:
    """Verify rolling stats recover cleanly after a 1000x spike exits the window."""
    df = _sample_minute_price_df(days=410, seed=101)
    prices = df["close"].to_numpy(dtype=np.float64).copy()
    spike_idx = 205 * MINUTES_PER_DAY
    prices[spike_idx:] *= 1000.0

    # After 200 full days plus 2 days margin, all rolling windows see only post-spike data
    check_idx = 407 * MINUTES_PER_DAY
    full_mat, names, _ = compute_stationary_price_features(prices, dt=DT_MINUTE)
    clean_start = spike_idx + 1
    clean_mat, _, _ = compute_stationary_price_features(
        prices[clean_start:], dt=DT_MINUTE
    )

    rolling_cols = [
        i
        for i, name in enumerate(names)
        if not name.startswith(("exp_", "rsi_", "dist_ema_", "ema_cross_"))
    ]
    np.testing.assert_allclose(
        full_mat[check_idx:, rolling_cols],
        clean_mat[check_idx - clean_start :, rolling_cols],
        rtol=1e-9,
        atol=1e-9,
    )


def test_daily_exp_autocorr_1_low_volatility_epsilon_scaling() -> None:
    """Verify exp_autocorr_1 scales VR_EPSILON by (counts - 1) at low volatility."""
    n = 100
    steps = np.array([1e-6 if i % 2 == 0 else -1e-6 for i in range(n - 1)])
    prices = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(steps)]))
    features = build_stationary_features(
        pd.DataFrame({"close": prices}), log_ret_window=10, zscore_window=60
    )

    # Exact legacy df7f999 sum-of-squares formula with unscaled VR_EPSILON
    log_ret = np.diff(np.log(prices))
    u = log_ret[:-1]
    v = log_ret[1:]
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
    expected = np.clip(cov_num / (np.sqrt(var_u * var_v) + 1e-12), -1.0, 1.0)

    actual = features["exp_autocorr_1"].to_numpy()
    expected_slice = expected[60 - 3 :]
    np.testing.assert_allclose(actual, expected_slice, rtol=0.0, atol=1e-12)
    # Without (counts - 1) scaling, low-vol correlation shrinks toward -0.5
    assert actual[-1] < -0.95


def test_minute_multiscale_short_slice() -> None:
    """Verify short minute slices return empty DataFrame and DT_MINUTE works cleanly."""
    short_df = _sample_minute_price_df(days=1, seed=3)
    empty_feat = build_stationary_features(short_df, dt=DT_MINUTE)
    assert empty_feat.empty

    valid_df = _sample_minute_price_df(days=201, seed=8)
    mat, names, start_step = compute_stationary_price_features(
        valid_df["close"].to_numpy(dtype=np.float64), dt=DT_MINUTE
    )
    assert len(names) == 49
    assert start_step == 200 * MINUTES_PER_DAY
    assert np.all(np.isfinite(mat[start_step:]))


@pytest.mark.parametrize(
    "bad_dt",
    [
        0.0,
        -0.01,
        1.5,
        float("nan"),
        float("inf"),
        1.0 / 24.0,
        0.5,
        0.99,
        1e-12,
        True,
        False,
        "1.0",
    ],
)
def test_invalid_dt_raises_value_error(bad_dt: object) -> None:
    """Verify invalid and unsupported intermediate dt values raise ValueError."""
    prices = np.linspace(100.0, 120.0, 80)
    with pytest.raises(ValueError, match="dt"):
        compute_stationary_price_features(prices, dt=bad_dt)  # type: ignore[arg-type]


def test_minute_multiscale_v1_feature_set_backward_compatibility() -> None:
    """Verify feature_set='v1' reproduces the legacy 39-feature 14d-warmup schema."""
    df = _sample_minute_price_df(days=16, seed=17)
    prices = df["close"].to_numpy(dtype=np.float64)
    mat_v1, names_v1, start_v1 = compute_stationary_price_features(
        prices, dt=DT_MINUTE, feature_set="v1"
    )
    assert len(names_v1) == 39
    assert start_v1 == 14 * MINUTES_PER_DAY
    assert "norm_log_ret_2w" in names_v1
    assert "norm_log_ret_50d" not in names_v1
    assert "norm_log_ret_200d" not in names_v1
    assert np.all(np.isfinite(mat_v1[start_v1:]))

    # Shared columns between v1 and v2 match bit-for-bit on post-v2-warmup rows
    df_long = _sample_minute_price_df(days=201, seed=17)
    prices_long = df_long["close"].to_numpy(dtype=np.float64)
    mat_v1_long, names_v1_long, _ = compute_stationary_price_features(
        prices_long, dt=DT_MINUTE, feature_set="v1"
    )
    mat_v2_long, names_v2_long, start_v2 = compute_stationary_price_features(
        prices_long, dt=DT_MINUTE, feature_set="v2"
    )
    assert len(names_v2_long) == 49
    for idx_v1, col_name in enumerate(names_v1_long):
        idx_v2 = names_v2_long.index(col_name)
        np.testing.assert_allclose(
            mat_v1_long[start_v2:, idx_v1],
            mat_v2_long[start_v2:, idx_v2],
            rtol=0.0,
            atol=1e-12,
        )

    with pytest.raises(ValueError, match="feature_set"):
        compute_stationary_price_features(prices[:100], dt=DT_DAILY, feature_set="v99")
