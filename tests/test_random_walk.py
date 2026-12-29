"""Unit tests for O(N) OU generation and minute-resolution GBM series."""

from __future__ import annotations

import math
import time
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from trader.random_walk import (
    DAYS_PER_YEAR,
    DT_DAILY,
    DT_MINUTE,
    GBM_SCENARIOS,
    MINUTES_PER_DAY,
    MINUTES_PER_YEAR,
    generate_gbm_regimes,
    sample_gbm_scenario,
)


def test_ou_linear_time_matches_exact_ar1_recurrence() -> None:
    """Verify O(N) OU cycle matches exact AR(1) recurrence to machine precision."""
    n_steps = 500
    ou_theta = 0.15
    ou_sigma = 0.02
    initial_price = 100.0
    seed = 12345

    df = generate_gbm_regimes(
        regime_lengths=(n_steps,),
        regime_drifts=(0.0,),
        volatility=0.0,
        ou_theta=ou_theta,
        ou_sigma=ou_sigma,
        initial_price=initial_price,
        seed=seed,
    )
    ou_actual = np.log(df["close_eur"].to_numpy(dtype=np.float64) / initial_price)

    # Reconstruct the exact same random draws: first standard_normal(n) is GBM shocks,
    # second standard_normal(n) is OU shocks.
    rng = np.random.default_rng(seed)
    _ = rng.standard_normal(n_steps)
    ou_shocks = rng.standard_normal(n_steps)
    ou_shocks[0] = 0.0

    phi = 1.0 - ou_theta
    ou_expected = np.zeros(n_steps, dtype=np.float64)
    for t in range(1, n_steps):
        ou_expected[t] = phi * ou_expected[t - 1] + ou_sigma * ou_shocks[t]

    assert ou_actual[0] == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(ou_actual, ou_expected, rtol=0.0, atol=1e-14)


def test_ou_handles_large_series_without_quadratic_memory() -> None:
    """Verify 50,000-step OU series runs in O(N) memory (O(N^2) would need 20 GB)."""
    n_steps = 50_000
    df = generate_gbm_regimes(
        regime_lengths=(n_steps,),
        regime_drifts=(0.0,),
        volatility=0.01,
        ou_theta=0.15,
        ou_sigma=0.02,
        initial_price=100.0,
        seed=7,
    )
    assert len(df) == n_steps
    prices = df["close_eur"].to_numpy()
    assert np.all(np.isfinite(prices))
    assert np.all(prices > 0.0)


def test_configurable_dt_duration_and_timestamps() -> None:
    """Verify dt, duration_days, total_steps, and timestamp spacing."""
    assert MINUTES_PER_DAY == 1440
    assert DAYS_PER_YEAR == 365
    assert MINUTES_PER_YEAR == 525_600
    assert DT_DAILY == 1.0
    assert DT_MINUTE == pytest.approx(1.0 / 1440.0)

    # Full 1-year 1-minute episode: 525,600 steps from 2023-01-01 00:00 to 2023-12-31 23:59
    df_year = generate_gbm_regimes(
        **GBM_SCENARIOS["range_bound"],
        dt=DT_MINUTE,
        duration_days=DAYS_PER_YEAR,
        seed=42,
    )
    assert len(df_year) == MINUTES_PER_YEAR
    assert df_year["timestamp"].iloc[0] == pd.Timestamp("2023-01-01 00:00:00")
    assert df_year["timestamp"].iloc[1] == pd.Timestamp("2023-01-01 00:01:00")
    assert df_year["timestamp"].iloc[-1] == pd.Timestamp("2023-12-31 23:59:00")

    # Short 1-day slice at 1-minute resolution for fast tests
    df_day = generate_gbm_regimes(
        **GBM_SCENARIOS["steady_grind"],
        dt=DT_MINUTE,
        duration_days=1.0,
        seed=42,
    )
    assert len(df_day) == MINUTES_PER_DAY
    assert df_day["timestamp"].iloc[-1] == pd.Timestamp("2023-01-01 23:59:00")

    # Explicit total_steps slice at 1-minute resolution
    df_slice = generate_gbm_regimes(
        **GBM_SCENARIOS["boom_and_bust"],
        dt=DT_MINUTE,
        total_steps=600,
        seed=42,
    )
    assert len(df_slice) == 600
    assert df_slice["timestamp"].iloc[1] - df_slice["timestamp"].iloc[
        0
    ] == pd.Timedelta(minutes=1)

    # sample_gbm_scenario forwards dt, duration_days, total_steps
    name, df_sampled = sample_gbm_scenario(
        scenarios=("high_beta_pullbacks",),
        seed=99,
        dt=DT_MINUTE,
        duration_days=2.0,
    )
    assert name == "high_beta_pullbacks"
    assert len(df_sampled) == 2 * MINUTES_PER_DAY
    assert df_sampled["timestamp"].iloc[1] - df_sampled["timestamp"].iloc[0] == (
        pd.Timedelta(minutes=1)
    )


def test_dt_and_duration_validation() -> None:
    """Verify invalid dt, duration_days, and total_steps raise ValueError."""
    with pytest.raises(ValueError, match="dt"):
        generate_gbm_regimes(dt=0.0)
    with pytest.raises(ValueError, match="dt"):
        generate_gbm_regimes(dt=-1.0)
    with pytest.raises(ValueError, match="dt"):
        generate_gbm_regimes(dt=float("nan"))
    with pytest.raises(ValueError, match="duration_days"):
        generate_gbm_regimes(duration_days=0.0)
    with pytest.raises(ValueError, match="total_steps"):
        generate_gbm_regimes(total_steps=0)
    with pytest.raises(ValueError, match="at most one"):
        generate_gbm_regimes(duration_days=10.0, total_steps=100)


def test_drift_and_diffusion_scaling_invariance_across_dt() -> None:
    """Verify deterministic drift and realized volatility scale accurately with dt."""
    mu_day = 0.002
    initial_price = 100.0
    duration_days = 10.0

    for dt in (DT_DAILY, 1.0 / 24.0, DT_MINUTE):
        df = generate_gbm_regimes(
            regime_lengths=(10,),
            regime_drifts=(mu_day,),
            volatility=0.0,
            ou_theta=0.0,
            ou_sigma=0.0,
            initial_price=initial_price,
            dt=dt,
            duration_days=duration_days,
            seed=0,
        )
        n_steps = len(df)
        expected_terminal = initial_price * math.exp(mu_day * (n_steps - 1) * dt)
        assert df["close_eur"].iloc[-1] == pytest.approx(expected_terminal, rel=1e-12)

    # Diffusion volatility at 1-minute resolution over 1 year (525,600 steps)
    sigma_day = 0.01
    df_vol = generate_gbm_regimes(
        regime_lengths=(365,),
        regime_drifts=(0.0,),
        volatility=sigma_day,
        ou_theta=0.0,
        ou_sigma=0.0,
        initial_price=100.0,
        dt=DT_MINUTE,
        duration_days=DAYS_PER_YEAR,
        seed=2025,
    )
    log_rets = np.diff(np.log(df_vol["close_eur"].to_numpy(dtype=np.float64)))
    realized_ann_vol = float(np.std(log_rets, ddof=1) * math.sqrt(MINUTES_PER_YEAR))
    expected_ann_vol = sigma_day * math.sqrt(DAYS_PER_YEAR)
    assert realized_ann_vol == pytest.approx(expected_ann_vol, rel=0.02)


def test_ou_rescaling_exact_recurrence_and_statistical_invariance() -> None:
    """Verify minute-scale OU matches exact rescaled AR(1) and preserves std/half-life."""
    ou_theta_day = 0.20
    ou_sigma_day = 0.015
    initial_price = 100.0
    n_steps = 2000
    seed = 77

    # 1. Exact per-minute AR(1) recurrence check
    df_short = generate_gbm_regimes(
        regime_lengths=(100,),
        regime_drifts=(0.0,),
        volatility=0.0,
        ou_theta=ou_theta_day,
        ou_sigma=ou_sigma_day,
        initial_price=initial_price,
        dt=DT_MINUTE,
        total_steps=n_steps,
        seed=seed,
    )
    ou_actual = np.log(df_short["close_eur"].to_numpy(dtype=np.float64) / initial_price)

    kappa = -math.log(1.0 - ou_theta_day)
    phi_min = math.exp(-kappa * DT_MINUTE)
    sigma_inf = ou_sigma_day / math.sqrt(1.0 - (1.0 - ou_theta_day) ** 2)
    sigma_ou_min = sigma_inf * math.sqrt(1.0 - phi_min**2)

    rng = np.random.default_rng(seed)
    _ = rng.standard_normal(n_steps)
    ou_shocks = rng.standard_normal(n_steps)
    ou_shocks[0] = 0.0
    ou_expected = np.zeros(n_steps, dtype=np.float64)
    for t in range(1, n_steps):
        ou_expected[t] = phi_min * ou_expected[t - 1] + sigma_ou_min * ou_shocks[t]

    np.testing.assert_allclose(ou_actual, ou_expected, rtol=0.0, atol=1e-13)

    # 2. Empirical stationary std and 1-day (lag=1440) autocorrelation across 4 years
    stds: list[float] = []
    acfs: list[float] = []
    for s in range(4):
        df_yr = generate_gbm_regimes(
            regime_lengths=(365,),
            regime_drifts=(0.0,),
            volatility=0.0,
            ou_theta=ou_theta_day,
            ou_sigma=ou_sigma_day,
            initial_price=initial_price,
            dt=DT_MINUTE,
            duration_days=DAYS_PER_YEAR,
            seed=100 + s,
        )
        x = np.log(df_yr["close_eur"].to_numpy(dtype=np.float64) / initial_price)
        stds.append(float(np.std(x)))
        acfs.append(float(np.corrcoef(x[:-MINUTES_PER_DAY], x[MINUTES_PER_DAY:])[0, 1]))

    assert float(np.mean(stds)) == pytest.approx(sigma_inf, rel=0.10)
    assert float(np.mean(acfs)) == pytest.approx(1.0 - ou_theta_day, abs=0.05)

    # 3. Edge case: ou_theta=1.0 at sub-daily dt must remain finite without log(0)
    df_edge = generate_gbm_regimes(
        regime_lengths=(10,),
        regime_drifts=(0.0,),
        volatility=0.0,
        ou_theta=1.0,
        ou_sigma=0.01,
        dt=DT_MINUTE,
        total_steps=200,
        seed=5,
    )
    assert np.all(np.isfinite(df_edge["close_eur"].to_numpy()))


def test_full_year_minute_generation_budget_and_all_scenarios() -> None:
    """Verify all canonical scenarios generate 525,600-step 1-year series within budget."""
    for idx, name in enumerate(GBM_SCENARIOS):
        tracemalloc.start()
        try:
            t0 = time.perf_counter()
            chosen, df = sample_gbm_scenario(
                scenarios=(name,),
                seed=1000 + idx,
                dt=DT_MINUTE,
                duration_days=DAYS_PER_YEAR,
            )
            elapsed = time.perf_counter() - t0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert chosen == name
        assert len(df) == MINUTES_PER_YEAR
        assert elapsed < 2.0, f"{name} took {elapsed:.3f}s (budget < 2.0s)"
        assert peak_bytes < 100 * 1024 * 1024, (
            f"{name} peaked at {peak_bytes / (1024 * 1024):.1f} MiB (budget < 100 MiB)"
        )

        prices = df["close_eur"].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(prices))
        assert np.all(prices > 0.0)

        # Daily sampled returns should exhibit realistic annualized volatility
        daily_prices = prices[::MINUTES_PER_DAY]
        daily_log_rets = np.diff(np.log(daily_prices))
        ann_vol = float(np.std(daily_log_rets, ddof=1) * math.sqrt(DAYS_PER_YEAR))
        assert 0.05 < ann_vol < 1.5, (
            f"{name} annualized vol out of range: {ann_vol:.4f}"
        )
