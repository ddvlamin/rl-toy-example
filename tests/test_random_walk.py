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


def _ar1_reference(
    n_steps: int,
    phi: float,
    sigma_ou: float,
    seed: int,
) -> np.ndarray:
    """Compute exact AR(1) OU reference matching generate_gbm_regimes RNG draws."""
    rng = np.random.default_rng(seed)
    # First standard_normal(n_steps) is consumed by GBM shocks.
    _ = rng.standard_normal(n_steps)
    ou_shocks = rng.standard_normal(n_steps)
    ou_shocks[0] = 0.0
    ou_expected = np.zeros(n_steps, dtype=np.float64)
    for t in range(1, n_steps):
        ou_expected[t] = phi * ou_expected[t - 1] + sigma_ou * ou_shocks[t]
    return ou_expected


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
    ou_expected = _ar1_reference(n_steps, 1.0 - ou_theta, ou_sigma, seed)

    assert ou_actual[0] == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(ou_actual, ou_expected, rtol=0.0, atol=1e-14)


def test_ou_handles_large_series_without_quadratic_memory() -> None:
    """Verify 50,000-step OU series runs in O(N) memory (O(N^2) would need 20 GB)."""
    n_steps = 50_000
    tracemalloc.start()
    try:
        df = generate_gbm_regimes(
            regime_lengths=(n_steps,),
            regime_drifts=(0.0,),
            volatility=0.01,
            ou_theta=0.15,
            ou_sigma=0.02,
            initial_price=100.0,
            seed=7,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(df) == n_steps
    assert peak_bytes < 50 * 1024 * 1024, (
        f"50k-step generation peaked at {peak_bytes / (1024 * 1024):.1f} MiB "
        "(budget < 50 MiB)"
    )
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

    # Default branch with dt != 1.0 interprets regime_lengths in days
    df_default_min = generate_gbm_regimes(
        regime_lengths=(1, 1),
        regime_drifts=(0.0, 0.0),
        dt=DT_MINUTE,
        seed=42,
    )
    assert len(df_default_min) == 2 * MINUTES_PER_DAY
    assert df_default_min["timestamp"].iloc[1] - df_default_min["timestamp"].iloc[
        0
    ] == (pd.Timedelta(minutes=1))

    df_default_coarse = generate_gbm_regimes(
        regime_lengths=(1,),
        regime_drifts=(0.0,),
        dt=10.0,
        seed=42,
    )
    assert len(df_default_coarse) == 1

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
    with pytest.raises(ValueError, match="too small"):
        generate_gbm_regimes(dt=1e-16)
    with pytest.raises(ValueError, match="too large"):
        generate_gbm_regimes(dt=200_000.0)
    with pytest.raises(ValueError, match="too large"):
        generate_gbm_regimes(dt=1e308)
    with pytest.raises(ValueError, match="duration_days"):
        generate_gbm_regimes(duration_days=0.0)
    with pytest.raises(ValueError, match="duration_days"):
        generate_gbm_regimes(duration_days=-1.0)
    with pytest.raises(ValueError, match="duration_days"):
        generate_gbm_regimes(duration_days=float("nan"))
    with pytest.raises(ValueError, match="duration_days"):
        generate_gbm_regimes(duration_days=float("inf"))
    with pytest.raises(ValueError, match=">= 1 step"):
        generate_gbm_regimes(duration_days=0.1, dt=1.0)
    with pytest.raises(ValueError, match="total_steps"):
        generate_gbm_regimes(total_steps=0)
    with pytest.raises(ValueError, match="total_steps"):
        generate_gbm_regimes(total_steps=-5)
    with pytest.raises(ValueError, match="integer"):
        generate_gbm_regimes(total_steps=True)
    with pytest.raises(ValueError, match="integer"):
        generate_gbm_regimes(total_steps=False)
    with pytest.raises(ValueError, match="integer"):
        generate_gbm_regimes(total_steps=10.5)  # type: ignore[arg-type]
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


def test_ou_rescaling_exact_minute_recurrence() -> None:
    """Verify minute-scale OU matches the exact rescaled AR(1) recurrence."""
    ou_theta_day = 0.20
    ou_sigma_day = 0.015
    initial_price = 100.0
    n_steps = 2000
    seed = 77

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

    kappa = -math.log1p(-ou_theta_day)
    phi_min = math.exp(-kappa * DT_MINUTE)
    sigma_inf = ou_sigma_day / math.sqrt(ou_theta_day * (2.0 - ou_theta_day))
    sigma_ou_min = sigma_inf * math.sqrt(-math.expm1(-2.0 * kappa * DT_MINUTE))
    ou_expected = _ar1_reference(n_steps, phi_min, sigma_ou_min, seed)

    np.testing.assert_allclose(ou_actual, ou_expected, rtol=0.0, atol=1e-13)


def test_ou_rescaling_statistical_invariance() -> None:
    """Verify minute-scale OU preserves stationary std and 1-day autocorrelation."""
    ou_theta_day = 0.20
    ou_sigma_day = 0.015
    initial_price = 100.0
    sigma_inf = ou_sigma_day / math.sqrt(ou_theta_day * (2.0 - ou_theta_day))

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


def test_ou_theta_one_white_noise_limit() -> None:
    """Verify ou_theta=1.0 at sub-daily dt yields finite white noise."""
    ou_sigma = 0.01
    initial_price = 100.0
    df_edge = generate_gbm_regimes(
        regime_lengths=(10,),
        regime_drifts=(0.0,),
        volatility=0.0,
        ou_theta=1.0,
        ou_sigma=ou_sigma,
        initial_price=initial_price,
        dt=DT_MINUTE,
        total_steps=20_000,
        seed=5,
    )
    prices = df_edge["close_eur"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(prices))
    ou_cycle = np.log(prices / initial_price)
    assert ou_cycle[0] == 0.0
    assert float(np.std(ou_cycle[1:])) == pytest.approx(ou_sigma, rel=0.05)
    lag1_acf = float(np.corrcoef(ou_cycle[1:-1], ou_cycle[2:])[0, 1])
    assert lag1_acf == pytest.approx(0.0, abs=0.03)


def test_ou_tiny_positive_theta_does_not_underflow() -> None:
    """Verify tiny positive ou_theta=1e-17 does not underflow to ZeroDivisionError."""
    initial_price = 100.0
    df = generate_gbm_regimes(
        regime_lengths=(10,),
        regime_drifts=(0.0,),
        volatility=0.0,
        ou_theta=1e-17,
        ou_sigma=0.01,
        initial_price=initial_price,
        dt=DT_MINUTE,
        total_steps=200,
        seed=5,
    )
    prices = df["close_eur"].to_numpy(dtype=np.float64)
    assert prices[0] == initial_price
    assert np.all(np.isfinite(prices))
    assert np.all(prices > 0.0)


def test_full_year_minute_generation_budget_and_all_scenarios() -> None:
    """Verify all canonical scenarios generate 525,600-step 1-year series within budget."""
    for idx, (name, cfg) in enumerate(GBM_SCENARIOS.items()):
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

        # Verify annualized drift direction/plausibility against scenario parameters
        lengths = np.asarray(cfg["regime_lengths"], dtype=np.float64)
        drifts = np.asarray(cfg["regime_drifts"], dtype=np.float64)
        exp_mu_day = float(np.sum(lengths * drifts) / np.sum(lengths))
        vol_day = float(cfg["volatility"])
        exp_ann_log_ret = (exp_mu_day - 0.5 * vol_day**2) * DAYS_PER_YEAR
        exp_ann_vol = vol_day * math.sqrt(DAYS_PER_YEAR)
        ann_log_ret = math.log(prices[-1] / prices[0])
        assert abs(ann_log_ret - exp_ann_log_ret) < 2.0 * exp_ann_vol, (
            f"{name} ann_log_ret={ann_log_ret:.3f} far from "
            f"expected={exp_ann_log_ret:.3f}"
        )
        if name in ("high_beta_pullbacks", "steady_grind"):
            assert ann_log_ret > 0.0, f"{name} expected positive annual return"
        elif name == "range_bound":
            assert abs(ann_log_ret) < 0.15, f"{name} expected near-flat annual return"

        # Daily sampled return std should match combined GBM + OU 1-day theoretical std
        ou_theta = float(cfg["ou_theta"])
        ou_sigma = float(cfg["ou_sigma"])
        sigma_inf = ou_sigma / math.sqrt(ou_theta * (2.0 - ou_theta))
        exp_daily_std = math.sqrt(vol_day**2 + 2.0 * ou_theta * sigma_inf**2)
        daily_prices = prices[::MINUTES_PER_DAY]
        daily_log_rets = np.diff(np.log(daily_prices))
        daily_std = float(np.std(daily_log_rets, ddof=1))
        assert daily_std == pytest.approx(exp_daily_std, rel=0.10)
        ann_vol = daily_std * math.sqrt(DAYS_PER_YEAR)
        assert 0.05 < ann_vol < 1.5, (
            f"{name} annualized vol out of range: {ann_vol:.4f}"
        )
