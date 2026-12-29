"""Stochastic Geometric Brownian Motion price generator with controllable trend regimes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

MINUTES_PER_DAY: int = 1440
DAYS_PER_YEAR: int = 365
MINUTES_PER_YEAR: int = DAYS_PER_YEAR * MINUTES_PER_DAY
DT_DAILY: float = 1.0
DT_MINUTE: float = 1.0 / MINUTES_PER_DAY

_NANOSECONDS_PER_DAY: int = 86_400 * 1_000_000_000

GBM_SCENARIOS: dict[str, dict[str, Any]] = {
    "range_bound": {
        "regime_lengths": (100, 80, 90, 85),
        "regime_drifts": (0.0002, -0.0002, 0.0003, -0.0001),
        "volatility": 0.004,
        "ou_theta": 0.20,
        "ou_sigma": 0.015,
        "initial_price": 100.0,
    },
    "high_beta_pullbacks": {
        "regime_lengths": (100, 80, 90, 85),
        "regime_drifts": (0.0012, 0.0005, 0.0015, 0.0008),
        "volatility": 0.008,
        "ou_theta": 0.18,
        "ou_sigma": 0.018,
        "initial_price": 100.0,
    },
    "boom_and_bust": {
        "regime_lengths": (100, 80, 90, 85),
        "regime_drifts": (0.0025, -0.0005, -0.0030, 0.0025),
        "volatility": 0.010,
        "ou_theta": 0.15,
        "ou_sigma": 0.010,
        "initial_price": 100.0,
    },
    "steady_grind": {
        "regime_lengths": (100, 80, 90, 85),
        "regime_drifts": (0.0012, -0.0004, 0.0013, 0.0002),
        "volatility": 0.0065,
        "ou_theta": 0.15,
        "ou_sigma": 0.0040,
        "initial_price": 100.0,
    },
}


def _validate_gbm_params(
    regime_lengths: Sequence[int],
    regime_drifts: Sequence[float],
    volatility: float,
    ou_theta: float,
    ou_sigma: float,
    initial_price: float,
    dt: float,
    duration_days: float | None,
    total_steps: int | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate regime configuration, volatility, OU, and step-resolution parameters."""
    if len(regime_lengths) == 0:
        raise ValueError("regime_lengths must be non-empty.")
    if len(regime_lengths) != len(regime_drifts):
        raise ValueError(
            f"regime_lengths ({len(regime_lengths)}) and regime_drifts "
            f"({len(regime_drifts)}) must have the same length."
        )

    lengths_arr = np.asarray(regime_lengths, dtype=np.int64)
    drifts_arr = np.asarray(regime_drifts, dtype=np.float64)
    if np.any(lengths_arr < 1):
        raise ValueError("All regime_lengths must be >= 1.")
    if not np.all(np.isfinite(drifts_arr)):
        raise ValueError("All regime_drifts must be finite.")
    if volatility < 0.0 or not math.isfinite(volatility):
        raise ValueError(f"volatility must be finite and >= 0, got {volatility}.")
    if not (0.0 <= ou_theta <= 1.0) or not math.isfinite(ou_theta):
        raise ValueError(f"ou_theta must be finite and in [0, 1], got {ou_theta}.")
    if ou_sigma < 0.0 or not math.isfinite(ou_sigma):
        raise ValueError(f"ou_sigma must be finite and >= 0, got {ou_sigma}.")
    if initial_price <= 0.0 or not math.isfinite(initial_price):
        raise ValueError(f"initial_price must be finite and > 0, got {initial_price}.")
    if dt <= 0.0 or not math.isfinite(dt):
        raise ValueError(f"dt must be finite and > 0, got {dt}.")
    step_ns = round(dt * _NANOSECONDS_PER_DAY)
    if step_ns < 1:
        raise ValueError(
            f"dt ({dt}) is too small to represent as a positive timedelta."
        )
    if duration_days is not None and total_steps is not None:
        raise ValueError("Specify at most one of duration_days and total_steps.")
    if duration_days is not None:
        if duration_days <= 0.0 or not math.isfinite(duration_days):
            raise ValueError(
                f"duration_days must be finite and > 0, got {duration_days}."
            )
        if round(duration_days / dt) < 1:
            raise ValueError(
                f"duration_days ({duration_days}) / dt ({dt}) must be >= 1 step."
            )
    if total_steps is not None and total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}.")

    return lengths_arr, drifts_arr, step_ns


def _allocate_regime_steps(
    lengths_arr: np.ndarray,
    target_steps: int,
) -> np.ndarray:
    """Allocate target_steps across regimes proportionally to lengths_arr."""
    weights = lengths_arr / float(lengths_arr.sum())
    raw = weights * target_steps
    allocated = np.floor(raw).astype(np.int64)
    remainder = target_steps - int(allocated.sum())
    if remainder > 0:
        fractional = raw - allocated
        top_indices = np.argsort(-fractional, kind="stable")[:remainder]
        allocated[top_indices] += 1
    return allocated


def _rescale_ou_params(
    ou_theta: float,
    ou_sigma: float,
    dt: float,
) -> tuple[float, float]:
    """Rescale daily OU parameters to step size dt preserving half-life and std."""
    if dt == 1.0 or ou_theta == 1.0:
        return ou_theta, ou_sigma

    kappa = -math.log(1.0 - ou_theta)
    theta_step = -math.expm1(-kappa * dt)
    one_minus_phi_sq = -math.expm1(-2.0 * kappa * dt)
    sigma_inf = ou_sigma / math.sqrt(ou_theta * (2.0 - ou_theta))
    sigma_ou_step = sigma_inf * math.sqrt(one_minus_phi_sq)
    return theta_step, sigma_ou_step


def generate_gbm_regimes(
    regime_lengths: Sequence[int] = (100, 80, 90, 85),
    regime_drifts: Sequence[float] = (0.003, 0.0, -0.0025, 0.002),
    volatility: float = 0.015,
    ou_theta: float = 0.15,
    ou_sigma: float = 0.02,
    initial_price: float = 100.0,
    seed: int | np.random.Generator | None = None,
    dt: float = DT_DAILY,
    duration_days: float | None = None,
    total_steps: int | None = None,
) -> pd.DataFrame:
    """Generate a stochastic price series with controllable trend regimes.

    Combines piecewise-drift Geometric Brownian Motion (GBM) with an optional
    linear-time Ornstein-Uhlenbeck (AR(1)) mean-reverting component in log-price
    space. All rate/volatility inputs are specified in daily units and are
    rescaled continuously to the requested step size ``dt`` (in days).

    Args:
        regime_lengths: Relative duration (in days at ``dt=1.0``) of each trend
            regime (all >= 1).
        regime_drifts: Daily drift (mu) per regime:
            > 0 for upward trend, 0 for horizontal trend, < 0 for downward trend.
        volatility: Daily GBM diffusion volatility (sigma >= 0).
        ou_theta: Daily mean-reversion speed in [0, 1] for short-term swings
            (0 disables).
        ou_sigma: Daily shock volatility (>= 0) of the mean-reverting component.
        initial_price: Starting asset price (strictly positive).
        seed: Optional integer seed or NumPy Generator for reproducibility.
        dt: Time step size in days (e.g., ``1.0`` for daily, ``1 / 1440`` for
            1-minute resolution).
        duration_days: Optional total episode duration in days. When provided,
            ``round(duration_days / dt)`` steps are allocated proportionally across
            ``regime_lengths``. Mutually exclusive with ``total_steps``.
        total_steps: Optional exact number of generated steps, allocated
            proportionally across ``regime_lengths``. Mutually exclusive with
            ``duration_days``.

    Returns:
        DataFrame with ``'timestamp'`` and ``'close_eur'`` columns.
    """
    lengths_arr, drifts_arr, step_ns = _validate_gbm_params(
        regime_lengths=regime_lengths,
        regime_drifts=regime_drifts,
        volatility=volatility,
        ou_theta=ou_theta,
        ou_sigma=ou_sigma,
        initial_price=initial_price,
        dt=dt,
        duration_days=duration_days,
        total_steps=total_steps,
    )
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    if total_steps is not None:
        step_lengths = _allocate_regime_steps(lengths_arr, total_steps)
    elif duration_days is not None:
        target_steps = round(duration_days / dt)
        step_lengths = _allocate_regime_steps(lengths_arr, target_steps)
    elif dt == 1.0:
        step_lengths = lengths_arr
    else:
        target_steps = max(1, round(float(lengths_arr.sum()) / dt))
        step_lengths = _allocate_regime_steps(lengths_arr, target_steps)

    mu_t = np.repeat(drifts_arr, step_lengths)
    n_steps = int(mu_t.size)

    shocks = rng.standard_normal(n_steps)
    vol_step = volatility * math.sqrt(dt)
    log_returns = (mu_t - 0.5 * volatility**2) * dt + vol_step * shocks
    log_returns[0] = 0.0
    log_price_trend = np.cumsum(log_returns)

    if ou_theta > 0.0 and ou_sigma > 0.0:
        theta_step, sigma_ou_step = _rescale_ou_params(ou_theta, ou_sigma, dt)
        ou_shocks = rng.standard_normal(n_steps)
        ou_shocks[0] = 0.0
        scaled_shocks = (sigma_ou_step / theta_step) * ou_shocks
        ou_cycle = (
            pd.Series(scaled_shocks)
            .ewm(alpha=theta_step, adjust=False)
            .mean()
            .to_numpy(dtype=np.float64)
        )
    else:
        ou_cycle = np.zeros(n_steps, dtype=np.float64)

    prices = initial_price * np.exp(log_price_trend + ou_cycle)
    timestamps = pd.date_range(
        start="2023-01-01",
        periods=n_steps,
        freq=pd.Timedelta(nanoseconds=step_ns),
    )
    return pd.DataFrame({"timestamp": timestamps, "close_eur": prices})


def sample_gbm_scenario(
    scenarios: Sequence[str] | None = None,
    seed: int | np.random.Generator | None = None,
    dt: float = DT_DAILY,
    duration_days: float | None = None,
    total_steps: int | None = None,
) -> tuple[str, pd.DataFrame]:
    """Uniformly sample one preset market scenario and generate its GBM series.

    Args:
        scenarios: Optional sequence of scenario keys from ``GBM_SCENARIOS``.
            Defaults to all canonical scenarios.
        seed: Optional integer seed or NumPy Generator for reproducibility.
        dt: Time step size in days (defaults to ``1.0`` for daily steps).
        duration_days: Optional total episode duration in days.
        total_steps: Optional exact number of generated steps.

    Returns:
        Tuple ``(scenario_name, price_df)`` where ``price_df`` has columns
        ``'timestamp'`` and ``'close_eur'``.

    Raises:
        ValueError: If ``scenarios`` is empty or contains unknown scenario names.
    """
    if scenarios is None:
        scenario_names: tuple[str, ...] = tuple(GBM_SCENARIOS.keys())
    else:
        scenario_names = tuple(scenarios)
        if not scenario_names:
            raise ValueError("scenarios must be non-empty.")
        unknown = [name for name in scenario_names if name not in GBM_SCENARIOS]
        if unknown:
            raise ValueError(
                f"Unknown GBM scenario(s): {unknown}. "
                f"Valid options: {sorted(GBM_SCENARIOS)}."
            )

    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    chosen = scenario_names[int(rng.integers(0, len(scenario_names)))]
    price_df = generate_gbm_regimes(
        **GBM_SCENARIOS[chosen],
        seed=rng,
        dt=dt,
        duration_days=duration_days,
        total_steps=total_steps,
    )
    return chosen, price_df
