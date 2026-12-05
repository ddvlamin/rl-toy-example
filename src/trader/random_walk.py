"""Stochastic Geometric Brownian Motion price generator with controllable trend regimes."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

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
) -> tuple[np.ndarray, np.ndarray]:
    """Validate regime configuration, volatility, and OU parameters."""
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
    return lengths_arr, drifts_arr


def generate_gbm_regimes(
    regime_lengths: Sequence[int] = (100, 80, 90, 85),
    regime_drifts: Sequence[float] = (0.003, 0.0, -0.0025, 0.002),
    volatility: float = 0.015,
    ou_theta: float = 0.15,
    ou_sigma: float = 0.02,
    initial_price: float = 100.0,
    seed: int | np.random.Generator | None = None,
) -> pd.DataFrame:
    """Generate a stochastic price series with controllable trend regimes.

    Combines piecewise-drift Geometric Brownian Motion (GBM) with an optional
    Ornstein-Uhlenbeck (AR(1)) mean-reverting component in log-price space.

    Args:
        regime_lengths: Number of daily steps in each trend regime (all >= 1).
        regime_drifts: Daily drift (mu) per regime:
            > 0 for upward trend, 0 for horizontal trend, < 0 for downward trend.
        volatility: Daily GBM diffusion volatility (sigma >= 0).
        ou_theta: Mean-reversion speed in [0, 1] for short-term swings (0 disables).
        ou_sigma: Volatility (>= 0) of the short-term mean-reverting component.
        initial_price: Starting asset price (strictly positive).
        seed: Optional integer seed or NumPy Generator for reproducibility.

    Returns:
        DataFrame with ``'timestamp'`` and ``'close_eur'`` columns of length
        ``sum(regime_lengths)``.
    """
    lengths_arr, drifts_arr = _validate_gbm_params(
        regime_lengths=regime_lengths,
        regime_drifts=regime_drifts,
        volatility=volatility,
        ou_theta=ou_theta,
        ou_sigma=ou_sigma,
        initial_price=initial_price,
    )
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    mu_t = np.repeat(drifts_arr, lengths_arr)
    total_steps = int(mu_t.size)

    shocks = rng.standard_normal(total_steps)
    log_returns = (mu_t - 0.5 * volatility**2) + volatility * shocks
    log_returns[0] = 0.0
    log_price_trend = np.cumsum(log_returns)

    if ou_theta > 0.0 and ou_sigma > 0.0:
        ou_shocks = rng.standard_normal(total_steps)
        ou_shocks[0] = 0.0
        phi = 1.0 - ou_theta
        idx = np.arange(total_steps)
        exponents = idx[:, np.newaxis] - idx[np.newaxis, :]
        mask = exponents >= 0
        decay = np.where(mask, np.power(phi, np.maximum(exponents, 0)), 0.0)
        ou_cycle = decay @ (ou_sigma * ou_shocks)
    else:
        ou_cycle = np.zeros(total_steps, dtype=np.float64)

    prices = initial_price * np.exp(log_price_trend + ou_cycle)
    timestamps = pd.date_range(start="2023-01-01", periods=total_steps, freq="D")
    return pd.DataFrame({"timestamp": timestamps, "close_eur": prices})


def sample_gbm_scenario(
    scenarios: Sequence[str] | None = None,
    seed: int | np.random.Generator | None = None,
) -> tuple[str, pd.DataFrame]:
    """Uniformly sample one preset market scenario and generate its GBM series.

    Args:
        scenarios: Optional sequence of scenario keys from ``GBM_SCENARIOS``.
            Defaults to all four canonical scenarios.
        seed: Optional integer seed or NumPy Generator for reproducibility.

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
    price_df = generate_gbm_regimes(**GBM_SCENARIOS[chosen], seed=rng)
    return chosen, price_df
