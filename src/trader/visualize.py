"""Headless-safe diagnostic visualization functions for training and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecNormalize

from trader.environment import Actions
from trader.mlflow_tracking import build_inference_env
from trader.random_walk import GBM_SCENARIOS, generate_gbm_regimes


def load_monitor_logs(log_dir: str | Path) -> pd.DataFrame:
    """Load and concatenate all per-worker ``env_*.monitor.csv`` files.

    Args:
        log_dir: Directory containing SB3 ``Monitor`` CSV files.

    Returns:
        Combined DataFrame with ``worker_episode`` and ``worker`` columns, or an
        empty DataFrame if no monitor files exist.
    """
    log_path = Path(log_dir)
    monitor_files = sorted(log_path.glob("env_*.monitor.csv"))
    if not monitor_files:
        return pd.DataFrame()

    per_worker: list[pd.DataFrame] = []
    for path in monitor_files:
        mdf = pd.read_csv(path, skiprows=1)
        if mdf.empty:
            continue
        mdf["worker_episode"] = mdf.index
        mdf["worker"] = path.name
        per_worker.append(mdf)
    if not per_worker:
        return pd.DataFrame()
    return pd.concat(per_worker, ignore_index=True)


def plot_stochastic_training(monitors_df: pd.DataFrame) -> Figure:
    """Plot per-scenario rolling mean excess log-return and success rate.

    Args:
        monitors_df: Concatenated monitor DataFrame from ``load_monitor_logs``
            containing ``scenario``, ``worker_episode``, ``r``, and ``is_success``.

    Returns:
        Headless-safe Matplotlib ``Figure`` with two stacked subplots.

    Raises:
        ValueError: If ``monitors_df`` is empty or missing required columns.
    """
    required_cols = {"scenario", "worker_episode", "r", "is_success"}
    if monitors_df.empty or not required_cols.issubset(monitors_df.columns):
        raise ValueError(
            "monitors_df must be non-empty and contain columns "
            f"{sorted(required_cols)}."
        )

    max_eps = int(monitors_df.groupby("scenario")["worker_episode"].nunique().max())
    roll_w = max(1, min(50, max_eps))

    fig = Figure(figsize=(12, 10))
    FigureCanvasAgg(fig)
    ax1, ax2 = fig.subplots(2, 1, sharex=True)

    for scen, grp in monitors_df.groupby("scenario", sort=False):
        by_ep = grp.groupby("worker_episode")[["r", "is_success"]].mean().sort_index()
        marker = "o" if len(by_ep) <= 20 else None
        ax1.plot(
            by_ep.index,
            by_ep["r"].rolling(roll_w, min_periods=1).mean(),
            linewidth=2,
            marker=marker,
            label=str(scen),
        )
        ax2.plot(
            by_ep.index,
            by_ep["is_success"].astype(float).rolling(roll_w, min_periods=1).mean(),
            linewidth=2,
            marker=marker,
            label=str(scen),
        )

    ax1.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax1.set_title(
        f"Stochastic Training: Per-Scenario Rolling Mean Excess Log-Return ({roll_w} ep)",
        fontsize=14,
    )
    ax1.set_ylabel("Episode Excess Log-Return")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    ax2.set_title(
        "Stochastic Training: Per-Scenario Success Rate "
        f"Model >= Buy & Hold ({roll_w} ep rolling)",
        fontsize=14,
    )
    ax2.set_xlabel("Worker Episode")
    ax2.set_ylabel("Success Rate")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_validation_progress(progress_df: pd.DataFrame) -> Figure:
    """Plot deterministic validation excess log-return and Buy & Hold win rate.

    Args:
        progress_df: SB3 ``progress.csv`` DataFrame containing
            ``time/total_timesteps``, ``eval/cross_scenario_score``, and
            per-scenario ``eval/<scenario>/excess_log_ret`` and ``ge_bh_pct`` columns.

    Returns:
        Headless-safe Matplotlib ``Figure`` with two stacked subplots.

    Raises:
        ValueError: If no validation checkpoints are present in ``progress_df``.
    """
    if progress_df.empty or "eval/cross_scenario_score" not in progress_df.columns:
        raise ValueError(
            "progress_df must contain 'eval/cross_scenario_score' checkpoints."
        )

    eval_df = progress_df.dropna(subset=["eval/cross_scenario_score"]).copy()
    if eval_df.empty:
        raise ValueError("No non-null validation checkpoints found in progress_df.")

    timesteps_m = eval_df["time/total_timesteps"] / 1e6
    scen_names = sorted(
        {
            col.split("/")[1]
            for col in eval_df.columns
            if col.startswith("eval/") and col.endswith("/excess_log_ret")
        }
    )

    fig = Figure(figsize=(12, 10))
    FigureCanvasAgg(fig)
    ax1, ax2 = fig.subplots(2, 1, sharex=True)

    for scen in scen_names:
        ax1.plot(
            timesteps_m,
            eval_df[f"eval/{scen}/excess_log_ret"],
            marker="o",
            linewidth=2,
            label=scen,
        )
        ge_bh_col = f"eval/{scen}/ge_bh_pct"
        if ge_bh_col in eval_df.columns:
            ax2.plot(
                timesteps_m,
                eval_df[ge_bh_col],
                marker="o",
                linewidth=2,
                label=scen,
            )

    ax1.plot(
        timesteps_m,
        eval_df["eval/cross_scenario_score"],
        color="black",
        linestyle="--",
        linewidth=2,
        label="cross_scenario_score",
    )
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1)
    ax1.set_title(
        "Deterministic Validation: Mean Excess Log-Return per Scenario", fontsize=14
    )
    ax1.set_ylabel("Mean Excess Log-Return")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    ax2.set_title(
        "Deterministic Validation: Model >= Buy & Hold (%) per Scenario", fontsize=14
    )
    ax2.set_xlabel("Training Timesteps (Millions)")
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_ylim(-5, 105)
    ax2.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_scenario_simulations(
    model: MaskablePPO,
    vec_norm: VecNormalize | None,
    env_config: dict[str, Any],
    seed: int = 1001,
) -> Figure:
    """Plot deterministic episode simulations across configured GBM scenarios.

    Args:
        model: Trained ``MaskablePPO`` policy.
        vec_norm: Optional frozen ``VecNormalize`` wrapper for observation scaling.
        env_config: Environment and feature configuration dictionary.
        seed: Random seed for reproducible per-scenario GBM trajectory generation.

    Returns:
        Headless-safe Matplotlib ``Figure`` with one panel per scenario.
    """
    scenario_names = list(env_config.get("scenarios") or GBM_SCENARIOS.keys())
    if not scenario_names:
        raise ValueError("env_config must specify at least one scenario.")

    extra_gbm_kwargs = dict(env_config.get("gbm_kwargs") or {})
    dt_val = env_config.get("dt", extra_gbm_kwargs.get("dt"))
    use_minute = dt_val is not None and float(dt_val) < 1.0
    x_label = "Step (Minute)" if use_minute else "Step (Day)"

    fig = Figure(figsize=(15, max(5.5 * len(scenario_names), 6.0)))
    FigureCanvasAgg(fig)
    axes_raw = fig.subplots(len(scenario_names), 1)
    axes = [axes_raw] if len(scenario_names) == 1 else list(axes_raw)

    rng = np.random.default_rng(seed)

    for ax, scenario_name in zip(axes, scenario_names, strict=True):
        scenario_params = {**GBM_SCENARIOS[scenario_name], **extra_gbm_kwargs}
        prices = generate_gbm_regimes(**scenario_params, seed=rng)[
            "close_eur"
        ].to_numpy(dtype=np.float64)
        env = build_inference_env(prices, env_config)
        obs, info = env.reset()
        terminated = False
        truncated = False
        observed_steps: list[int] = []
        observed_prices: list[float] = []
        trades: list[dict[str, Any]] = []

        while not (terminated or truncated):
            t = env.current_step
            p = float(env.crypto_prices[t])
            observed_steps.append(t)
            observed_prices.append(p)

            masks = env.action_masks()
            if vec_norm is not None and vec_norm.norm_obs:
                model_obs = vec_norm.normalize_obs(obs)
            else:
                model_obs = obs
            action, _ = model.predict(model_obs, deterministic=True, action_masks=masks)
            act = Actions(int(action))
            prev_holdings = env.crypto_holdings
            obs, _, terminated, truncated, info = env.step(int(action))

            if act in (Actions.Buy, Actions.Sell):
                new_portfolio_value = env.balance + env.crypto_holdings * p
                shares = env.crypto_holdings if act == Actions.Buy else prev_holdings
                trades.append(
                    {
                        "step": t,
                        "price": p,
                        "action": act,
                        "shares": shares,
                        "portfolio_value": new_portfolio_value,
                    }
                )

        observed_steps.append(env.current_step)
        observed_prices.append(float(env.crypto_prices[env.current_step]))

        ax.plot(
            observed_steps,
            observed_prices,
            color="steelblue",
            linewidth=1.5 if use_minute else 2.0,
            label="Observed Price (close_eur)",
        )

        buy_trades = [tr for tr in trades if tr["action"] == Actions.Buy]
        sell_trades = [tr for tr in trades if tr["action"] == Actions.Sell]
        if buy_trades:
            ax.scatter(
                [tr["step"] for tr in buy_trades],
                [tr["price"] for tr in buy_trades],
                marker="^",
                color="green",
                s=60 if use_minute else 80,
                zorder=5,
                label="Buy",
            )
        if sell_trades:
            ax.scatter(
                [tr["step"] for tr in sell_trades],
                [tr["price"] for tr in sell_trades],
                marker="v",
                color="crimson",
                s=60 if use_minute else 80,
                zorder=5,
                label="Sell",
            )

        if len(trades) <= 25:
            for tr in trades:
                is_buy = tr["action"] == Actions.Buy
                label_text = (
                    f"{tr['action'].name} ({tr['shares']:.2f})\n"
                    f"€{tr['portfolio_value']:.2f}"
                )
                ax.annotate(
                    label_text,
                    xy=(tr["step"], tr["price"]),
                    xytext=(0, -36 if is_buy else 24),
                    textcoords="offset points",
                    ha="center",
                    va="top" if is_buy else "bottom",
                    fontsize=8.5,
                    fontweight="bold",
                    color="darkgreen" if is_buy else "darkred",
                    arrowprops={
                        "arrowstyle": "->",
                        "color": "green" if is_buy else "crimson",
                        "lw": 1.5,
                    },
                )

        final_value = float(info.get("portfolio_value", env._get_assets_value()))
        baseline_value = float(
            info.get("baseline_value", env.get_baseline_value(include_fee=True))
        )
        ax.annotate(
            f"Buy & Hold\n€{baseline_value:.2f}",
            xy=(observed_steps[-1], observed_prices[-1]),
            xytext=(-45, 28),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="navy",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "aliceblue",
                "edgecolor": "navy",
                "alpha": 0.85,
            },
            arrowprops={"arrowstyle": "->", "color": "navy", "lw": 1.5},
        )
        ax.set_title(
            f"Scenario: {scenario_name} | Final Portfolio: €{final_value:.2f} | "
            f"Buy & Hold: €{baseline_value:.2f} | Trades: {len(trades)}",
            fontsize=13,
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel("Price (EUR)")
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig
