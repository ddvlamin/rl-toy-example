"""Unit tests for headless-safe diagnostic charts in trader.visualize."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from matplotlib.figure import Figure
from sb3_contrib import MaskablePPO

from trader.config import EnvConfig
from trader.learn import build_training_env
from trader.mlflow_tracking import build_env_config
from trader.random_walk import GBM_SCENARIOS
from trader.visualize import (
    load_monitor_logs,
    plot_scenario_simulations,
    plot_stochastic_training,
    plot_validation_progress,
)


def test_load_monitor_logs_and_plot_stochastic_training(tmp_path: Path) -> None:
    """Verify loading monitor CSVs and rendering stochastic training figure."""
    csv_path = tmp_path / "env_0_range_bound.monitor.csv"
    csv_path.write_text(
        '#{"t_start": 0.0, "env_id": "None"}\n'
        "r,l,t,is_success,scenario\n"
        "0.05,100,1.0,True,range_bound\n"
        "0.12,100,2.0,True,range_bound\n"
        "-0.02,100,3.0,False,range_bound\n",
        encoding="utf-8",
    )

    monitors_df = load_monitor_logs(tmp_path)
    assert len(monitors_df) == 3
    assert set(monitors_df["scenario"]) == {"range_bound"}

    fig = plot_stochastic_training(monitors_df)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2

    out_png = tmp_path / "stochastic_training.png"
    fig.savefig(out_png, dpi=72)
    assert out_png.exists() and out_png.stat().st_size > 0

    with pytest.raises(ValueError, match="monitors_df"):
        plot_stochastic_training(pd.DataFrame())


def test_plot_validation_progress(tmp_path: Path) -> None:
    """Verify deterministic validation progress chart renders and saves cleanly."""
    progress_df = pd.DataFrame(
        {
            "time/total_timesteps": [100_000, 200_000],
            "eval/range_bound/excess_log_ret": [0.05, 0.12],
            "eval/range_bound/ge_bh_pct": [60.0, 85.0],
            "eval/steady_grind/excess_log_ret": [-0.02, 0.01],
            "eval/steady_grind/ge_bh_pct": [40.0, 55.0],
            "eval/cross_scenario_score": [0.015, 0.075],
        }
    )

    fig = plot_validation_progress(progress_df)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2

    out_png = tmp_path / "validation_progress.png"
    fig.savefig(out_png, dpi=72)
    assert out_png.exists() and out_png.stat().st_size > 0

    with pytest.raises(ValueError, match="eval/cross_scenario_score"):
        plot_validation_progress(pd.DataFrame({"time/total_timesteps": [100]}))


def test_plot_scenario_simulations(tmp_path: Path) -> None:
    """Verify multi-scenario deterministic simulation chart renders headlessly."""
    scenarios = ("range_bound", "steady_grind")
    vec_env, _ = build_training_env(
        env_config=EnvConfig(scenarios=scenarios),
        envs_per_scenario=1,
        log_dir=tmp_path / "logs",
        gamma=0.995,
    )
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        n_steps=4,
        batch_size=8,
        n_epochs=1,
        gamma=0.995,
        verbose=0,
        seed=5,
    )
    model.learn(total_timesteps=8)
    feature_names = list(vec_env.get_attr("feature_names")[0])
    obs_dim = int(model.observation_space.shape[0])
    vec_env.training = False
    vec_env.norm_reward = False

    env_config = build_env_config(
        dt=None,
        decision_interval_steps=1,
        log_ret_window=10,
        zscore_window=60,
        include_sunk_cost_features=False,
        transaction_fee_percent=0.005,
        initial_balance=1000.0,
        feature_names=feature_names,
        obs_dim=obs_dim,
        scenarios=scenarios,
        gbm_kwargs=None,
    )

    fig = plot_scenario_simulations(model, vec_env, env_config, seed=1001)
    vec_env.close()

    assert isinstance(fig, Figure)
    assert len(fig.axes) == len(scenarios)
    out_png = tmp_path / "scenario_simulations.png"
    fig.savefig(out_png, dpi=72)
    assert out_png.exists() and out_png.stat().st_size > 0
    assert set(scenarios).issubset(GBM_SCENARIOS.keys())
