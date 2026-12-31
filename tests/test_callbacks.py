"""Unit tests for ScenarioValidationCallback and EntropyScheduleCallback."""

from __future__ import annotations

from pathlib import Path

import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CallbackList

from trader.callbacks import EntropyScheduleCallback, ScenarioValidationCallback
from trader.learn import build_training_env
from trader.random_walk import GBM_SCENARIOS


def test_scenario_validation_and_entropy_schedule_callbacks(tmp_path: Path) -> None:
    """Verify periodic per-scenario checkpointing and linear entropy annealing."""
    scenarios = tuple(GBM_SCENARIOS.keys())
    vec_env, _ = build_training_env(
        scenarios=scenarios,
        envs_per_scenario=1,
        log_dir=tmp_path,
        gamma=0.995,
    )
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        n_steps=4,
        batch_size=8,
        n_epochs=1,
        gamma=0.995,
        ent_coef=0.025,
        verbose=0,
        seed=7,
    )

    best_model_path = tmp_path / "best_model"
    best_vec_path = tmp_path / "best_vec_normalize.pkl"
    val_cb = ScenarioValidationCallback(
        scenarios=scenarios,
        eval_freq=16,
        n_episodes=2,
        eval_seed=1001,
        best_model_path=best_model_path,
        best_vec_normalize_path=best_vec_path,
        verbose=0,
    )
    ent_cb = EntropyScheduleCallback(
        initial_ent_coef=0.025,
        final_ent_coef=0.005,
        total_timesteps=32,
    )
    model.learn(total_timesteps=32, callback=CallbackList([ent_cb, val_cb]))

    assert val_cb.eval_count >= 1
    assert val_cb.last_summary is not None
    assert list(val_cb.last_summary.index) == list(scenarios)
    assert best_model_path.with_suffix(".zip").exists()
    assert best_vec_path.exists()
    assert model.ent_coef == pytest.approx(0.005, abs=1e-6)
    vec_env.close()
