"""Unit tests for ScenarioValidationCallback and EntropyScheduleCallback."""

from __future__ import annotations

from pathlib import Path

import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CallbackList

from trader.callbacks import EntropyScheduleCallback, ScenarioValidationCallback
from trader.config import EnvConfig, EvalConfig
from trader.learn import build_training_env
from trader.random_walk import GBM_SCENARIOS


def test_scenario_validation_and_entropy_schedule_callbacks(tmp_path: Path) -> None:
    """Verify periodic per-scenario checkpointing and linear entropy annealing."""
    scenarios = tuple(GBM_SCENARIOS.keys())
    env_config = EnvConfig(scenarios=scenarios)
    vec_env, _ = build_training_env(
        env_config=env_config,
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
        env_config=env_config,
        eval_freq=16,
        eval_config=EvalConfig(eval_n_episodes=2, eval_seed=1001),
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


def test_scenario_validation_callback_with_minute_gbm_kwargs(tmp_path: Path) -> None:
    """Verify ScenarioValidationCallback syncs gbm_kwargs with minute training envs."""
    from trader.random_walk import DT_MINUTE

    scenarios = ("range_bound",)
    gbm_kwargs = {"dt": DT_MINUTE, "duration_days": 200.05}
    env_config = EnvConfig(
        scenarios=scenarios,
        gbm_kwargs=gbm_kwargs,
        decision_interval_steps=15,
    )
    vec_env, _ = build_training_env(
        env_config=env_config,
        envs_per_scenario=1,
        log_dir=tmp_path,
        gamma=0.995,
    )
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        gamma=0.995,
        verbose=0,
        seed=7,
    )

    best_model_path = tmp_path / "best_minute_model"
    best_vec_path = tmp_path / "best_minute_vec_normalize.pkl"
    val_cb = ScenarioValidationCallback(
        env_config=env_config,
        eval_freq=8,
        eval_config=EvalConfig(eval_n_episodes=2, eval_seed=1001),
        best_model_path=best_model_path,
        best_vec_normalize_path=best_vec_path,
        verbose=0,
    )
    model.learn(total_timesteps=8, callback=val_cb)
    vec_env.close()

    assert val_cb.eval_count == 1
    assert val_cb.last_summary is not None
    assert list(val_cb.last_summary.index) == list(scenarios)
    assert best_model_path.with_suffix(".zip").exists()
    assert best_vec_path.exists()


def test_entropy_schedule_callback_respects_start_timesteps_on_resume(
    tmp_path: Path,
) -> None:
    """Verify EntropyScheduleCallback anneals over [start_timesteps, start+total] on resume."""
    vec_env, _ = build_training_env(
        env_config=EnvConfig(scenarios=("range_bound",)),
        envs_per_scenario=1,
        log_dir=tmp_path,
        gamma=0.995,
    )
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        n_steps=4,
        batch_size=4,
        n_epochs=1,
        gamma=0.995,
        ent_coef=0.015,
        verbose=0,
        seed=9,
    )
    model.learn(total_timesteps=16)
    assert model.num_timesteps == 16

    ent_cb = EntropyScheduleCallback(
        initial_ent_coef=0.0005,
        final_ent_coef=0.0001,
        total_timesteps=8,
        start_timesteps=16,
    )
    model.learn(total_timesteps=8, callback=ent_cb, reset_num_timesteps=False)
    assert model.num_timesteps == 24
    assert model.ent_coef == pytest.approx(0.0001, abs=1e-9)
    vec_env.close()
