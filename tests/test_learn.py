"""Unit tests for Section 6.3 training helpers in trader.learn."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecNormalize

from trader.learn import build_training_env, linear_schedule
from trader.random_walk import GBM_SCENARIOS


def test_linear_schedule_interpolates_endpoints() -> None:
    """Verify linear_schedule decays from initial_value at 1.0 to final_value at 0.0."""
    schedule = linear_schedule(3e-4, 3e-5)
    assert schedule(1.0) == pytest.approx(3e-4, abs=1e-12)
    assert schedule(0.5) == pytest.approx(1.65e-4, abs=1e-12)
    assert schedule(0.0) == pytest.approx(3e-5, abs=1e-12)


def test_build_training_env_balances_scenarios_and_trains(tmp_path: Path) -> None:
    """Verify balanced 8-env VecNormalize setup and MaskablePPO rollout compatibility."""
    scenarios = tuple(GBM_SCENARIOS.keys())
    env, episode_length = build_training_env(
        scenarios=scenarios,
        envs_per_scenario=2,
        log_dir=tmp_path,
        gamma=0.995,
    )
    assert isinstance(env, VecNormalize)
    assert env.num_envs == 2 * len(scenarios)
    assert env.norm_obs is False
    assert env.norm_reward is True
    assert env.gamma == pytest.approx(0.995)
    assert episode_length > 0

    assigned_scenarios = env.get_attr("gbm_scenarios")
    counts = Counter(assigned_scenarios)
    for scenario in scenarios:
        assert counts[(scenario,)] == 2

    model = MaskablePPO(
        "MlpPolicy",
        env,
        learning_rate=linear_schedule(3e-4, 3e-5),
        n_steps=4,
        batch_size=16,
        n_epochs=2,
        gamma=0.995,
        gae_lambda=0.95,
        ent_coef=0.01,
        verbose=0,
    )
    model.learn(total_timesteps=32)
    env.close()
