"""Unit tests for Section 6.3 training helpers in trader.learn."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecNormalize

from trader.learn import build_training_env, compute_eval_freq, linear_schedule
from trader.random_walk import GBM_SCENARIOS


def test_compute_eval_freq_scales_with_episodes_and_snaps_to_rollout() -> None:
    """Verify compute_eval_freq converts episode interval to rollout-aligned steps."""
    # Exact multiple: 4 episodes * 505,439 = 2,021,756 -> nearest 16,384 is 2,015,232
    assert compute_eval_freq(4, 505_439, 16_384) == 2_015_232
    # Never returns less than one full rollout
    assert compute_eval_freq(1, 294, 16_384) == 16_384
    with pytest.raises(ValueError, match="eval_every_n_episodes"):
        compute_eval_freq(0, 500, 16_384)
    with pytest.raises(ValueError, match="episode_length"):
        compute_eval_freq(1, 0, 16_384)
    with pytest.raises(ValueError, match="rollout_size"):
        compute_eval_freq(1, 500, 0)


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
    assert env.norm_obs is True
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


def test_build_training_env_forwards_gbm_kwargs(tmp_path: Path) -> None:
    """Verify build_training_env forwards gbm_kwargs (e.g. minute resolution)."""
    from trader.random_walk import DT_MINUTE, MINUTES_PER_DAY

    duration_days = 16.0
    env, episode_length = build_training_env(
        scenarios=("range_bound",),
        envs_per_scenario=1,
        log_dir=tmp_path,
        gamma=0.995,
        gbm_kwargs={"dt": DT_MINUTE, "duration_days": duration_days},
    )
    try:
        start_step = int(env.get_attr("start_step")[0])
        assert start_step == 14 * MINUTES_PER_DAY
        assert episode_length == int(duration_days * MINUTES_PER_DAY) - start_step - 1
    finally:
        env.close()
