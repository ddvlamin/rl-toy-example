"""Unit tests for batched multi-scenario evaluation with VecNormalize support."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from trader.config import EnvConfig
from trader.evaluation import evaluate_scenarios_batch, summarize_evaluation_results
from trader.learn import build_training_env
from trader.random_walk import GBM_SCENARIOS


def test_evaluate_scenarios_batch_with_vec_normalize(tmp_path: Path) -> None:
    """Verify batched multi-scenario evaluation applies VecNormalize stats cleanly."""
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
        verbose=0,
        seed=7,
    )
    model.learn(total_timesteps=16)

    stats_path = tmp_path / "vec_normalize.pkl"
    vec_env.save(str(stats_path))
    vec_env.close()

    results_df = evaluate_scenarios_batch(
        policy=model,
        env_config=env_config,
        n_episodes=3,
        seed=42,
        vec_normalize=vec_env,
    )
    assert len(results_df) == 3 * len(scenarios)
    expected_cols = {
        "scenario",
        "episode",
        "model_final_value",
        "buy_and_hold_final_value",
        "excess_log_return",
        "trades",
        "in_position_frac",
    }
    assert expected_cols.issubset(results_df.columns)
    assert np.all(np.isfinite(results_df["model_final_value"].to_numpy()))
    assert np.all(results_df["trades"].to_numpy() >= 0)

    summary_df = summarize_evaluation_results(results_df, initial_balance=1000.0)
    assert list(summary_df.index) == list(scenarios)
    assert "Model >= Buy & Hold (%)" in summary_df.columns
    assert "Mean Excess Log-Ret" in summary_df.columns
    assert "Model >= Start & B&H (%)" in summary_df.columns
    assert "Avg Trades" in summary_df.columns

    # Verify loading from saved VecNormalize file produces identical deterministic output
    results_from_file = evaluate_scenarios_batch(
        policy=model,
        env_config=env_config,
        n_episodes=3,
        seed=42,
        vec_normalize_path=stats_path,
    )
    np.testing.assert_allclose(
        results_df["model_final_value"].to_numpy(),
        results_from_file["model_final_value"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_evaluate_scenarios_batch_with_minute_gbm_kwargs(tmp_path: Path) -> None:
    """Verify batched evaluation matches 50-dim minute-resolution training envs."""
    from trader.random_walk import DT_MINUTE

    scenarios = ("range_bound",)
    gbm_kwargs = {"dt": DT_MINUTE, "duration_days": 200.05}
    train_env_config = EnvConfig(scenarios=scenarios, gbm_kwargs=gbm_kwargs)
    vec_env, _ = build_training_env(
        env_config=train_env_config,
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
    model.learn(total_timesteps=8)

    eval_env_config = EnvConfig(
        scenarios=scenarios,
        gbm_kwargs=gbm_kwargs,
        decision_interval_steps=15,
    )
    results_df = evaluate_scenarios_batch(
        policy=model,
        env_config=eval_env_config,
        n_episodes=2,
        seed=42,
        vec_normalize=vec_env,
    )
    vec_env.close()

    assert len(results_df) == 2
    assert np.all(np.isfinite(results_df["model_final_value"].to_numpy()))

    # Verify chunked eval_batch_size=1 matches unchunked eval_batch_size=2 bit-for-bit
    results_chunked = evaluate_scenarios_batch(
        policy=model,
        env_config=eval_env_config,
        n_episodes=2,
        seed=42,
        eval_batch_size=1,
        vec_normalize=vec_env,
    )
    results_unchunked = evaluate_scenarios_batch(
        policy=model,
        env_config=eval_env_config,
        n_episodes=2,
        seed=42,
        eval_batch_size=2,
        vec_normalize=vec_env,
    )
    np.testing.assert_allclose(
        results_chunked["model_final_value"].to_numpy(),
        results_unchunked["model_final_value"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    assert list(results_chunked["episode"]) == [0, 1]
