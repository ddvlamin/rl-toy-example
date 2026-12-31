"""Training entrypoint for the MaskablePPO cryptocurrency trading agent."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from trader.callbacks import (
    EntropyScheduleCallback,
    EpisodeSummaryCallback,
    ScenarioValidationCallback,
)
from trader.environment import (
    CryptoTraderEnv,
    success_vs_buy_and_hold,
)
from trader.mlflow_tracking import (
    MLflowOutputFormat,
    build_env_config,
    configure_mlflow,
    get_git_commit,
    is_mlflow_enabled,
    load_model_bundle,
    log_model_bundle,
)
from trader.random_walk import DT_MINUTE, GBM_SCENARIOS
from trader.rewards import reward_step_excess_log_return
from trader.visualize import (
    load_monitor_logs,
    plot_scenario_simulations,
    plot_stochastic_training,
    plot_validation_progress,
)

logger = logging.getLogger(__name__)

MODEL_SAVE_PATH: Path = Path("maskable_ppo_crypto_trader")
VEC_NORMALIZE_PATH: Path = Path("vec_normalize.pkl")


def linear_schedule(
    initial_value: float, final_value: float
) -> Callable[[float], float]:
    """Build a linear schedule from ``initial_value`` to ``final_value``.

    Args:
        initial_value: Value at the start of training (``progress_remaining == 1.0``).
        final_value: Value at the end of training (``progress_remaining == 0.0``).

    Returns:
        Callable accepting SB3 ``progress_remaining`` in ``[0.0, 1.0]``.
    """

    def schedule(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return schedule


def compute_eval_freq(
    eval_every_n_episodes: int,
    episode_length: int,
    rollout_size: int,
) -> int:
    """Convert an episode-based validation interval to rollout-aligned timesteps.

    Args:
        eval_every_n_episodes: Target number of episodes between validations (>= 1).
        episode_length: Number of environment steps per episode (>= 1).
        rollout_size: Timesteps per PPO rollout (``n_envs * n_steps``, >= 1).

    Returns:
        Validation interval in timesteps, snapped to a positive multiple of
        ``rollout_size``.

    Raises:
        ValueError: If any argument is < 1.
    """
    if eval_every_n_episodes < 1:
        raise ValueError(
            f"eval_every_n_episodes must be >= 1, got {eval_every_n_episodes}."
        )
    if episode_length < 1:
        raise ValueError(f"episode_length must be >= 1, got {episode_length}.")
    if rollout_size < 1:
        raise ValueError(f"rollout_size must be >= 1, got {rollout_size}.")
    raw_eval_freq = eval_every_n_episodes * episode_length
    return max(rollout_size, round(raw_eval_freq / rollout_size) * rollout_size)


def build_training_env(
    scenarios: tuple[str, ...],
    envs_per_scenario: int,
    log_dir: Path,
    gamma: float,
    *,
    gbm_kwargs: dict[str, Any] | None = None,
    decision_interval_steps: int = 1,
) -> tuple[VecNormalize, int]:
    """Create balanced multi-scenario parallel environments with reward normalization.

    Args:
        scenarios: Scenario keys from ``GBM_SCENARIOS`` to allocate workers across.
        envs_per_scenario: Number of parallel workers dedicated to each scenario.
        log_dir: Directory for per-worker ``Monitor`` CSV logs.
        gamma: Discount factor used by ``VecNormalize`` return variance tracking.
        gbm_kwargs: Optional keyword arguments forwarded to ``CryptoTraderEnv``
            for scenario generation (e.g. ``dt``, ``duration_days``).

    Returns:
        Tuple ``(vec_env, episode_length)``.
    """

    # Available reward_fn (trader.rewards): reward_realized_trade,
    # reward_step_excess_return, reward_step_excess_log_return,
    # reward_hybrid_terminal_excess, reward_baseline_delta, reward_vs_baseline_ratio
    # Available success_fn: success_vs_buy_and_hold, success_vs_gross_buy_and_hold,
    # success_vs_initial_balance
    def make_env(
        scenario_name: str, worker_idx: int
    ) -> Callable[[], Monitor[np.ndarray, int]]:
        def _init() -> Monitor[np.ndarray, int]:
            base_env = CryptoTraderEnv(
                initial_balance=1000.0,
                transaction_fee_percent=0.005,
                log_ret_window=10,
                zscore_window=60,
                target_profit=0.0,
                below_target_penalty=0.0,
                buy_above_last_sell_penalty=0.0,
                holding_penalty=0.0,
                gbm_kwargs=gbm_kwargs,
                gbm_scenarios=(scenario_name,),
                decision_interval_steps=decision_interval_steps,
                reward_fn=reward_step_excess_log_return,
                success_fn=success_vs_buy_and_hold,
            )
            monitor_path = str(log_dir / f"env_{worker_idx}_{scenario_name}")
            return Monitor(
                base_env, monitor_path, info_keywords=("is_success", "scenario")
            )

        return _init

    env_fns: list[Callable[[], Monitor[np.ndarray, int]]] = []
    worker_idx = 0
    for scenario_name in scenarios:
        for _ in range(envs_per_scenario):
            env_fns.append(make_env(scenario_name, worker_idx))
            worker_idx += 1

    raw_env = DummyVecEnv(env_fns)
    episode_length = int(raw_env.get_attr("episode_length")[0])
    vec_env = VecNormalize(raw_env, norm_obs=True, norm_reward=True, gamma=gamma)
    return vec_env, episode_length


def log_training_artifacts_to_mlflow(
    *,
    run_id: str,
    model_zip_path: Path,
    vec_normalize_path: Path | None,
    env_config: dict[str, Any],
    log_dir: Path,
    eval_seed: int = 1001,
) -> None:
    """Log the pyfunc model bundle, progress CSV, and diagnostic charts to MLflow.

    Args:
        run_id: Active MLflow run ID.
        model_zip_path: Path to the saved best ``MaskablePPO`` ``.zip`` file.
        vec_normalize_path: Optional path to the matching ``VecNormalize`` pickle.
        env_config: Environment and feature configuration dictionary.
        log_dir: Directory containing ``progress.csv`` and ``env_*.monitor.csv``.
        eval_seed: Seed used for deterministic simulation charts.
    """
    log_model_bundle(
        model_zip_path=model_zip_path,
        env_config=env_config,
        vec_normalize_path=vec_normalize_path,
    )

    progress_path = log_dir / "progress.csv"
    if progress_path.exists():
        mlflow.log_artifact(str(progress_path), artifact_path="logs")

    best_model, best_vec_norm, loaded_cfg = load_model_bundle(
        run_id=run_id, tracking_uri=mlflow.get_tracking_uri()
    )
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            charts_dir = Path(tmp_dir)

            monitors_df = load_monitor_logs(log_dir)
            if not monitors_df.empty and "scenario" in monitors_df.columns:
                stoch_fig = plot_stochastic_training(monitors_df)
                stoch_path = charts_dir / "stochastic_training.png"
                stoch_fig.savefig(stoch_path, dpi=150)
                mlflow.log_artifact(str(stoch_path), artifact_path="charts")

            if progress_path.exists():
                progress_df = pd.read_csv(progress_path)
                if (
                    not progress_df.empty
                    and "eval/cross_scenario_score" in progress_df.columns
                    and progress_df["eval/cross_scenario_score"].notna().any()
                ):
                    val_fig = plot_validation_progress(progress_df)
                    val_path = charts_dir / "validation_progress.png"
                    val_fig.savefig(val_path, dpi=150)
                    mlflow.log_artifact(str(val_path), artifact_path="charts")

            sim_fig = plot_scenario_simulations(
                best_model, best_vec_norm, loaded_cfg, seed=eval_seed
            )
            sim_path = charts_dir / "scenario_simulations.png"
            sim_fig.savefig(sim_path, dpi=150)
            mlflow.log_artifact(str(sim_path), artifact_path="charts")
    finally:
        if best_vec_norm is not None:
            best_vec_norm.close()


def main() -> None:
    """Train MaskablePPO on stationary price features and save artifacts."""
    logging.basicConfig(level=logging.INFO)
    log_dir = Path("logs/")
    os.makedirs(log_dir, exist_ok=True)

    mlflow_enabled = is_mlflow_enabled()
    if mlflow_enabled:
        uri, exp_name = configure_mlflow()
        logger.info("MLflow tracking enabled: uri=%s, experiment=%s", uri, exp_name)

    sb3_logger = configure(str(log_dir), ["stdout", "csv"])
    if mlflow_enabled:
        sb3_logger.output_formats.append(MLflowOutputFormat())

    scenarios = tuple(GBM_SCENARIOS.keys())
    envs_per_scenario = 2
    decision_interval_steps = 240  # 4-hour agent cadence on 1-minute simulated paths
    gamma = 0.994  # ~20-day half-life at 4-hour cadence (ADR-0001)
    gae_lambda = 0.95  # ~2.3-day GAE trace at 4-hour cadence
    initial_lr = 3e-4
    final_lr = 5e-6
    initial_ent_coef = 0.015
    final_ent_coef = 0.0005
    batch_size = 256
    n_epochs = 10
    eval_seed = 1001
    gbm_kwargs: dict[str, Any] = {"dt": DT_MINUTE, "duration_days": 365}
    logger.info(
        "Initializing %d balanced GBM environments (%d per scenario, "
        "decision_interval_steps=%d) across %s.",
        len(scenarios) * envs_per_scenario,
        envs_per_scenario,
        decision_interval_steps,
        list(scenarios),
    )
    env, episode_length = build_training_env(
        scenarios=scenarios,
        envs_per_scenario=envs_per_scenario,
        log_dir=log_dir,
        gamma=gamma,
        gbm_kwargs=gbm_kwargs,
        decision_interval_steps=decision_interval_steps,
    )

    policy_kwargs = {"net_arch": {"pi": [256, 128], "vf": [256, 128]}}
    n_steps = 2048
    rollout_size = len(scenarios) * envs_per_scenario * n_steps
    num_episodes_to_train = 8000
    eval_every_n_episodes = 100
    eval_n_episodes = 30
    total_timesteps_estimate = num_episodes_to_train * episode_length
    eval_freq = compute_eval_freq(
        eval_every_n_episodes=eval_every_n_episodes,
        episode_length=episode_length,
        rollout_size=rollout_size,
    )

    model = MaskablePPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        learning_rate=linear_schedule(initial_lr, final_lr),
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        ent_coef=initial_ent_coef,
    )
    model.set_logger(sb3_logger)

    episode_log_callback = EpisodeSummaryCallback(verbose=1)
    entropy_callback = EntropyScheduleCallback(
        initial_ent_coef=initial_ent_coef,
        final_ent_coef=final_ent_coef,
        total_timesteps=total_timesteps_estimate,
    )
    validation_callback = ScenarioValidationCallback(
        scenarios=scenarios,
        eval_freq=eval_freq,
        n_episodes=eval_n_episodes,
        eval_seed=eval_seed,
        best_model_path=MODEL_SAVE_PATH,
        best_vec_normalize_path=VEC_NORMALIZE_PATH,
        gbm_kwargs=gbm_kwargs,
        decision_interval_steps=decision_interval_steps,
        verbose=1,
    )
    callback_list = CallbackList(
        [episode_log_callback, entropy_callback, validation_callback]
    )

    feature_names = list(env.get_attr("feature_names")[0])
    obs_dim = int(model.observation_space.shape[0])
    git_commit = get_git_commit()
    env_config = build_env_config(
        dt=gbm_kwargs.get("dt"),
        decision_interval_steps=decision_interval_steps,
        log_ret_window=10,
        zscore_window=60,
        include_sunk_cost_features=False,
        transaction_fee_percent=0.005,
        initial_balance=1000.0,
        feature_names=feature_names,
        obs_dim=obs_dim,
        reward_fn=reward_step_excess_log_return,
        success_fn=success_vs_buy_and_hold,
        scenarios=scenarios,
        gbm_kwargs=gbm_kwargs,
        git_commit=git_commit,
    )

    run_ctx = mlflow.start_run() if mlflow_enabled else contextlib.nullcontext()
    with run_ctx as active_run:
        if mlflow_enabled:
            mlflow.log_params(
                {
                    "algorithm": "MaskablePPO",
                    "policy": "MlpPolicy",
                    "policy_kwargs": json.dumps(policy_kwargs),
                    "learning_rate_initial": initial_lr,
                    "learning_rate_final": final_lr,
                    "ent_coef_initial": initial_ent_coef,
                    "ent_coef_final": final_ent_coef,
                    "n_steps": n_steps,
                    "batch_size": batch_size,
                    "n_epochs": n_epochs,
                    "gamma": gamma,
                    "gae_lambda": gae_lambda,
                    "scenarios": ",".join(scenarios),
                    "envs_per_scenario": envs_per_scenario,
                    "decision_interval_steps": decision_interval_steps,
                    "episode_length": episode_length,
                    "num_episodes_to_train": num_episodes_to_train,
                    "total_timesteps_estimate": total_timesteps_estimate,
                    "eval_every_n_episodes": eval_every_n_episodes,
                    "eval_n_episodes": eval_n_episodes,
                    "eval_freq": eval_freq,
                    "eval_seed": eval_seed,
                    "gbm_kwargs": json.dumps(gbm_kwargs),
                    "initial_balance": env_config["initial_balance"],
                    "transaction_fee_percent": env_config["transaction_fee_percent"],
                    "log_ret_window": env_config["log_ret_window"],
                    "zscore_window": env_config["zscore_window"],
                    "include_sunk_cost_features": env_config[
                        "include_sunk_cost_features"
                    ],
                    "obs_dim": obs_dim,
                    "reward_fn": env_config["reward_fn"],
                    "success_fn": env_config["success_fn"],
                    "git_commit": git_commit,
                }
            )

        logger.info(
            "Training for %d episodes (%d timesteps).",
            num_episodes_to_train,
            total_timesteps_estimate,
        )
        model.learn(
            total_timesteps=total_timesteps_estimate,
            log_interval=1,
            callback=callback_list,
        )

        if validation_callback.eval_count == 0:
            model.save(str(MODEL_SAVE_PATH))
            env.save(str(VEC_NORMALIZE_PATH))

        if mlflow_enabled and active_run is not None:
            log_training_artifacts_to_mlflow(
                run_id=active_run.info.run_id,
                model_zip_path=MODEL_SAVE_PATH.with_suffix(".zip"),
                vec_normalize_path=VEC_NORMALIZE_PATH,
                env_config=env_config,
                log_dir=log_dir,
                eval_seed=eval_seed,
            )

    logger.info(
        "Training complete. Best cross-scenario score=%.4f saved to '%s.zip' and '%s'.",
        validation_callback.best_score,
        MODEL_SAVE_PATH,
        VEC_NORMALIZE_PATH,
    )


if __name__ == "__main__":
    main()
