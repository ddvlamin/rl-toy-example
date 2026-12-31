"""Training entrypoint for the MaskablePPO cryptocurrency trading agent."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import tempfile
from collections.abc import Callable, Sequence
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
    SuccessFn,
    success_vs_buy_and_hold,
)
from trader.mlflow_tracking import (
    REWARD_FN_REGISTRY,
    SUCCESS_FN_REGISTRY,
    MLflowOutputFormat,
    build_env_config,
    configure_mlflow,
    download_model_bundle_artifacts,
    get_git_commit,
    get_run_resume_schedule_state,
    is_mlflow_enabled,
    load_model_bundle,
    log_model_bundle,
)
from trader.random_walk import DT_MINUTE, GBM_SCENARIOS
from trader.rewards import RewardFn, reward_step_excess_log_return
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
    initial_value: float,
    final_value: float,
    *,
    initial_progress_remaining: float = 1.0,
) -> Callable[[float], float]:
    """Build a linear schedule from ``initial_value`` to ``final_value``.

    Args:
        initial_value: Value at the start of the run
            (``progress_remaining == initial_progress_remaining``).
        final_value: Value at the end of the run (``progress_remaining == 0.0``).
        initial_progress_remaining: SB3 ``progress_remaining`` value on the first
            step of the run (``1.0`` for fresh runs, or
            ``new_timesteps / (start_timesteps + new_timesteps)`` when resuming
            with ``reset_num_timesteps=False``).

    Returns:
        Callable accepting SB3 ``progress_remaining`` in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``initial_progress_remaining`` is not in ``(0.0, 1.0]``.
    """
    if not (0.0 < initial_progress_remaining <= 1.0):
        raise ValueError(
            "initial_progress_remaining must be in (0.0, 1.0], "
            f"got {initial_progress_remaining}."
        )

    def schedule(progress_remaining: float) -> float:
        scaled_progress = min(
            max(progress_remaining / initial_progress_remaining, 0.0), 1.0
        )
        return final_value + scaled_progress * (initial_value - final_value)

    return schedule


def compute_resume_initial_progress_remaining(
    start_timesteps: int, new_timesteps: int
) -> float:
    """Compute SB3's initial ``progress_remaining`` (``P0``) for a resumed run.

    Args:
        start_timesteps: Existing ``model.num_timesteps`` before calling ``learn()``.
        new_timesteps: Additional timesteps to train in this run (>= 1).

    Returns:
        Value in ``(0.0, 1.0]`` equal to ``new_timesteps / (start_timesteps + new_timesteps)``.
    """
    if new_timesteps < 1:
        raise ValueError(f"new_timesteps must be >= 1, got {new_timesteps}.")
    if start_timesteps <= 0:
        return 1.0
    return float(new_timesteps) / float(start_timesteps + new_timesteps)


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
    initial_balance: float = 1000.0,
    transaction_fee_percent: float = 0.005,
    log_ret_window: int = 10,
    zscore_window: int = 60,
    include_sunk_cost_features: bool = False,
    reward_fn: RewardFn = reward_step_excess_log_return,
    success_fn: SuccessFn = success_vs_buy_and_hold,
    vec_normalize_path: str | Path | None = None,
) -> tuple[VecNormalize, int]:
    """Create balanced multi-scenario parallel environments with reward normalization.

    Args:
        scenarios: Scenario keys from ``GBM_SCENARIOS`` to allocate workers across.
        envs_per_scenario: Number of parallel workers dedicated to each scenario.
        log_dir: Directory for per-worker ``Monitor`` CSV logs.
        gamma: Discount factor used by ``VecNormalize`` return variance tracking.
        gbm_kwargs: Optional keyword arguments forwarded to ``CryptoTraderEnv``
            for scenario generation (e.g. ``dt``, ``duration_days``).
        decision_interval_steps: Underlying ticks advanced per agent decision.
        initial_balance: Episode starting fiat balance.
        transaction_fee_percent: Proportional per-side trading fee.
        log_ret_window: Lookback horizon ``k`` for rolling normalized log returns.
        zscore_window: Trailing estimation window ``W`` for feature scaling.
        include_sunk_cost_features: Whether sunk-cost features are included.
        reward_fn: Callable computing scalar step reward.
        success_fn: Callable evaluating ``info["is_success"]``.
        vec_normalize_path: Optional path to a saved ``VecNormalize`` pickle to
            restore in training mode (``training=True``, ``norm_reward=True``).

    Returns:
        Tuple ``(vec_env, episode_length)``.

    Raises:
        FileNotFoundError: If ``vec_normalize_path`` is set but does not exist.
        ValueError: If restored ``VecNormalize`` observation shape mismatches.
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
                initial_balance=initial_balance,
                transaction_fee_percent=transaction_fee_percent,
                log_ret_window=log_ret_window,
                zscore_window=zscore_window,
                target_profit=0.0,
                below_target_penalty=0.0,
                buy_above_last_sell_penalty=0.0,
                holding_penalty=0.0,
                gbm_kwargs=gbm_kwargs,
                gbm_scenarios=(scenario_name,),
                decision_interval_steps=decision_interval_steps,
                reward_fn=reward_fn,
                success_fn=success_fn,
                include_sunk_cost_features=include_sunk_cost_features,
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

    if vec_normalize_path is not None:
        stats_path = Path(vec_normalize_path)
        if not stats_path.exists():
            raw_env.close()
            raise FileNotFoundError(
                f"VecNormalize statistics file not found: {stats_path}"
            )
        try:
            vec_env = VecNormalize.load(str(stats_path), raw_env)
        except AssertionError as exc:
            raw_env.close()
            raise ValueError(
                f"Observation dimension mismatch restoring VecNormalize: {exc}"
            ) from exc
        except Exception:
            raw_env.close()
            raise
        if vec_env.observation_space.shape != raw_env.observation_space.shape:
            expected_shape = vec_env.observation_space.shape
            actual_shape = raw_env.observation_space.shape
            vec_env.close()
            raise ValueError(
                f"Observation shape mismatch: restored VecNormalize expects "
                f"{expected_shape}, but environment produces {actual_shape}."
            )
        vec_env.training = True
        vec_env.norm_reward = True
        vec_env.gamma = gamma
    else:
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


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the training entrypoint."""
    parser = argparse.ArgumentParser(
        description="Train or resume a MaskablePPO cryptocurrency trading agent."
    )
    parser.add_argument(
        "--resume-run-id",
        type=str,
        default=None,
        help="MLflow run ID to resume policy weights, VecNormalize stats, and env config from.",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="Optional MLflow tracking URI override.",
    )
    parser.add_argument(
        "--reset-num-timesteps",
        action="store_true",
        help=(
            "Reset SB3 timestep counter to 0 when resuming so LR and entropy "
            "schedules start fresh."
        ),
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def prepare_resumed_training(
    *,
    resume_run_id: str,
    tracking_uri: str | None,
    envs_per_scenario: int,
    log_dir: Path,
    gamma: float,
    learning_rate: Callable[[float], float] | float,
    dst_dir: Path,
) -> tuple[MaskablePPO, VecNormalize, int, dict[str, Any]]:
    """Restore policy, training-mode VecNormalize, and env config from an MLflow run.

    Args:
        resume_run_id: MLflow run ID containing the logged ``model/`` bundle.
        tracking_uri: Optional MLflow tracking URI override.
        envs_per_scenario: Parallel worker count per scenario for the training env.
        log_dir: Directory for per-worker ``Monitor`` CSV logs.
        gamma: Discount factor applied to the restored ``VecNormalize`` wrapper.
        learning_rate: Learning-rate float or schedule applied to the resumed policy.
        dst_dir: Local scratch directory for downloaded MLflow artifacts.

    Returns:
        Tuple ``(model, vec_env, episode_length, env_config)``.

    Raises:
        FileNotFoundError: If required artifacts are missing from the MLflow run.
        ValueError: If observation dimensions do not match between env and policy.
    """
    model_zip_path, vec_norm_path, env_config = download_model_bundle_artifacts(
        run_id=resume_run_id,
        dst_dir=dst_dir,
        tracking_uri=tracking_uri,
    )

    scenarios = tuple(env_config.get("scenarios") or GBM_SCENARIOS.keys())
    gbm_kwargs = env_config.get("gbm_kwargs")
    if gbm_kwargs is None and env_config.get("dt") is not None:
        gbm_kwargs = {"dt": float(env_config["dt"])}
    decision_interval_steps = int(env_config.get("decision_interval_steps", 1))
    initial_balance = float(env_config.get("initial_balance", 1000.0))
    transaction_fee_percent = float(env_config.get("transaction_fee_percent", 0.005))
    log_ret_window = int(env_config.get("log_ret_window", 10))
    zscore_window = int(env_config.get("zscore_window", 60))
    include_sunk_cost_features = bool(
        env_config.get("include_sunk_cost_features", False)
    )
    reward_key = str(env_config.get("reward_fn", "reward_step_excess_log_return"))
    success_key = str(env_config.get("success_fn", "success_vs_buy_and_hold"))
    reward_fn = REWARD_FN_REGISTRY.get(reward_key, reward_step_excess_log_return)
    success_fn = SUCCESS_FN_REGISTRY.get(success_key, success_vs_buy_and_hold)

    vec_env, episode_length = build_training_env(
        scenarios=scenarios,
        envs_per_scenario=envs_per_scenario,
        log_dir=log_dir,
        gamma=gamma,
        gbm_kwargs=gbm_kwargs,
        decision_interval_steps=decision_interval_steps,
        initial_balance=initial_balance,
        transaction_fee_percent=transaction_fee_percent,
        log_ret_window=log_ret_window,
        zscore_window=zscore_window,
        include_sunk_cost_features=include_sunk_cost_features,
        reward_fn=reward_fn,
        success_fn=success_fn,
        vec_normalize_path=vec_norm_path,
    )

    actual_obs_dim = int(vec_env.observation_space.shape[0])
    expected_obs_dim = env_config.get("obs_dim")
    if expected_obs_dim is not None and int(expected_obs_dim) != actual_obs_dim:
        vec_env.close()
        raise ValueError(
            f"Observation dimension mismatch for resumed run {resume_run_id}: "
            f"env_config expects {int(expected_obs_dim)}, but rebuilt environment "
            f"produces {actual_obs_dim}."
        )

    try:
        model = MaskablePPO.load(
            str(model_zip_path),
            env=vec_env,
            custom_objects={"learning_rate": learning_rate},
        )
    except Exception:
        vec_env.close()
        raise

    if model.observation_space.shape != vec_env.observation_space.shape:
        model_shape = model.observation_space.shape
        env_shape = vec_env.observation_space.shape
        vec_env.close()
        raise ValueError(
            f"Policy observation shape {model_shape} does not match "
            f"environment observation shape {env_shape}."
        )

    return model, vec_env, episode_length, env_config


def main(argv: Sequence[str] | None = None) -> None:
    """Train MaskablePPO on stationary price features and save artifacts."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    log_dir = Path("logs/")
    os.makedirs(log_dir, exist_ok=True)

    mlflow_enabled = is_mlflow_enabled()
    if mlflow_enabled:
        uri, exp_name = configure_mlflow(tracking_uri=args.tracking_uri)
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
    n_steps = 2048
    eval_seed = 1001
    initial_balance = 1000.0
    transaction_fee_percent = 0.005
    log_ret_window = 10
    zscore_window = 60
    include_sunk_cost_features = False
    reward_fn: RewardFn = reward_step_excess_log_return
    success_fn: SuccessFn = success_vs_buy_and_hold
    gbm_kwargs: dict[str, Any] | None = {"dt": DT_MINUTE, "duration_days": 365}
    policy_kwargs = {"net_arch": {"pi": [256, 128], "vf": [256, 128]}}
    lr_schedule = linear_schedule(initial_lr, final_lr)

    if args.resume_run_id is not None:
        logger.info("Resuming training from MLflow run_id=%s.", args.resume_run_id)
        with tempfile.TemporaryDirectory() as resume_tmp:
            model, env, episode_length, resumed_cfg = prepare_resumed_training(
                resume_run_id=args.resume_run_id,
                tracking_uri=args.tracking_uri,
                envs_per_scenario=envs_per_scenario,
                log_dir=log_dir,
                gamma=gamma,
                learning_rate=lr_schedule,
                dst_dir=Path(resume_tmp),
            )
        scenarios = tuple(resumed_cfg.get("scenarios") or scenarios)
        gbm_kwargs = resumed_cfg.get("gbm_kwargs")
        decision_interval_steps = int(
            resumed_cfg.get("decision_interval_steps", decision_interval_steps)
        )
        initial_balance = float(resumed_cfg.get("initial_balance", initial_balance))
        transaction_fee_percent = float(
            resumed_cfg.get("transaction_fee_percent", transaction_fee_percent)
        )
        log_ret_window = int(resumed_cfg.get("log_ret_window", log_ret_window))
        zscore_window = int(resumed_cfg.get("zscore_window", zscore_window))
        include_sunk_cost_features = bool(
            resumed_cfg.get("include_sunk_cost_features", include_sunk_cost_features)
        )
        reward_fn = REWARD_FN_REGISTRY.get(
            str(resumed_cfg.get("reward_fn", "reward_step_excess_log_return")),
            reward_step_excess_log_return,
        )
        success_fn = SUCCESS_FN_REGISTRY.get(
            str(resumed_cfg.get("success_fn", "success_vs_buy_and_hold")),
            success_vs_buy_and_hold,
        )
        n_steps = int(model.n_steps)
        batch_size = int(model.batch_size)
        n_epochs = int(model.n_epochs)
        gamma = float(model.gamma)
        gae_lambda = float(model.gae_lambda)
        policy_kwargs = dict(model.policy_kwargs)
        reset_num_timesteps = bool(args.reset_num_timesteps)
    else:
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
            initial_balance=initial_balance,
            transaction_fee_percent=transaction_fee_percent,
            log_ret_window=log_ret_window,
            zscore_window=zscore_window,
            include_sunk_cost_features=include_sunk_cost_features,
            reward_fn=reward_fn,
            success_fn=success_fn,
        )
        model = MaskablePPO(
            "MlpPolicy",
            env,
            policy_kwargs=policy_kwargs,
            verbose=1,
            learning_rate=lr_schedule,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=initial_ent_coef,
        )
        reset_num_timesteps = True

    rollout_size = len(scenarios) * envs_per_scenario * n_steps
    num_episodes_to_train = 1600
    eval_every_n_episodes = 100
    eval_n_episodes = 30
    total_timesteps_estimate = num_episodes_to_train * episode_length
    eval_freq = compute_eval_freq(
        eval_every_n_episodes=eval_every_n_episodes,
        episode_length=episode_length,
        rollout_size=rollout_size,
    )

    model.set_logger(sb3_logger)

    start_timesteps = 0 if reset_num_timesteps else int(model.num_timesteps)
    if args.resume_run_id is not None and not reset_num_timesteps:
        parent_end_lr, parent_end_ent = get_run_resume_schedule_state(
            args.resume_run_id, tracking_uri=args.tracking_uri
        )
        if parent_end_lr is not None:
            initial_lr = parent_end_lr
            final_lr = min(final_lr, parent_end_lr)
        if parent_end_ent is not None:
            initial_ent_coef = parent_end_ent
            final_ent_coef = min(final_ent_coef, parent_end_ent)
        logger.info(
            "Continuing schedules from parent run %s (start_t=%d): "
            "lr %.2e -> %.2e, ent_coef %.4g -> %.4g.",
            args.resume_run_id,
            start_timesteps,
            initial_lr,
            final_lr,
            initial_ent_coef,
            final_ent_coef,
        )

    if args.resume_run_id is not None:
        initial_progress_remaining = compute_resume_initial_progress_remaining(
            start_timesteps, total_timesteps_estimate
        )
        model.learning_rate = linear_schedule(
            initial_lr,
            final_lr,
            initial_progress_remaining=initial_progress_remaining,
        )
        model._setup_lr_schedule()
        model.ent_coef = initial_ent_coef

    episode_log_callback = EpisodeSummaryCallback(verbose=1)
    entropy_callback = EntropyScheduleCallback(
        initial_ent_coef=initial_ent_coef,
        final_ent_coef=final_ent_coef,
        total_timesteps=total_timesteps_estimate,
        start_timesteps=start_timesteps,
    )
    validation_callback = ScenarioValidationCallback(
        scenarios=scenarios,
        eval_freq=eval_freq,
        n_episodes=eval_n_episodes,
        eval_seed=eval_seed,
        best_model_path=MODEL_SAVE_PATH,
        best_vec_normalize_path=VEC_NORMALIZE_PATH,
        initial_balance=initial_balance,
        transaction_fee_percent=transaction_fee_percent,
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
        dt=gbm_kwargs.get("dt") if gbm_kwargs is not None else None,
        decision_interval_steps=decision_interval_steps,
        log_ret_window=log_ret_window,
        zscore_window=zscore_window,
        include_sunk_cost_features=include_sunk_cost_features,
        transaction_fee_percent=transaction_fee_percent,
        initial_balance=initial_balance,
        feature_names=feature_names,
        obs_dim=obs_dim,
        reward_fn=reward_fn,
        success_fn=success_fn,
        scenarios=scenarios,
        gbm_kwargs=gbm_kwargs,
        git_commit=git_commit,
    )

    run_ctx = mlflow.start_run() if mlflow_enabled else contextlib.nullcontext()
    with run_ctx as active_run:
        if mlflow_enabled:
            run_params: dict[str, Any] = {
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
                "include_sunk_cost_features": env_config["include_sunk_cost_features"],
                "obs_dim": obs_dim,
                "reward_fn": env_config["reward_fn"],
                "success_fn": env_config["success_fn"],
                "git_commit": git_commit,
                "reset_num_timesteps": reset_num_timesteps,
            }
            if args.resume_run_id is not None:
                run_params["resumed_from_run_id"] = args.resume_run_id
                mlflow.set_tag("resumed_from_run_id", args.resume_run_id)
            mlflow.log_params(run_params)

        logger.info(
            "Training for %d episodes (%d timesteps).",
            num_episodes_to_train,
            total_timesteps_estimate,
        )
        model.learn(
            total_timesteps=total_timesteps_estimate,
            log_interval=1,
            callback=callback_list,
            reset_num_timesteps=reset_num_timesteps,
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
