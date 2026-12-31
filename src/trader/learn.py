"""Training entrypoint for the MaskablePPO cryptocurrency trading agent."""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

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
from trader.config import EnvConfig, TrainingConfig
from trader.environment import CryptoTraderEnv
from trader.mlflow_tracking import (
    MLflowOutputFormat,
    configure_mlflow,
    download_model_bundle_artifacts,
    get_git_commit,
    get_package_versions,
    get_run_resume_schedule_state,
    is_mlflow_enabled,
    load_model_bundle,
    log_model_bundle,
)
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


def resolve_resume_schedule_bounds(
    *,
    config: TrainingConfig,
    explicit_ppo_fields: set[str],
    parent_end_lr: float | None,
    parent_end_ent_coef: float | None,
    reset_num_timesteps: bool,
) -> tuple[float, float, float, float]:
    """Resolve ``(initial_lr, final_lr, initial_ent_coef, final_ent_coef)`` for resume.

    When resuming without ``reset_num_timesteps``, any schedule start not
    explicitly overridden in ``--config`` continues from the parent MLflow run's
    ending value to avoid sudden LR/entropy jumps. Explicit config values are
    honored verbatim for custom warm starts.
    """
    initial_lr = config.ppo.initial_lr
    final_lr = config.ppo.final_lr
    initial_ent = config.ppo.initial_ent_coef
    final_ent = config.ppo.final_ent_coef

    if not reset_num_timesteps:
        if "initial_lr" not in explicit_ppo_fields and parent_end_lr is not None:
            initial_lr = parent_end_lr
            if "final_lr" not in explicit_ppo_fields:
                final_lr = min(final_lr, parent_end_lr)
        if (
            "initial_ent_coef" not in explicit_ppo_fields
            and parent_end_ent_coef is not None
        ):
            initial_ent = parent_end_ent_coef
            if "final_ent_coef" not in explicit_ppo_fields:
                final_ent = min(final_ent, parent_end_ent_coef)

    return initial_lr, final_lr, initial_ent, final_ent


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
    env_config: EnvConfig,
    envs_per_scenario: int,
    log_dir: Path,
    gamma: float,
    *,
    vec_normalize_path: str | Path | None = None,
) -> tuple[VecNormalize, int]:
    """Create balanced multi-scenario parallel environments with reward normalization.

    Args:
        env_config: Schema-validated environment configuration.
        envs_per_scenario: Number of parallel workers dedicated to each scenario.
        log_dir: Directory for per-worker ``Monitor`` CSV logs.
        gamma: Discount factor used by ``VecNormalize`` return variance tracking.
        vec_normalize_path: Optional path to a saved ``VecNormalize`` pickle to
            restore in training mode (``training=True``, ``norm_reward=True``).

    Returns:
        Tuple ``(vec_env, episode_length)``.

    Raises:
        FileNotFoundError: If ``vec_normalize_path`` is set but does not exist.
        ValueError: If restored ``VecNormalize`` observation shape mismatches.
    """

    def make_env(
        scenario_name: str, worker_idx: int
    ) -> Callable[[], Monitor[np.ndarray, int]]:
        def _init() -> Monitor[np.ndarray, int]:
            base_env = CryptoTraderEnv.from_config(
                env_config, gbm_scenarios=(scenario_name,)
            )
            monitor_path = str(log_dir / f"env_{worker_idx}_{scenario_name}")
            return Monitor(
                base_env, monitor_path, info_keywords=("is_success", "scenario")
            )

        return _init

    env_fns: list[Callable[[], Monitor[np.ndarray, int]]] = []
    worker_idx = 0
    for scenario_name in env_config.scenarios:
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
    env_config: EnvConfig,
    log_dir: Path,
    eval_seed: int = 1001,
    training_config: TrainingConfig | None = None,
) -> None:
    """Log the pyfunc model bundle, config file, progress CSV, and charts to MLflow.

    Args:
        run_id: Active MLflow run ID.
        model_zip_path: Path to the saved best ``MaskablePPO`` ``.zip`` file.
        vec_normalize_path: Optional path to the matching ``VecNormalize`` pickle.
        env_config: Validated environment and feature configuration.
        log_dir: Directory containing ``progress.csv`` and ``env_*.monitor.csv``.
        eval_seed: Seed used for deterministic simulation charts.
        training_config: Optional full ``TrainingConfig`` logged as
            ``config/training_config.yaml``.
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
            tmp_path = Path(tmp_dir)

            if training_config is not None:
                cfg_file = tmp_path / "training_config.yaml"
                training_config.to_file(cfg_file)
                mlflow.log_artifact(str(cfg_file), artifact_path="config")

            monitors_df = load_monitor_logs(log_dir)
            if not monitors_df.empty and "scenario" in monitors_df.columns:
                stoch_fig = plot_stochastic_training(monitors_df)
                stoch_path = tmp_path / "stochastic_training.png"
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
                    val_path = tmp_path / "validation_progress.png"
                    val_fig.savefig(val_path, dpi=150)
                    mlflow.log_artifact(str(val_path), artifact_path="charts")

            sim_fig = plot_scenario_simulations(
                best_model, best_vec_norm, loaded_cfg, seed=eval_seed
            )
            sim_path = tmp_path / "scenario_simulations.png"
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
        "--config",
        type=Path,
        default=None,
        help="Optional path to a YAML or JSON TrainingConfig file.",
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
    config: TrainingConfig,
    dst_dir: Path,
) -> tuple[MaskablePPO, VecNormalize, int, EnvConfig]:
    """Restore policy, training-mode VecNormalize, and env config from an MLflow run.

    Args:
        resume_run_id: MLflow run ID containing the logged ``model/`` bundle.
        tracking_uri: Optional MLflow tracking URI override.
        config: Training configuration supplying worker count, log dir, gamma, and LR.
        dst_dir: Local scratch directory for downloaded MLflow artifacts.

    Returns:
        Tuple ``(model, vec_env, episode_length, resumed_env_config)``.

    Raises:
        FileNotFoundError: If required artifacts are missing from the MLflow run.
        ValueError: If observation dimensions do not match between env and policy.
    """
    model_zip_path, vec_norm_path, resumed_env_config = download_model_bundle_artifacts(
        run_id=resume_run_id,
        dst_dir=dst_dir,
        tracking_uri=tracking_uri,
    )

    vec_env, episode_length = build_training_env(
        env_config=resumed_env_config,
        envs_per_scenario=config.envs_per_scenario,
        log_dir=config.log_dir,
        gamma=config.ppo.gamma,
        vec_normalize_path=vec_norm_path,
    )

    actual_obs_dim = int(vec_env.observation_space.shape[0])
    if (
        resumed_env_config.obs_dim is not None
        and resumed_env_config.obs_dim != actual_obs_dim
    ):
        vec_env.close()
        raise ValueError(
            f"Observation dimension mismatch for resumed run {resume_run_id}: "
            f"env_config expects {resumed_env_config.obs_dim}, but rebuilt environment "
            f"produces {actual_obs_dim}."
        )

    lr_schedule = linear_schedule(config.ppo.initial_lr, config.ppo.final_lr)
    try:
        model = MaskablePPO.load(
            str(model_zip_path),
            env=vec_env,
            custom_objects={"learning_rate": lr_schedule},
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

    return model, vec_env, episode_length, resumed_env_config


def main(argv: Sequence[str] | None = None) -> None:
    """Train MaskablePPO on stationary price features and save artifacts."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    config = (
        TrainingConfig.from_file(args.config)
        if args.config is not None
        else TrainingConfig()
    )
    explicit_ppo_fields = (
        set(config.ppo.model_fields_set) if args.config is not None else set()
    )
    os.makedirs(config.log_dir, exist_ok=True)

    mlflow_enabled = is_mlflow_enabled()
    if mlflow_enabled:
        uri, exp_name = configure_mlflow(tracking_uri=args.tracking_uri)
        logger.info("MLflow tracking enabled: uri=%s, experiment=%s", uri, exp_name)

    sb3_logger = configure(str(config.log_dir), ["stdout", "csv"])
    if mlflow_enabled:
        sb3_logger.output_formats.append(MLflowOutputFormat())

    lr_schedule = linear_schedule(config.ppo.initial_lr, config.ppo.final_lr)

    if args.resume_run_id is not None:
        logger.info("Resuming training from MLflow run_id=%s.", args.resume_run_id)
        with tempfile.TemporaryDirectory() as resume_tmp:
            model, env, episode_length, resumed_env_cfg = prepare_resumed_training(
                resume_run_id=args.resume_run_id,
                tracking_uri=args.tracking_uri,
                config=config,
                dst_dir=Path(resume_tmp),
            )
        if args.config is not None:
            logger.info(
                "Locked env config to resumed MLflow run %s; using PPO/eval/budget from %s.",
                args.resume_run_id,
                args.config,
            )
        resolved_ppo = config.ppo.model_copy(
            update={
                "n_steps": int(model.n_steps),
                "batch_size": int(model.batch_size),
                "n_epochs": int(model.n_epochs),
                "gamma": float(model.gamma),
                "gae_lambda": float(model.gae_lambda),
                "policy_kwargs": dict(model.policy_kwargs),
            }
        )
        config = config.model_copy(update={"env": resumed_env_cfg, "ppo": resolved_ppo})
        reset_num_timesteps = bool(args.reset_num_timesteps)
    else:
        logger.info(
            "Initializing %d balanced GBM environments (%d per scenario, "
            "decision_interval_steps=%d) across %s.",
            len(config.env.scenarios) * config.envs_per_scenario,
            config.envs_per_scenario,
            config.env.decision_interval_steps,
            list(config.env.scenarios),
        )
        env, episode_length = build_training_env(
            env_config=config.env,
            envs_per_scenario=config.envs_per_scenario,
            log_dir=config.log_dir,
            gamma=config.ppo.gamma,
        )
        model = MaskablePPO(
            config.ppo.policy,
            env,
            policy_kwargs=config.ppo.policy_kwargs,
            verbose=1,
            learning_rate=lr_schedule,
            n_steps=config.ppo.n_steps,
            batch_size=config.ppo.batch_size,
            n_epochs=config.ppo.n_epochs,
            gamma=config.ppo.gamma,
            gae_lambda=config.ppo.gae_lambda,
            ent_coef=config.ppo.initial_ent_coef,
        )
        reset_num_timesteps = True

    rollout_size = (
        len(config.env.scenarios) * config.envs_per_scenario * config.ppo.n_steps
    )
    total_timesteps_estimate = config.num_episodes_to_train * episode_length
    eval_freq = compute_eval_freq(
        eval_every_n_episodes=config.eval.eval_every_n_episodes,
        episode_length=episode_length,
        rollout_size=rollout_size,
    )

    model.set_logger(sb3_logger)

    start_timesteps = 0 if reset_num_timesteps else int(model.num_timesteps)
    if args.resume_run_id is not None:
        parent_end_lr, parent_end_ent = (
            get_run_resume_schedule_state(
                args.resume_run_id, tracking_uri=args.tracking_uri
            )
            if not reset_num_timesteps
            else (None, None)
        )
        initial_lr, final_lr, initial_ent, final_ent = resolve_resume_schedule_bounds(
            config=config,
            explicit_ppo_fields=explicit_ppo_fields,
            parent_end_lr=parent_end_lr,
            parent_end_ent_coef=parent_end_ent,
            reset_num_timesteps=reset_num_timesteps,
        )
        config = config.model_copy(
            update={
                "ppo": config.ppo.model_copy(
                    update={
                        "initial_lr": initial_lr,
                        "final_lr": final_lr,
                        "initial_ent_coef": initial_ent,
                        "final_ent_coef": final_ent,
                    }
                )
            }
        )
        initial_progress_remaining = compute_resume_initial_progress_remaining(
            start_timesteps, total_timesteps_estimate
        )
        model.learning_rate = linear_schedule(
            initial_lr,
            final_lr,
            initial_progress_remaining=initial_progress_remaining,
        )
        model._setup_lr_schedule()
        model.ent_coef = initial_ent
        logger.info(
            "Resumed schedules (start_t=%d, P0=%.4f): lr %.2e -> %.2e, "
            "ent_coef %.4g -> %.4g.",
            start_timesteps,
            initial_progress_remaining,
            initial_lr,
            final_lr,
            initial_ent,
            final_ent,
        )

    episode_log_callback = EpisodeSummaryCallback(verbose=1)
    entropy_callback = EntropyScheduleCallback(
        initial_ent_coef=config.ppo.initial_ent_coef,
        final_ent_coef=config.ppo.final_ent_coef,
        total_timesteps=total_timesteps_estimate,
        start_timesteps=start_timesteps,
    )
    validation_callback = ScenarioValidationCallback(
        env_config=config.env,
        eval_freq=eval_freq,
        eval_config=config.eval,
        best_model_path=config.model_save_path,
        best_vec_normalize_path=config.vec_normalize_path,
        verbose=1,
    )
    callback_list = CallbackList(
        [episode_log_callback, entropy_callback, validation_callback]
    )

    feature_names = list(env.get_attr("feature_names")[0])
    obs_dim = int(model.observation_space.shape[0])
    env_config = config.env.with_runtime_metadata(
        feature_names=feature_names,
        obs_dim=obs_dim,
        git_commit=get_git_commit(),
        package_versions=get_package_versions(),
    )
    resolved_config = config.model_copy(update={"env": env_config})

    run_ctx = mlflow.start_run() if mlflow_enabled else contextlib.nullcontext()
    with run_ctx as active_run:
        if mlflow_enabled:
            run_params = resolved_config.to_mlflow_params(
                episode_length=episode_length,
                eval_freq=eval_freq,
                total_timesteps_estimate=total_timesteps_estimate,
                reset_num_timesteps=reset_num_timesteps,
                resumed_from_run_id=args.resume_run_id,
            )
            if args.resume_run_id is not None:
                mlflow.set_tag("resumed_from_run_id", args.resume_run_id)
            mlflow.log_params(run_params)

        logger.info(
            "Training for %d episodes (%d timesteps).",
            resolved_config.num_episodes_to_train,
            total_timesteps_estimate,
        )
        model.learn(
            total_timesteps=total_timesteps_estimate,
            log_interval=1,
            callback=callback_list,
            reset_num_timesteps=reset_num_timesteps,
        )

        if validation_callback.eval_count == 0:
            model.save(str(resolved_config.model_save_path))
            env.save(str(resolved_config.vec_normalize_path))

        if mlflow_enabled and active_run is not None:
            log_training_artifacts_to_mlflow(
                run_id=active_run.info.run_id,
                model_zip_path=resolved_config.model_save_path.with_suffix(".zip"),
                vec_normalize_path=resolved_config.vec_normalize_path,
                env_config=env_config,
                log_dir=resolved_config.log_dir,
                eval_seed=resolved_config.eval.eval_seed,
                training_config=resolved_config,
            )

    logger.info(
        "Training complete. Best cross-scenario score=%.4f saved to '%s.zip' and '%s'.",
        validation_callback.best_score,
        resolved_config.model_save_path,
        resolved_config.vec_normalize_path,
    )


if __name__ == "__main__":
    main()
