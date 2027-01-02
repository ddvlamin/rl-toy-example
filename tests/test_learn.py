"""Unit tests for Section 6.3 training helpers in trader.learn."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecNormalize

from trader.config import EnvConfig, PPOConfig, TrainingConfig
from trader.learn import (
    build_training_env,
    compute_eval_freq,
    compute_resume_initial_progress_remaining,
    linear_schedule,
    resolve_resume_schedule_bounds,
)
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


def test_linear_schedule_anchored_for_resumed_progress() -> None:
    """Verify linear_schedule rescales progress_remaining when resuming without reset."""
    p0 = compute_resume_initial_progress_remaining(
        start_timesteps=16_842_752, new_timesteps=3_369_600
    )
    assert p0 == pytest.approx(3_369_600 / (16_842_752 + 3_369_600), rel=1e-12)

    schedule = linear_schedule(5e-6, 1e-6, initial_progress_remaining=p0)
    assert schedule(p0) == pytest.approx(5e-6, abs=1e-12)
    assert schedule(p0 / 2.0) == pytest.approx(3e-6, abs=1e-12)
    assert schedule(0.0) == pytest.approx(1e-6, abs=1e-12)
    assert schedule(1.0) == pytest.approx(5e-6, abs=1e-12)

    with pytest.raises(ValueError, match="initial_progress_remaining"):
        linear_schedule(5e-6, 1e-6, initial_progress_remaining=0.0)
    with pytest.raises(ValueError, match="new_timesteps"):
        compute_resume_initial_progress_remaining(100, 0)


def test_resolve_resume_schedule_bounds_continuation_and_warm_start() -> None:
    """Verify seamless parent continuation vs explicit config warm-start overrides."""
    default_cfg = TrainingConfig()

    # 1. Seamless continuation (no explicit PPO fields): inherits parent ending values
    init_lr, final_lr, init_ent, final_ent = resolve_resume_schedule_bounds(
        config=default_cfg,
        explicit_ppo_fields=set(),
        parent_end_lr=5e-6,
        parent_end_ent_coef=0.0005,
        reset_num_timesteps=False,
    )
    assert init_lr == pytest.approx(5e-6)
    assert final_lr == pytest.approx(5e-6)
    assert init_ent == pytest.approx(0.0005)
    assert final_ent == pytest.approx(0.0005)

    # 2. Custom warm start via --config (without --reset-num-timesteps): honors config verbatim
    repo_root = Path(__file__).resolve().parent.parent
    finetune_cfg = TrainingConfig.from_file(repo_root / "configs" / "finetune.yaml")
    init_lr, final_lr, init_ent, final_ent = resolve_resume_schedule_bounds(
        config=finetune_cfg,
        explicit_ppo_fields=set(finetune_cfg.ppo.model_fields_set),
        parent_end_lr=5e-6,
        parent_end_ent_coef=0.0005,
        reset_num_timesteps=False,
    )
    assert init_lr == pytest.approx(5e-6)
    assert final_lr == pytest.approx(1e-6)
    assert init_ent == pytest.approx(0.0005)
    assert final_ent == pytest.approx(0.0001)


def test_build_training_env_balances_scenarios_and_trains(tmp_path: Path) -> None:
    """Verify balanced 8-env VecNormalize setup and MaskablePPO rollout compatibility."""
    scenarios = tuple(GBM_SCENARIOS.keys())
    env, episode_length = build_training_env(
        env_config=EnvConfig(scenarios=scenarios),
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

    duration_days = 202.0
    env, episode_length = build_training_env(
        env_config=EnvConfig(
            scenarios=("range_bound",),
            gbm_kwargs={"dt": DT_MINUTE, "duration_days": duration_days},
        ),
        envs_per_scenario=1,
        log_dir=tmp_path,
        gamma=0.995,
    )
    try:
        start_step = int(env.get_attr("start_step")[0])
        assert start_step == 200 * MINUTES_PER_DAY
        assert episode_length == int(duration_days * MINUTES_PER_DAY) - start_step - 1
    finally:
        env.close()


def test_parse_args_config_and_resume_flags() -> None:
    """Verify learn.py CLI argument parsing for --config and --resume-run-id."""
    from trader.learn import parse_args

    default_args = parse_args([])
    assert default_args.config is None
    assert default_args.resume_run_id is None
    assert default_args.tracking_uri is None
    assert default_args.reset_num_timesteps is False

    resumed_args = parse_args(
        [
            "--config",
            "configs/default.yaml",
            "--resume-run-id",
            "run-abc",
            "--tracking-uri",
            "sqlite:///test.db",
            "--reset-num-timesteps",
        ]
    )
    assert resumed_args.config == Path("configs/default.yaml")
    assert resumed_args.resume_run_id == "run-abc"
    assert resumed_args.tracking_uri == "sqlite:///test.db"
    assert resumed_args.reset_num_timesteps is True


def test_build_training_env_restores_vec_normalize_in_training_mode(
    tmp_path: Path,
) -> None:
    """Verify build_training_env loads VecNormalize stats with training=True."""
    import numpy as np

    env_cfg = EnvConfig(scenarios=("range_bound",))
    env1, _ = build_training_env(
        env_config=env_cfg,
        envs_per_scenario=1,
        log_dir=tmp_path / "run1",
        gamma=0.995,
    )
    env1.reset()
    for _ in range(5):
        env1.step(np.array([0]))
    saved_mean = env1.obs_rms.mean.copy()
    saved_count = float(env1.obs_rms.count)
    stats_path = tmp_path / "vec_normalize.pkl"
    env1.save(str(stats_path))
    env1.close()

    env2, _ = build_training_env(
        env_config=env_cfg,
        envs_per_scenario=2,
        log_dir=tmp_path / "run2",
        gamma=0.994,
        vec_normalize_path=stats_path,
    )
    try:
        assert env2.training is True
        assert env2.norm_reward is True
        assert env2.gamma == pytest.approx(0.994)
        assert float(env2.obs_rms.count) == pytest.approx(saved_count)
        np.testing.assert_allclose(env2.obs_rms.mean, saved_mean)
    finally:
        env2.close()

    with pytest.raises(FileNotFoundError, match="VecNormalize"):
        build_training_env(
            env_config=env_cfg,
            envs_per_scenario=1,
            log_dir=tmp_path / "run3",
            gamma=0.994,
            vec_normalize_path=tmp_path / "missing.pkl",
        )


def test_prepare_resumed_training_roundtrip_and_mismatch_guard(
    tmp_path: Path,
) -> None:
    """Verify resuming from an MLflow run restores weights, stats, and checks obs_dim."""
    import mlflow
    import numpy as np

    from trader.learn import prepare_resumed_training
    from trader.mlflow_tracking import (
        build_env_config,
        configure_mlflow,
        log_model_bundle,
    )

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="test-resume")

    scenarios = ("range_bound",)
    vec_env, _ = build_training_env(
        env_config=EnvConfig(scenarios=scenarios),
        envs_per_scenario=1,
        log_dir=tmp_path / "logs1",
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
        seed=17,
    )
    model.learn(total_timesteps=8)

    saved_count = float(vec_env.obs_rms.count)
    saved_mean = vec_env.obs_rms.mean.copy()
    model_zip = tmp_path / "maskable_ppo_crypto_trader.zip"
    vec_path = tmp_path / "vec_normalize.pkl"
    model.save(str(model_zip))
    vec_env.save(str(vec_path))
    feature_names = list(vec_env.get_attr("feature_names")[0])
    obs_dim = int(model.observation_space.shape[0])
    vec_env.close()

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

    with mlflow.start_run() as run:
        parent_run_id = run.info.run_id
        log_model_bundle(
            model_zip_path=model_zip,
            env_config=env_config,
            vec_normalize_path=vec_path,
        )

    resume_cfg = TrainingConfig(
        envs_per_scenario=1,
        log_dir=tmp_path / "logs2",
        ppo=PPOConfig(gamma=0.994, initial_lr=1e-4, final_lr=1e-5),
    )
    resumed_model, resumed_env, ep_len, resumed_cfg = prepare_resumed_training(
        resume_run_id=parent_run_id,
        tracking_uri=tracking_uri,
        config=resume_cfg,
        dst_dir=tmp_path / "resume_artifacts",
    )
    try:
        assert ep_len > 0
        assert resumed_cfg.obs_dim == obs_dim
        assert resumed_env.training is True
        assert resumed_env.norm_reward is True
        assert float(resumed_env.obs_rms.count) == pytest.approx(saved_count)
        np.testing.assert_allclose(resumed_env.obs_rms.mean, saved_mean)
        assert resumed_model.num_timesteps == 8

        resumed_model.learn(total_timesteps=8, reset_num_timesteps=False)
        assert resumed_model.num_timesteps == 16
        assert float(resumed_env.obs_rms.count) > saved_count
    finally:
        resumed_env.close()

    # Mismatched obs_dim in env_config raises ValueError before training begins
    bad_cfg = env_config.model_copy(update={"obs_dim": obs_dim + 5})
    with mlflow.start_run() as bad_run:
        bad_run_id = bad_run.info.run_id
        log_model_bundle(
            model_zip_path=model_zip,
            env_config=bad_cfg,
            vec_normalize_path=vec_path,
        )
    bad_train_cfg = TrainingConfig(
        envs_per_scenario=1,
        log_dir=tmp_path / "logs3",
        ppo=PPOConfig(gamma=0.994, initial_lr=1e-4, final_lr=1e-4),
    )
    with pytest.raises(ValueError, match="Observation dimension mismatch"):
        prepare_resumed_training(
            resume_run_id=bad_run_id,
            tracking_uri=tracking_uri,
            config=bad_train_cfg,
            dst_dir=tmp_path / "resume_bad",
        )
