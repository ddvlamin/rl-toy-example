"""Unit and integration tests for MLflow tracking and pyfunc model bundles."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import VecNormalize

from trader.config import EnvConfig, TrainingConfig
from trader.environment import Actions, success_vs_buy_and_hold
from trader.learn import build_training_env
from trader.mlflow_tracking import (
    DEFAULT_MLFLOW_EXPERIMENT_NAME,
    DEFAULT_MLFLOW_TRACKING_URI,
    TRAJECTORY_COLUMNS,
    MLflowOutputFormat,
    build_env_config,
    build_inference_env,
    configure_mlflow,
    get_experiment_name,
    get_run_resume_schedule_state,
    get_tracking_uri,
    is_mlflow_enabled,
    load_model_bundle,
    log_model_bundle,
)
from trader.random_walk import DT_MINUTE, GBM_SCENARIOS, generate_gbm_regimes
from trader.rewards import reward_step_excess_log_return


def test_mlflow_env_config_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MLFLOW_ENABLED, MLFLOW_TRACKING_URI, and MLFLOW_EXPERIMENT_NAME defaults."""
    monkeypatch.delenv("MLFLOW_ENABLED", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)

    assert is_mlflow_enabled() is True
    assert get_tracking_uri() == DEFAULT_MLFLOW_TRACKING_URI
    assert get_experiment_name() == DEFAULT_MLFLOW_EXPERIMENT_NAME

    monkeypatch.setenv("MLFLOW_ENABLED", "0")
    assert is_mlflow_enabled() is False
    monkeypatch.setenv("MLFLOW_ENABLED", "false")
    assert is_mlflow_enabled() is False
    monkeypatch.setenv("MLFLOW_ENABLED", "1")
    assert is_mlflow_enabled() is True

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://localhost:5050")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "custom-exp")
    assert get_tracking_uri() == "http://localhost:5050"
    assert get_experiment_name() == "custom-exp"
    assert get_tracking_uri("sqlite:///override.db") == "sqlite:///override.db"
    assert get_experiment_name("override-exp") == "override-exp"


def test_mlflow_output_format_streams_scalar_metrics(tmp_path: Path) -> None:
    """Verify MLflowOutputFormat logs finite numeric SB3 metrics by timestep."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="test-kvwriter")

    writer = MLflowOutputFormat()
    with mlflow.start_run() as run:
        writer.write(
            key_values={
                "train/loss": 0.42,
                "eval/range_bound/excess_log_ret": 0.123,
                "eval/cross_scenario_score": np.float64(0.25),
                "non_finite": float("nan"),
                "ignored_str": "hello",
                "ignored_bool": True,
                "excluded_metric": 99.0,
            },
            key_excluded={"excluded_metric": ("mlflow",)},
            step=1024,
        )
        run_id = run.info.run_id

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    fetched = client.get_run(run_id)
    assert fetched.data.metrics["train/loss"] == pytest.approx(0.42)
    assert fetched.data.metrics["eval/range_bound/excess_log_ret"] == pytest.approx(
        0.123
    )
    assert fetched.data.metrics["eval/cross_scenario_score"] == pytest.approx(0.25)
    assert "non_finite" not in fetched.data.metrics
    assert "ignored_str" not in fetched.data.metrics
    assert "ignored_bool" not in fetched.data.metrics
    assert "excluded_metric" not in fetched.data.metrics

    history = client.get_metric_history(run_id, "train/loss")
    assert len(history) == 1
    assert history[0].step == 1024


def test_pyfunc_bundle_roundtrip_and_unseen_inference(tmp_path: Path) -> None:
    """Verify logging, reloading via pyfunc and load_model_bundle, and unseen rollout."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="test-pyfunc")

    scenarios = ("range_bound",)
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
        batch_size=4,
        n_epochs=1,
        gamma=0.995,
        verbose=0,
        seed=11,
    )
    model.learn(total_timesteps=8)

    model_path = tmp_path / "maskable_ppo_crypto_trader.zip"
    vec_path = tmp_path / "vec_normalize.pkl"
    model.save(str(model_path))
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
        reward_fn=reward_step_excess_log_return,
        success_fn=success_vs_buy_and_hold,
        scenarios=scenarios,
        gbm_kwargs=None,
    )

    with mlflow.start_run() as run:
        log_model_bundle(
            model_zip_path=model_path,
            env_config=env_config,
            vec_normalize_path=vec_path,
        )
        run_id = run.info.run_id

    # 1. Reload via standard mlflow.pyfunc.load_model("runs:/<run_id>/model")
    loaded_pyfunc = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")

    unseen_df = generate_gbm_regimes(**GBM_SCENARIOS["steady_grind"], seed=999)
    traj_from_df = loaded_pyfunc.predict(unseen_df)
    assert list(traj_from_df.columns) == list(TRAJECTORY_COLUMNS)
    assert len(traj_from_df) > 0
    assert np.all(np.isfinite(traj_from_df["portfolio_value"].to_numpy()))
    assert np.all(np.isfinite(traj_from_df["baseline_value"].to_numpy()))
    assert set(traj_from_df["action"].unique()).issubset(
        {int(Actions.Hold), int(Actions.Buy), int(Actions.Sell)}
    )

    # 2. Predict with 1D numpy array gives identical trajectory
    unseen_arr = unseen_df["close_eur"].to_numpy(dtype=np.float64)
    traj_from_arr = loaded_pyfunc.predict(unseen_arr)
    pd.testing.assert_frame_equal(traj_from_df, traj_from_arr)

    # 3. Unwrap directly via load_model_bundle helper
    unwrapped_model, unwrapped_norm, unwrapped_cfg = load_model_bundle(
        run_id=run_id, tracking_uri=tracking_uri
    )
    assert isinstance(unwrapped_model, MaskablePPO)
    assert isinstance(unwrapped_norm, VecNormalize)
    assert unwrapped_norm.training is False
    assert unwrapped_norm.norm_reward is False
    assert unwrapped_cfg.obs_dim == obs_dim
    assert list(unwrapped_cfg.feature_names) == feature_names
    assert unwrapped_cfg.reward_fn == "reward_step_excess_log_return"
    assert unwrapped_cfg.success_fn == "success_vs_buy_and_hold"
    assert unwrapped_cfg.git_commit is not None
    assert isinstance(unwrapped_cfg.package_versions, dict)
    unwrapped_norm.close()


def test_build_inference_env_matches_minute_resolution_config() -> None:
    """Verify build_inference_env constructs a minute-resolution env from env_config."""
    gbm_kwargs = {"dt": DT_MINUTE, "duration_days": 200.05}
    prices = generate_gbm_regimes(
        **GBM_SCENARIOS["range_bound"], **gbm_kwargs, seed=123
    )["close_eur"].to_numpy()
    env_config = build_env_config(
        dt=DT_MINUTE,
        decision_interval_steps=15,
        log_ret_window=10,
        zscore_window=60,
        include_sunk_cost_features=False,
        transaction_fee_percent=0.005,
        initial_balance=1000.0,
        feature_names=[],
        obs_dim=50,
        scenarios=("range_bound",),
        gbm_kwargs=gbm_kwargs,
    )
    env = build_inference_env(prices, env_config)
    obs, _ = env.reset()
    assert obs.shape == (50,)
    assert env.decision_interval_steps == 15

    # Legacy 40-dim env_config without explicit feature_set auto-selects 'v1' (14d warmup)
    legacy_gbm_kwargs = {"dt": DT_MINUTE, "duration_days": 14.05}
    legacy_prices = generate_gbm_regimes(
        **GBM_SCENARIOS["range_bound"], **legacy_gbm_kwargs, seed=123
    )["close_eur"].to_numpy()
    legacy_env_config = {
        "dt": DT_MINUTE,
        "decision_interval_steps": 15,
        "log_ret_window": 10,
        "zscore_window": 60,
        "include_sunk_cost_features": False,
        "transaction_fee_percent": 0.005,
        "initial_balance": 1000.0,
        "feature_names": [],
        "obs_dim": 40,
        "scenarios": ["range_bound"],
        "gbm_kwargs": legacy_gbm_kwargs,
    }
    legacy_env = build_inference_env(legacy_prices, legacy_env_config)
    legacy_obs, _ = legacy_env.reset()
    assert legacy_obs.shape == (40,)
    assert legacy_env.feature_set == "v1"


def test_learn_artifact_logging_and_evaluation_run_id(tmp_path: Path) -> None:
    """Verify learn.py logs model, progress.csv, and 3 charts; evaluation loads --run-id."""
    from trader.evaluation import evaluate_from_mlflow_run, parse_args
    from trader.learn import log_training_artifacts_to_mlflow

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="test-e2e")

    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    scenarios = ("range_bound", "steady_grind")

    vec_env, _ = build_training_env(
        env_config=EnvConfig(scenarios=scenarios),
        envs_per_scenario=1,
        log_dir=log_dir,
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
        seed=13,
    )
    model.learn(total_timesteps=8)

    model_zip = tmp_path / "maskable_ppo_crypto_trader.zip"
    vec_path = tmp_path / "vec_normalize.pkl"
    model.save(str(model_zip))
    vec_env.save(str(vec_path))
    feature_names = list(vec_env.get_attr("feature_names")[0])
    obs_dim = int(model.observation_space.shape[0])
    vec_env.close()

    # Seed monitor & progress CSVs so all 3 charts are generated
    (log_dir / "env_0_range_bound.monitor.csv").write_text(
        '#{"t_start": 0.0, "env_id": "None"}\n'
        "r,l,t,is_success,scenario\n"
        "0.05,50,1.0,True,range_bound\n",
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "time/total_timesteps": [1000, 2000],
            "eval/range_bound/excess_log_ret": [0.02, 0.06],
            "eval/range_bound/ge_bh_pct": [50.0, 80.0],
            "eval/steady_grind/excess_log_ret": [-0.01, 0.01],
            "eval/steady_grind/ge_bh_pct": [45.0, 60.0],
            "eval/cross_scenario_score": [0.0, 0.045],
        }
    ).to_csv(log_dir / "progress.csv", index=False)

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
        run_id = run.info.run_id
        log_training_artifacts_to_mlflow(
            run_id=run_id,
            model_zip_path=model_zip,
            vec_normalize_path=vec_path,
            env_config=env_config,
            log_dir=log_dir,
            eval_seed=1001,
            training_config=TrainingConfig(env=env_config, log_dir=log_dir),
        )

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    chart_names = {a.path for a in client.list_artifacts(run_id, path="charts")}
    assert chart_names == {
        "charts/stochastic_training.png",
        "charts/validation_progress.png",
        "charts/scenario_simulations.png",
    }
    log_names = {a.path for a in client.list_artifacts(run_id, path="logs")}
    assert "logs/progress.csv" in log_names
    cfg_names = {a.path for a in client.list_artifacts(run_id, path="config")}
    assert "config/training_config.yaml" in cfg_names

    # Verify CLI arg parsing & --run-id evaluation (without logging back to MLflow)
    parsed = parse_args(["--run-id", run_id, "--n-episodes", "2", "--seed", "7"])
    assert parsed.run_id == run_id
    assert parsed.n_episodes == 2
    assert parsed.seed == 7

    metrics_before = dict(client.get_run(run_id).data.metrics)
    results_df, summary_df = evaluate_from_mlflow_run(
        run_id=run_id,
        tracking_uri=tracking_uri,
        n_episodes=2,
        seed=7,
    )
    assert len(results_df) == 2 * len(scenarios)
    assert list(summary_df.index) == list(scenarios)
    assert dict(client.get_run(run_id).data.metrics) == metrics_before


def test_get_run_resume_schedule_state_prefers_metrics_then_params(
    tmp_path: Path,
) -> None:
    """Verify resume schedule lookup prefers latest metrics and falls back to params."""
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    configure_mlflow(tracking_uri=tracking_uri, experiment_name="test-resume-state")

    with mlflow.start_run() as run_metrics:
        mlflow.log_params({"learning_rate_final": 5e-6, "ent_coef_final": 0.0005})
        mlflow.log_metric("train/learning_rate", 5e-5, step=100)
        mlflow.log_metric("train/learning_rate", 6.5e-6, step=200)
        mlflow.log_metric("train/ent_coef", 0.002, step=100)
        mlflow.log_metric("train/ent_coef", 0.0006, step=200)
        metrics_run_id = run_metrics.info.run_id

    end_lr, end_ent = get_run_resume_schedule_state(
        metrics_run_id, tracking_uri=tracking_uri
    )
    assert end_lr == pytest.approx(6.5e-6)
    assert end_ent == pytest.approx(0.0006)

    with mlflow.start_run() as run_params_only:
        mlflow.log_params({"learning_rate_final": 5e-6, "ent_coef_final": 0.0005})
        params_run_id = run_params_only.info.run_id

    fallback_lr, fallback_ent = get_run_resume_schedule_state(
        params_run_id, tracking_uri=tracking_uri
    )
    assert fallback_lr == pytest.approx(5e-6)
    assert fallback_ent == pytest.approx(0.0005)

