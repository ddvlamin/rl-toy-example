"""Unit tests for schema-validated configuration models in trader.config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from trader.config import EnvConfig, EvalConfig, PPOConfig, TrainingConfig
from trader.environment import success_vs_buy_and_hold
from trader.random_walk import DT_MINUTE, GBM_SCENARIOS
from trader.rewards import reward_step_excess_log_return


def test_default_yaml_matches_training_config_defaults() -> None:
    """Verify configs/default.yaml loads cleanly and matches TrainingConfig defaults."""
    repo_root = Path(__file__).resolve().parent.parent
    loaded = TrainingConfig.from_file(repo_root / "configs" / "default.yaml")
    default = TrainingConfig()

    assert loaded.envs_per_scenario == default.envs_per_scenario
    assert loaded.num_episodes_to_train == default.num_episodes_to_train
    assert loaded.env.decision_interval_steps == 240
    assert loaded.env.resolved_dt == pytest.approx(DT_MINUTE)
    assert loaded.env.scenarios == tuple(GBM_SCENARIOS.keys())
    assert loaded.ppo == default.ppo
    assert loaded.eval == default.eval


def test_env_config_validation_rules() -> None:
    """Verify EnvConfig enforces numeric bounds, window invariants, and registries."""
    with pytest.raises(ValidationError):
        EnvConfig(initial_balance=0.0)

    with pytest.raises(ValidationError):
        EnvConfig(transaction_fee_percent=1.0)

    with pytest.raises(ValidationError):
        EnvConfig(log_ret_window=20, zscore_window=10)

    with pytest.raises(ValidationError):
        EnvConfig(scenarios=("nonexistent_scenario",))

    with pytest.raises(ValidationError):
        EnvConfig(reward_fn="unknown_reward")

    with pytest.raises(ValidationError):
        EnvConfig(success_fn="unknown_success")

    with pytest.raises(ValidationError):
        EnvConfig(unknown_extra_field=123)  # type: ignore[call-arg]


def test_env_config_accepts_callables_and_resolves_them() -> None:
    """Verify EnvConfig converts reward/success callables to names and resolves back."""
    cfg = EnvConfig(
        reward_fn=reward_step_excess_log_return,  # type: ignore[arg-type]
        success_fn=success_vs_buy_and_hold,  # type: ignore[arg-type]
        scenarios=(),
    )
    assert cfg.reward_fn == "reward_step_excess_log_return"
    assert cfg.success_fn == "success_vs_buy_and_hold"
    assert cfg.resolve_reward_fn() is reward_step_excess_log_return
    assert cfg.resolve_success_fn() is success_vs_buy_and_hold
    assert cfg.scenarios == tuple(GBM_SCENARIOS.keys())


def test_env_config_loads_legacy_mlflow_json_dict() -> None:
    """Verify EnvConfig validates legacy env_config.json logged by older MLflow runs."""
    legacy_payload = {
        "decision_interval_steps": 240,
        "dt": DT_MINUTE,
        "feature_names": ["norm_log_ret_1m", "position"],
        "gbm_kwargs": {"dt": DT_MINUTE, "duration_days": 365},
        "git_commit": "36ef0740406d823df0289dcbb5b4c4b3efbce5cb",
        "include_sunk_cost_features": False,
        "initial_balance": 1000.0,
        "log_ret_window": 10,
        "obs_dim": 2,
        "package_versions": {"cryptotrader": "0.1.0"},
        "reward_fn": "reward_step_excess_log_return",
        "scenarios": ["range_bound"],
        "success_fn": "success_vs_buy_and_hold",
        "transaction_fee_percent": 0.005,
        "zscore_window": 60,
    }
    cfg = EnvConfig.model_validate(legacy_payload)
    assert cfg.decision_interval_steps == 240
    assert cfg.resolved_dt == pytest.approx(DT_MINUTE)
    assert cfg.feature_set == "v1"
    assert cfg.scenarios == ("range_bound",)
    assert cfg.feature_names == ("norm_log_ret_1m", "position")
    assert cfg.obs_dim == 2
    assert cfg.to_json_dict()["scenarios"] == ["range_bound"]

    # Legacy 40-dim config with empty feature_names also auto-infers v1
    legacy_by_dim = EnvConfig.model_validate(
        {"dt": DT_MINUTE, "obs_dim": 40, "feature_names": []}
    )
    assert legacy_by_dim.feature_set == "v1"

    # New 50-dim or fresh sub-daily config defaults to v2
    v2_cfg = EnvConfig.model_validate({"dt": DT_MINUTE, "obs_dim": 50})
    assert v2_cfg.feature_set == "v2"
    fresh_cfg = EnvConfig(dt=DT_MINUTE)
    assert fresh_cfg.feature_set == "v2"


def test_training_config_yaml_and_json_roundtrip(tmp_path: Path) -> None:
    """Verify TrainingConfig serializes and reloads identically in YAML and JSON."""
    original = TrainingConfig(
        env=EnvConfig(scenarios=("range_bound", "steady_grind"), decision_interval_steps=15),
        ppo=PPOConfig(gamma=0.99, batch_size=128, n_steps=512),
        eval=EvalConfig(eval_every_n_episodes=50, eval_n_episodes=10, eval_seed=7),
        envs_per_scenario=1,
        num_episodes_to_train=500,
    )

    yaml_path = tmp_path / "train.yaml"
    json_path = tmp_path / "train.json"
    original.to_file(yaml_path)
    original.to_file(json_path)

    assert TrainingConfig.from_file(yaml_path) == original
    assert TrainingConfig.from_file(json_path) == original

    with pytest.raises(FileNotFoundError):
        TrainingConfig.from_file(tmp_path / "missing.yaml")

    bad_ext = tmp_path / "train.txt"
    bad_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported config file extension"):
        TrainingConfig.from_file(bad_ext)


def test_training_config_to_mlflow_params() -> None:
    """Verify to_mlflow_params produces flat MLflow-loggable parameters."""
    cfg = TrainingConfig(
        env=EnvConfig(scenarios=("range_bound",), obs_dim=40, git_commit="abc123")
    )
    params = cfg.to_mlflow_params(
        episode_length=100,
        eval_freq=2048,
        total_timesteps_estimate=10_000,
        reset_num_timesteps=False,
        resumed_from_run_id="run-123",
    )
    assert params["algorithm"] == "MaskablePPO"
    assert params["scenarios"] == "range_bound"
    assert params["obs_dim"] == 40
    assert params["resumed_from_run_id"] == "run-123"
    assert json.loads(params["policy_kwargs"]) == cfg.ppo.policy_kwargs


def test_crypto_trader_env_from_config() -> None:
    """Verify CryptoTraderEnv.from_config wires EnvConfig fields accurately."""
    from trader.environment import CryptoTraderEnv

    cfg = EnvConfig(
        initial_balance=2500.0,
        transaction_fee_percent=0.002,
        log_ret_window=8,
        zscore_window=32,
        include_sunk_cost_features=True,
        decision_interval_steps=4,
        scenarios=("range_bound",),
    )
    env = CryptoTraderEnv.from_config(cfg)
    assert env.initial_balance == pytest.approx(2500.0)
    assert env.transaction_fee_percent == pytest.approx(0.002)
    assert env.log_ret_window == 8
    assert env.zscore_window == 32
    assert env.include_sunk_cost_features is True
    assert env.decision_interval_steps == 4
    assert env.gbm_scenarios == ("range_bound",)
