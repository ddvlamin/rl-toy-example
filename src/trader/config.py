"""Schema-validated configuration models for environment, PPO, evaluation, and training."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from trader.random_walk import DT_MINUTE, GBM_SCENARIOS
from trader.rewards import (
    RewardFn,
    reward_baseline_delta,
    reward_hybrid_terminal_excess,
    reward_realized_trade,
    reward_step_excess_log_return,
    reward_step_excess_return,
    reward_vs_baseline_ratio,
)
from trader.signals import DEFAULT_FEATURE_SET, FeatureSet

if TYPE_CHECKING:
    from trader.environment import SuccessFn

REWARD_FN_REGISTRY: dict[str, RewardFn] = {
    "reward_realized_trade": reward_realized_trade,
    "reward_step_excess_return": reward_step_excess_return,
    "reward_step_excess_log_return": reward_step_excess_log_return,
    "reward_hybrid_terminal_excess": reward_hybrid_terminal_excess,
    "reward_baseline_delta": reward_baseline_delta,
    "reward_vs_baseline_ratio": reward_vs_baseline_ratio,
}

SUCCESS_FN_NAMES: frozenset[str] = frozenset(
    {
        "success_vs_buy_and_hold",
        "success_vs_gross_buy_and_hold",
        "success_vs_initial_balance",
    }
)


def _get_success_fn_registry() -> dict[str, SuccessFn]:
    """Lazily load success-function registry to avoid circular imports."""
    from trader.environment import (
        success_vs_buy_and_hold,
        success_vs_gross_buy_and_hold,
        success_vs_initial_balance,
    )

    return {
        "success_vs_buy_and_hold": success_vs_buy_and_hold,
        "success_vs_gross_buy_and_hold": success_vs_gross_buy_and_hold,
        "success_vs_initial_balance": success_vs_initial_balance,
    }


def _callable_to_name(value: Any) -> Any:
    """Convert a reward/success callable into its registered function name."""
    if callable(value):
        return getattr(value, "__name__", str(value))
    return value


class EnvConfig(BaseModel):
    """Schema-validated environment, feature, and scenario configuration.

    Supports both training/evaluation configuration and MLflow ``env_config.json``
    serialization (including backward-compatible loading of legacy JSON bundles).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    initial_balance: float = Field(default=1000.0, gt=0.0)
    transaction_fee_percent: float = Field(default=0.005, ge=0.0, lt=1.0)
    log_ret_window: int = Field(default=10, ge=1)
    zscore_window: int = Field(default=60, ge=1)
    include_sunk_cost_features: bool = False
    decision_interval_steps: int = Field(default=1, ge=1)
    scenarios: tuple[str, ...] = Field(
        default_factory=lambda: tuple(GBM_SCENARIOS.keys())
    )
    gbm_kwargs: dict[str, Any] | None = None
    dt: float | None = Field(default=None, gt=0.0)
    feature_set: FeatureSet = DEFAULT_FEATURE_SET
    reward_fn: str = "reward_step_excess_log_return"
    success_fn: str = "success_vs_buy_and_hold"

    # Runtime / MLflow bundle metadata (optional when authored in YAML/JSON)
    feature_names: tuple[str, ...] = ()
    obs_dim: int | None = Field(default=None, ge=1)
    git_commit: str | None = None
    package_versions: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _infer_legacy_feature_set(cls, data: Any) -> Any:
        """Infer ``feature_set='v1'`` for legacy 40-dim sub-daily env_config.json dicts."""
        if not isinstance(data, dict) or data.get("feature_set") is not None:
            return data

        raw_dt = data.get("dt")
        if raw_dt is None and isinstance(data.get("gbm_kwargs"), dict):
            raw_dt = data["gbm_kwargs"].get("dt")
        try:
            is_subdaily = raw_dt is not None and float(raw_dt) < 1.0
        except (TypeError, ValueError):
            is_subdaily = False

        if not is_subdaily:
            return data

        inferred_v1 = False
        raw_names = data.get("feature_names")
        if raw_names:
            inferred_v1 = "norm_log_ret_200d" not in set(raw_names)
        elif data.get("obs_dim") is not None:
            expected_v1_dim = 43 if bool(data.get("include_sunk_cost_features")) else 40
            try:
                inferred_v1 = int(data["obs_dim"]) == expected_v1_dim
            except (TypeError, ValueError):
                inferred_v1 = False

        if inferred_v1:
            return {**data, "feature_set": "v1"}
        return data

    @field_validator("scenarios", mode="before")
    @classmethod
    def _normalize_scenarios(cls, value: Any) -> tuple[str, ...]:
        """Default empty/None scenarios to all GBM presets and validate names."""
        if value is None:
            return tuple(GBM_SCENARIOS.keys())
        if isinstance(value, str):
            items = tuple(s.strip() for s in value.split(",") if s.strip())
        else:
            items = tuple(value)
        if not items:
            return tuple(GBM_SCENARIOS.keys())
        unknown = [s for s in items if s not in GBM_SCENARIOS]
        if unknown:
            raise ValueError(
                f"Unknown GBM scenario(s): {unknown}. "
                f"Available: {sorted(GBM_SCENARIOS.keys())}."
            )
        return items

    @field_validator("reward_fn", mode="before")
    @classmethod
    def _validate_reward_fn(cls, value: Any) -> str:
        """Accept either a registered reward function name or callable."""
        name = _callable_to_name(value)
        if not isinstance(name, str) or name not in REWARD_FN_REGISTRY:
            raise ValueError(
                f"Unknown reward_fn {name!r}. "
                f"Available: {sorted(REWARD_FN_REGISTRY.keys())}."
            )
        return name

    @field_validator("success_fn", mode="before")
    @classmethod
    def _validate_success_fn(cls, value: Any) -> str:
        """Accept either a registered success function name or callable."""
        name = _callable_to_name(value)
        if not isinstance(name, str) or name not in SUCCESS_FN_NAMES:
            raise ValueError(
                f"Unknown success_fn {name!r}. "
                f"Available: {sorted(SUCCESS_FN_NAMES)}."
            )
        return name

    @field_validator("feature_names", mode="before")
    @classmethod
    def _normalize_feature_names(cls, value: Any) -> tuple[str, ...]:
        """Coerce None or sequence feature names into a tuple of strings."""
        if value is None:
            return ()
        return tuple(str(name) for name in value)

    @field_validator("package_versions", mode="before")
    @classmethod
    def _normalize_package_versions(cls, value: Any) -> dict[str, str]:
        """Coerce None into an empty dict."""
        if value is None:
            return {}
        return dict(value)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> EnvConfig:
        """Enforce cross-field invariants on feature windows."""
        if self.zscore_window < self.log_ret_window:
            raise ValueError(
                f"zscore_window ({self.zscore_window}) must be >= "
                f"log_ret_window ({self.log_ret_window})."
            )
        return self

    @property
    def resolved_dt(self) -> float | None:
        """Return explicit ``dt``, falling back to ``gbm_kwargs['dt']`` if present."""
        if self.dt is not None:
            return float(self.dt)
        if self.gbm_kwargs is not None and self.gbm_kwargs.get("dt") is not None:
            return float(self.gbm_kwargs["dt"])
        return None

    @property
    def resolved_gbm_kwargs(self) -> dict[str, Any] | None:
        """Return a copy of ``gbm_kwargs``, backfilling ``dt`` if set top-level."""
        if self.gbm_kwargs is not None:
            return dict(self.gbm_kwargs)
        if self.dt is not None:
            return {"dt": float(self.dt)}
        return None

    def resolve_reward_fn(self) -> RewardFn:
        """Resolve ``reward_fn`` name to its callable implementation."""
        return REWARD_FN_REGISTRY[self.reward_fn]

    def resolve_success_fn(self) -> SuccessFn:
        """Resolve ``success_fn`` name to its callable implementation."""
        return _get_success_fn_registry()[self.success_fn]

    def with_runtime_metadata(
        self,
        *,
        feature_names: Sequence[str],
        obs_dim: int,
        git_commit: str | None = None,
        package_versions: dict[str, str] | None = None,
    ) -> EnvConfig:
        """Return a copy populated with runtime observation & provenance metadata."""
        updates: dict[str, Any] = {
            "dt": self.resolved_dt,
            "feature_names": tuple(feature_names),
            "obs_dim": int(obs_dim),
        }
        if git_commit is not None:
            updates["git_commit"] = git_commit
        if package_versions is not None:
            updates["package_versions"] = dict(package_versions)
        return self.model_copy(update=updates)

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary matching ``env_config.json``."""
        data = self.model_dump(mode="json")
        data["dt"] = self.resolved_dt
        return data

    @classmethod
    def ensure(cls, config: EnvConfig | dict[str, Any]) -> EnvConfig:
        """Return ``config`` as a validated ``EnvConfig`` instance."""
        if isinstance(config, cls):
            return config
        return cls.model_validate(config)


class PPOConfig(BaseModel):
    """Schema-validated MaskablePPO hyperparameters and annealing schedules."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy: str = "MlpPolicy"
    policy_kwargs: dict[str, Any] = Field(
        default_factory=lambda: {"net_arch": {"pi": [256, 128], "vf": [256, 128]}}
    )
    gamma: float = Field(default=0.994, gt=0.0, le=1.0)
    gae_lambda: float = Field(default=0.95, ge=0.0, le=1.0)
    initial_lr: float = Field(default=3e-4, gt=0.0)
    final_lr: float = Field(default=5e-6, ge=0.0)
    initial_ent_coef: float = Field(default=0.015, ge=0.0)
    final_ent_coef: float = Field(default=0.0005, ge=0.0)
    batch_size: int = Field(default=256, ge=1)
    n_epochs: int = Field(default=10, ge=1)
    n_steps: int = Field(default=2048, ge=1)


class EvalConfig(BaseModel):
    """Schema-validated periodic validation and batched evaluation settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    eval_every_n_episodes: int = Field(default=100, ge=1)
    eval_n_episodes: int = Field(default=30, ge=1)
    eval_seed: int = 1001
    eval_batch_size: int | None = Field(default=None, ge=1)


def _default_training_env_config() -> EnvConfig:
    """Return the default 1-minute / 4-hour cadence training environment config."""
    return EnvConfig(
        decision_interval_steps=240,
        gbm_kwargs={"dt": DT_MINUTE, "duration_days": 565},
        dt=DT_MINUTE,
    )


class TrainingConfig(BaseModel):
    """Top-level schema-validated training configuration loaded from YAML or JSON."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    env: EnvConfig = Field(default_factory=_default_training_env_config)
    ppo: PPOConfig = Field(default_factory=PPOConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    envs_per_scenario: int = Field(default=2, ge=1)
    num_episodes_to_train: int = Field(default=8000, ge=1)
    log_dir: Path = Path("logs")
    model_save_path: Path = Path("maskable_ppo_crypto_trader")
    vec_normalize_path: Path = Path("vec_normalize.pkl")

    @classmethod
    def from_file(cls, path: str | Path) -> TrainingConfig:
        """Load and validate a ``TrainingConfig`` from a ``.yaml``, ``.yml``, or ``.json`` file.

        Args:
            path: Path to the configuration file.

        Returns:
            Validated ``TrainingConfig`` instance.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            TypeError: If the file contents are not a key-value mapping.
            ValueError: If the file extension is unsupported.
        """
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        suffix = config_path.suffix.lower()
        raw_text = config_path.read_text(encoding="utf-8")
        if suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(raw_text)
        elif suffix == ".json":
            data = json.loads(raw_text)
        else:
            raise ValueError(
                f"Unsupported config file extension {suffix!r}; "
                "expected '.yaml', '.yml', or '.json'."
            )

        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise TypeError(
                f"Configuration file must contain a mapping, got {type(data).__name__}."
            )
        return cls.model_validate(data)

    def to_file(self, path: str | Path) -> None:
        """Serialize this configuration to a ``.yaml``, ``.yml``, or ``.json`` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        payload = self.model_dump(mode="json")
        if suffix in {".yaml", ".yml"}:
            out_path.write_text(
                yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
            )
        elif suffix == ".json":
            out_path.write_text(
                json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
            )
        else:
            raise ValueError(
                f"Unsupported config file extension {suffix!r}; "
                "expected '.yaml', '.yml', or '.json'."
            )

    def to_mlflow_params(
        self,
        *,
        episode_length: int,
        eval_freq: int,
        total_timesteps_estimate: int,
        reset_num_timesteps: bool,
        resumed_from_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Build a flat dictionary of MLflow-compatible run parameters."""
        params: dict[str, Any] = {
            "algorithm": "MaskablePPO",
            "policy": self.ppo.policy,
            "policy_kwargs": json.dumps(self.ppo.policy_kwargs),
            "learning_rate_initial": self.ppo.initial_lr,
            "learning_rate_final": self.ppo.final_lr,
            "ent_coef_initial": self.ppo.initial_ent_coef,
            "ent_coef_final": self.ppo.final_ent_coef,
            "n_steps": self.ppo.n_steps,
            "batch_size": self.ppo.batch_size,
            "n_epochs": self.ppo.n_epochs,
            "gamma": self.ppo.gamma,
            "gae_lambda": self.ppo.gae_lambda,
            "scenarios": ",".join(self.env.scenarios),
            "envs_per_scenario": self.envs_per_scenario,
            "decision_interval_steps": self.env.decision_interval_steps,
            "episode_length": episode_length,
            "num_episodes_to_train": self.num_episodes_to_train,
            "total_timesteps_estimate": total_timesteps_estimate,
            "eval_every_n_episodes": self.eval.eval_every_n_episodes,
            "eval_n_episodes": self.eval.eval_n_episodes,
            "eval_freq": eval_freq,
            "eval_seed": self.eval.eval_seed,
            "gbm_kwargs": json.dumps(self.env.resolved_gbm_kwargs),
            "initial_balance": self.env.initial_balance,
            "transaction_fee_percent": self.env.transaction_fee_percent,
            "log_ret_window": self.env.log_ret_window,
            "zscore_window": self.env.zscore_window,
            "include_sunk_cost_features": self.env.include_sunk_cost_features,
            "feature_set": self.env.feature_set,
            "obs_dim": self.env.obs_dim,
            "reward_fn": self.env.reward_fn,
            "success_fn": self.env.success_fn,
            "git_commit": self.env.git_commit or "unknown",
            "reset_num_timesteps": reset_num_timesteps,
        }
        if resumed_from_run_id is not None:
            params["resumed_from_run_id"] = resumed_from_run_id
        return params


__all__ = [
    "REWARD_FN_REGISTRY",
    "SUCCESS_FN_NAMES",
    "EnvConfig",
    "EvalConfig",
    "PPOConfig",
    "TrainingConfig",
]
