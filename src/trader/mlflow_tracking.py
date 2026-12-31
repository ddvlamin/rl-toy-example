"""MLflow experiment tracking, SB3 logger adapter, and registerable pyfunc bundle."""

from __future__ import annotations

import importlib.metadata
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
from gymnasium import spaces
from mlflow.models.model import ModelInfo
from sb3_contrib import MaskablePPO
from stable_baselines3.common.logger import KVWriter
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from trader.environment import (
    CryptoTraderEnv,
    SuccessFn,
    success_vs_buy_and_hold,
    success_vs_gross_buy_and_hold,
    success_vs_initial_balance,
)
from trader.rewards import (
    RewardFn,
    reward_baseline_delta,
    reward_hybrid_terminal_excess,
    reward_realized_trade,
    reward_step_excess_log_return,
    reward_step_excess_return,
    reward_vs_baseline_ratio,
)

logger = logging.getLogger(__name__)

DEFAULT_MLFLOW_TRACKING_URI: str = "http://127.0.0.1:5000"
DEFAULT_MLFLOW_EXPERIMENT_NAME: str = "cryptotrader"
MODEL_ARTIFACT_NAME: str = "model"

TRAJECTORY_COLUMNS: tuple[str, ...] = (
    "step",
    "price",
    "action",
    "balance",
    "crypto_holdings",
    "portfolio_value",
    "baseline_value",
)

REWARD_FN_REGISTRY: dict[str, RewardFn] = {
    "reward_realized_trade": reward_realized_trade,
    "reward_step_excess_return": reward_step_excess_return,
    "reward_step_excess_log_return": reward_step_excess_log_return,
    "reward_hybrid_terminal_excess": reward_hybrid_terminal_excess,
    "reward_baseline_delta": reward_baseline_delta,
    "reward_vs_baseline_ratio": reward_vs_baseline_ratio,
}

SUCCESS_FN_REGISTRY: dict[str, SuccessFn] = {
    "success_vs_buy_and_hold": success_vs_buy_and_hold,
    "success_vs_gross_buy_and_hold": success_vs_gross_buy_and_hold,
    "success_vs_initial_balance": success_vs_initial_balance,
}

_TRACKED_PACKAGES: tuple[str, ...] = (
    "cryptotrader",
    "mlflow",
    "sb3-contrib",
    "stable-baselines3",
    "gymnasium",
    "torch",
    "numpy",
    "pandas",
)


def is_mlflow_enabled() -> bool:
    """Return True unless ``MLFLOW_ENABLED`` is explicitly disabled."""
    raw = os.getenv("MLFLOW_ENABLED", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def get_tracking_uri(tracking_uri: str | None = None) -> str:
    """Resolve the MLflow tracking URI from argument or environment."""
    if tracking_uri:
        return tracking_uri
    return os.getenv("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW_TRACKING_URI)


def get_experiment_name(experiment_name: str | None = None) -> str:
    """Resolve the MLflow experiment name from argument or environment."""
    if experiment_name:
        return experiment_name
    return os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_MLFLOW_EXPERIMENT_NAME)


def configure_mlflow(
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
) -> tuple[str, str]:
    """Configure MLflow tracking URI and active experiment.

    Args:
        tracking_uri: Optional override for ``MLFLOW_TRACKING_URI``.
        experiment_name: Optional override for ``MLFLOW_EXPERIMENT_NAME``.

    Returns:
        Tuple ``(resolved_tracking_uri, resolved_experiment_name)``.
    """
    uri = get_tracking_uri(tracking_uri)
    exp = get_experiment_name(experiment_name)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(exp)
    return uri, exp


def get_git_commit() -> str:
    """Return current Git HEAD commit SHA, or ``'unknown'`` if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def get_package_versions() -> dict[str, str]:
    """Collect installed versions of key ML/RL packages for reproducibility."""
    versions: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _callable_name(fn_or_name: str | Callable[..., Any]) -> str:
    """Return a stable string identifier for a reward or success callable."""
    if isinstance(fn_or_name, str):
        return fn_or_name
    return getattr(fn_or_name, "__name__", str(fn_or_name))


def build_env_config(
    *,
    dt: float | None,
    decision_interval_steps: int,
    log_ret_window: int,
    zscore_window: int,
    include_sunk_cost_features: bool,
    transaction_fee_percent: float,
    initial_balance: float,
    feature_names: Sequence[str],
    obs_dim: int,
    reward_fn: str | Callable[..., Any] = reward_step_excess_log_return,
    success_fn: str | Callable[..., Any] = success_vs_buy_and_hold,
    scenarios: Sequence[str] = (),
    gbm_kwargs: dict[str, Any] | None = None,
    git_commit: str | None = None,
    package_versions: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable environment & feature configuration dictionary.

    Args:
        dt: Time step size in days (or ``None`` for daily default).
        decision_interval_steps: Underlying ticks advanced per agent decision.
        log_ret_window: Lookback horizon ``k`` for rolling log returns.
        zscore_window: Trailing estimation window ``W`` for feature scaling.
        include_sunk_cost_features: Whether sunk-cost features are included.
        transaction_fee_percent: Proportional per-side trading fee.
        initial_balance: Starting fiat balance.
        feature_names: Ordered observation feature names.
        obs_dim: Observation vector dimensionality.
        reward_fn: Reward function callable or registry name.
        success_fn: Success criterion callable or registry name.
        scenarios: Scenario keys used during training.
        gbm_kwargs: Optional GBM generator keyword arguments.
        git_commit: Optional Git commit SHA (defaults to current HEAD).
        package_versions: Optional package version mapping.

    Returns:
        Dictionary suitable for serialization as ``env_config.json``.
    """
    return {
        "dt": float(dt) if dt is not None else None,
        "decision_interval_steps": int(decision_interval_steps),
        "log_ret_window": int(log_ret_window),
        "zscore_window": int(zscore_window),
        "include_sunk_cost_features": bool(include_sunk_cost_features),
        "transaction_fee_percent": float(transaction_fee_percent),
        "initial_balance": float(initial_balance),
        "feature_names": list(feature_names),
        "obs_dim": int(obs_dim),
        "reward_fn": _callable_name(reward_fn),
        "success_fn": _callable_name(success_fn),
        "scenarios": list(scenarios),
        "gbm_kwargs": dict(gbm_kwargs) if gbm_kwargs is not None else None,
        "git_commit": git_commit if git_commit is not None else get_git_commit(),
        "package_versions": (
            dict(package_versions)
            if package_versions is not None
            else get_package_versions()
        ),
    }


def build_inference_env(
    crypto_prices: Sequence[float] | np.ndarray | pd.Series,
    env_config: dict[str, Any],
) -> CryptoTraderEnv:
    """Construct a ``CryptoTraderEnv`` matching a saved ``env_config`` spec.

    Args:
        crypto_prices: 1D sequence of strictly positive asset prices.
        env_config: Environment specification dictionary from ``env_config.json``.

    Returns:
        Configured ``CryptoTraderEnv`` ready for deterministic rollout.
    """
    prices = np.asarray(crypto_prices, dtype=np.float64)
    gbm_kwargs = env_config.get("gbm_kwargs") or {}
    dt_val = env_config.get("dt")
    if dt_val is None and isinstance(gbm_kwargs, dict):
        dt_val = gbm_kwargs.get("dt")

    reward_key = str(env_config.get("reward_fn", "reward_step_excess_log_return"))
    success_key = str(env_config.get("success_fn", "success_vs_buy_and_hold"))
    reward_fn = REWARD_FN_REGISTRY.get(reward_key, reward_step_excess_log_return)
    success_fn = SUCCESS_FN_REGISTRY.get(success_key, success_vs_buy_and_hold)

    return CryptoTraderEnv(
        initial_balance=float(env_config.get("initial_balance", 1000.0)),
        crypto_prices=prices,
        transaction_fee_percent=float(env_config.get("transaction_fee_percent", 0.005)),
        log_ret_window=int(env_config.get("log_ret_window", 10)),
        zscore_window=int(env_config.get("zscore_window", 60)),
        target_profit=0.0,
        below_target_penalty=0.0,
        buy_above_last_sell_penalty=0.0,
        holding_penalty=0.0,
        reward_fn=reward_fn,
        success_fn=success_fn,
        include_sunk_cost_features=bool(
            env_config.get("include_sunk_cost_features", False)
        ),
        dt=float(dt_val) if dt_val is not None else None,
        decision_interval_steps=int(env_config.get("decision_interval_steps", 1)),
    )


def _extract_price_array(
    model_input: pd.DataFrame | pd.Series | np.ndarray | Sequence[float],
) -> np.ndarray:
    """Extract a 1D float64 price array from DataFrame, Series, or array input."""
    if isinstance(model_input, pd.DataFrame):
        for col in ("close_eur", "price", "close"):
            if col in model_input.columns:
                arr = model_input[col].to_numpy(dtype=np.float64)
                break
        else:
            if model_input.shape[1] == 1:
                arr = model_input.iloc[:, 0].to_numpy(dtype=np.float64)
            else:
                raise ValueError(
                    "DataFrame input must contain a 'close_eur', 'price', or 'close' "
                    f"column (or a single column), got {list(model_input.columns)}."
                )
    else:
        arr = np.asarray(model_input, dtype=np.float64)

    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"Expected non-empty 1D price series, got shape {arr.shape}."
        )
    return arr


class _SpaceStubEnv(gym.Env[np.ndarray, int]):
    """Minimal Gym environment used solely to reconstruct frozen VecNormalize stats."""

    def __init__(self, obs_dim: int) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed, options=options)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        del action
        return (
            np.zeros(self.observation_space.shape, dtype=np.float32),
            0.0,
            True,
            False,
            {},
        )


class CryptoTraderPyFuncModel(mlflow.pyfunc.PythonModel):
    """Self-contained MLflow ``PythonModel`` bundling policy, VecNormalize, and config."""

    def __init__(self) -> None:
        """Initialize empty model slots populated by ``load_context``."""
        self.model: MaskablePPO | None = None
        self.vec_normalize: VecNormalize | None = None
        self.env_config: dict[str, Any] = {}
        self.artifact_paths: dict[str, Path] = {}

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        """Load policy checkpoint, frozen VecNormalize stats, and env config."""
        self.artifact_paths = {k: Path(v) for k, v in context.artifacts.items()}
        config_path = Path(context.artifacts["env_config"])
        self.env_config = json.loads(config_path.read_text(encoding="utf-8"))
        self.model = MaskablePPO.load(context.artifacts["model_zip"])

        vec_path = context.artifacts.get("vec_normalize")
        if vec_path is not None and Path(vec_path).exists():
            obs_dim = int(
                self.env_config.get(
                    "obs_dim", int(self.model.observation_space.shape[0])
                )
            )
            stub_vec = DummyVecEnv([lambda: _SpaceStubEnv(obs_dim)])
            try:
                vec_norm = VecNormalize.load(str(vec_path), stub_vec)
            except AssertionError as exc:
                stub_vec.close()
                raise ValueError(
                    f"Observation dimension mismatch loading VecNormalize for obs_dim={obs_dim}: {exc}"
                ) from exc
            vec_norm.training = False
            vec_norm.norm_reward = False
            self.vec_normalize = vec_norm
        else:
            self.vec_normalize = None

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame | pd.Series | np.ndarray | Sequence[float],
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Run a full deterministic masked rollout over an input price series.

        Args:
            context: MLflow pyfunc model context.
            model_input: Price series as a DataFrame (``close_eur``/``price``/``close``
                or single column) or 1D array/sequence.
            params: Optional unused MLflow inference parameters.

        Returns:
            Trajectory DataFrame with columns ``step``, ``price``, ``action``,
            ``balance``, ``crypto_holdings``, ``portfolio_value``, ``baseline_value``.
        """
        del context, params
        if self.model is None:
            raise RuntimeError("Model is not loaded; ensure load_context ran.")

        prices = _extract_price_array(model_input)
        env = build_inference_env(prices, self.env_config)
        obs, _ = env.reset()
        terminated = False
        truncated = False
        rows: list[dict[str, Any]] = []

        while not (terminated or truncated):
            if self.vec_normalize is not None and self.vec_normalize.norm_obs:
                model_obs = self.vec_normalize.normalize_obs(obs)
            else:
                model_obs = obs
            masks = env.action_masks()
            action, _ = self.model.predict(
                model_obs, deterministic=True, action_masks=masks
            )
            act = int(action)
            obs, _, terminated, truncated, info = env.step(act)
            rows.append(
                {
                    "step": int(info["step"]),
                    "price": float(info["current_price"]),
                    "action": act,
                    "balance": float(info["balance"]),
                    "crypto_holdings": float(info["crypto_holdings"]),
                    "portfolio_value": float(info["portfolio_value"]),
                    "baseline_value": float(info["baseline_value"]),
                }
            )

        return pd.DataFrame(rows, columns=list(TRAJECTORY_COLUMNS))


class MLflowOutputFormat(KVWriter):
    """Stable-Baselines3 ``KVWriter`` streaming scalar metrics to the active MLflow run."""

    def write(
        self,
        key_values: dict[str, Any],
        key_excluded: dict[str, tuple[str, ...]],
        step: int = 0,
    ) -> None:
        """Log finite scalar SB3 metrics to MLflow keyed by training timestep."""
        if mlflow.active_run() is None:
            return

        metrics: dict[str, float] = {}
        for key, value in key_values.items():
            excluded = key_excluded.get(key)
            if excluded is not None and "mlflow" in excluded:
                continue
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float, np.integer, np.floating)):
                numeric = float(value)
                if math.isfinite(numeric):
                    metrics[key] = numeric

        if metrics:
            mlflow.log_metrics(metrics, step=int(step))

    def close(self) -> None:
        """No-op close; MLflow run lifecycle is managed by the caller."""


def log_model_bundle(
    model_zip_path: str | Path,
    env_config: dict[str, Any],
    vec_normalize_path: str | Path | None = None,
    *,
    artifact_path: str = MODEL_ARTIFACT_NAME,
    registered_model_name: str | None = None,
) -> ModelInfo:
    """Log a registerable ``CryptoTraderPyFuncModel`` bundle to the active MLflow run.

    Args:
        model_zip_path: Path to the saved ``MaskablePPO`` ``.zip`` checkpoint.
        env_config: Environment and feature configuration dictionary.
        vec_normalize_path: Optional path to the matching ``VecNormalize`` pickle.
        artifact_path: MLflow logged model name/path (default ``"model"``).
        registered_model_name: Optional MLflow Model Registry name.

    Returns:
        MLflow ``ModelInfo`` metadata for the logged model.
    """
    model_path = Path(model_zip_path)
    if not model_path.exists() and model_path.with_suffix(".zip").exists():
        model_path = model_path.with_suffix(".zip")
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        config_file = Path(tmp_dir) / "env_config.json"
        config_file.write_text(
            json.dumps(env_config, indent=2, sort_keys=True), encoding="utf-8"
        )
        artifacts: dict[str, str] = {
            "model_zip": str(model_path.resolve()),
            "env_config": str(config_file.resolve()),
        }
        if vec_normalize_path is not None:
            vec_path = Path(vec_normalize_path)
            if vec_path.exists():
                artifacts["vec_normalize"] = str(vec_path.resolve())

        return mlflow.pyfunc.log_model(
            name=artifact_path,
            python_model=CryptoTraderPyFuncModel(),
            artifacts=artifacts,
            registered_model_name=registered_model_name,
            pip_requirements=[
                "mlflow",
                "sb3-contrib",
                "stable-baselines3",
                "gymnasium",
                "numpy",
                "pandas",
            ],
        )


def load_model_bundle(
    run_id: str,
    tracking_uri: str | None = None,
    *,
    artifact_path: str = MODEL_ARTIFACT_NAME,
) -> tuple[MaskablePPO, VecNormalize | None, dict[str, Any]]:
    """Load and unwrap ``(model, vec_normalize, env_config)`` from an MLflow run.

    Args:
        run_id: MLflow run ID containing the logged model bundle.
        tracking_uri: Optional MLflow tracking URI override.
        artifact_path: Logged model path within the run (default ``"model"``).

    Returns:
        Tuple ``(model, vec_normalize, env_config)`` ready for evaluation or analysis.
    """
    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)
    else:
        mlflow.set_tracking_uri(get_tracking_uri())

    pyfunc_model = mlflow.pyfunc.load_model(f"runs:/{run_id}/{artifact_path}")
    python_model = pyfunc_model.unwrap_python_model()
    if not isinstance(python_model, CryptoTraderPyFuncModel):
        raise TypeError(
            f"Expected CryptoTraderPyFuncModel, got {type(python_model).__name__}."
        )
    if python_model.model is None:
        raise RuntimeError("Loaded CryptoTraderPyFuncModel has no underlying policy.")
    return python_model.model, python_model.vec_normalize, dict(python_model.env_config)


def download_model_bundle_artifacts(
    run_id: str,
    dst_dir: str | Path,
    tracking_uri: str | None = None,
    *,
    artifact_path: str = MODEL_ARTIFACT_NAME,
) -> tuple[Path, Path | None, dict[str, Any]]:
    """Copy a logged MLflow model bundle's raw artifacts into ``dst_dir``.

    Args:
        run_id: MLflow run ID containing the logged ``pyfunc`` model bundle.
        dst_dir: Local directory where ``maskable_ppo_crypto_trader.zip`` and
            optional ``vec_normalize.pkl`` will be copied.
        tracking_uri: Optional MLflow tracking URI override.
        artifact_path: Logged model path within the run (default ``"model"``).

    Returns:
        Tuple ``(model_zip_path, vec_normalize_path_or_none, env_config)``.

    Raises:
        FileNotFoundError: If the model checkpoint artifact is missing.
        TypeError: If the logged model is not a ``CryptoTraderPyFuncModel``.
    """
    if tracking_uri is not None:
        mlflow.set_tracking_uri(tracking_uri)
    else:
        mlflow.set_tracking_uri(get_tracking_uri())

    pyfunc_model = mlflow.pyfunc.load_model(f"runs:/{run_id}/{artifact_path}")
    python_model = pyfunc_model.unwrap_python_model()
    if not isinstance(python_model, CryptoTraderPyFuncModel):
        raise TypeError(
            f"Expected CryptoTraderPyFuncModel, got {type(python_model).__name__}."
        )

    try:
        raw_artifacts: dict[str, Path] = {}
        stored_paths = getattr(python_model, "artifact_paths", None)
        if stored_paths:
            raw_artifacts = {k: Path(v) for k, v in stored_paths.items()}
        else:
            impl = getattr(pyfunc_model, "_model_impl", None)
            ctx = getattr(impl, "context", None)
            if ctx is not None and getattr(ctx, "artifacts", None):
                raw_artifacts = {k: Path(v) for k, v in ctx.artifacts.items()}

        model_src = raw_artifacts.get("model_zip")
        if model_src is None or not model_src.exists():
            raise FileNotFoundError(
                f"Model checkpoint artifact 'model_zip' not found in MLflow run {run_id}."
            )

        out_dir = Path(dst_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        model_dst = out_dir / "maskable_ppo_crypto_trader.zip"
        shutil.copy2(model_src, model_dst)

        vec_dst: Path | None = None
        vec_src = raw_artifacts.get("vec_normalize")
        if vec_src is not None and vec_src.exists():
            vec_dst = out_dir / "vec_normalize.pkl"
            shutil.copy2(vec_src, vec_dst)

        return model_dst, vec_dst, dict(python_model.env_config)
    finally:
        if python_model.vec_normalize is not None:
            python_model.vec_normalize.close()


def _parse_optional_float(raw: Any) -> float | None:
    """Parse a finite float from a metric or MLflow param string, or return None."""
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def get_run_resume_schedule_state(
    run_id: str,
    tracking_uri: str | None = None,
) -> tuple[float | None, float | None]:
    """Fetch a parent MLflow run's ending learning rate and entropy coefficient.

    Prefers the latest logged scalar metric (``train/learning_rate``,
    ``train/ent_coef``) and falls back to the logged schedule endpoints
    (``learning_rate_final``, ``ent_coef_final``).

    Args:
        run_id: Parent MLflow run ID.
        tracking_uri: Optional MLflow tracking URI override.

    Returns:
        Tuple ``(ending_lr, ending_ent_coef)`` where either element may be ``None``
        if unavailable in the parent run.
    """
    client = mlflow.tracking.MlflowClient(tracking_uri=get_tracking_uri(tracking_uri))
    run = client.get_run(run_id)
    params = run.data.params

    end_lr: float | None = None
    lr_history = client.get_metric_history(run_id, "train/learning_rate")
    if lr_history:
        latest_lr = max(lr_history, key=lambda m: (m.step, m.timestamp))
        end_lr = _parse_optional_float(latest_lr.value)
    if end_lr is None:
        end_lr = _parse_optional_float(params.get("learning_rate_final"))

    end_ent: float | None = None
    ent_history = client.get_metric_history(run_id, "train/ent_coef")
    if ent_history:
        latest_ent = max(ent_history, key=lambda m: (m.step, m.timestamp))
        end_ent = _parse_optional_float(latest_ent.value)
    if end_ent is None:
        end_ent = _parse_optional_float(params.get("ent_coef_final"))

    return end_lr, end_ent
