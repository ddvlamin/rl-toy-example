"""Evaluation utilities and CLI for a trained MaskablePPO cryptocurrency agent."""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, VecNormalize

from trader.environment import (
    SUCCESS_REL_TOL,
    Actions,
    CryptoTraderEnv,
    success_vs_buy_and_hold,
)
from trader.mlflow_tracking import load_model_bundle
from trader.random_walk import GBM_SCENARIOS, generate_gbm_regimes
from trader.rewards import reward_step_excess_log_return

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH: Path = Path("maskable_ppo_crypto_trader.zip")
DEFAULT_VEC_NORMALIZE_PATH: Path = Path("vec_normalize.pkl")


def _load_frozen_vec_normalize(
    stats_path: str | Path,
    sample_env: CryptoTraderEnv,
) -> VecNormalize:
    """Load saved VecNormalize statistics in frozen evaluation mode.

    Args:
        stats_path: Path to a serialized ``VecNormalize`` pickle file.
        sample_env: Representative ``CryptoTraderEnv`` matching observation shape.

    Returns:
        Frozen ``VecNormalize`` wrapper (``training=False``, ``norm_reward=False``).
    """
    dummy_env = DummyVecEnv([lambda: sample_env])
    vec_norm = VecNormalize.load(str(stats_path), dummy_env)
    vec_norm.training = False
    vec_norm.norm_reward = False
    return vec_norm


def evaluate_scenarios_batch(
    policy: MaskablePPO,
    scenarios: Sequence[str] | None = None,
    n_episodes: int = 100,
    seed: int = 42,
    *,
    initial_balance: float = 1000.0,
    transaction_fee_percent: float = 0.005,
    log_ret_window: int = 10,
    zscore_window: int = 60,
    include_sunk_cost_features: bool = False,
    gbm_kwargs: dict[str, Any] | None = None,
    decision_interval_steps: int = 1,
    eval_batch_size: int | None = None,
    vec_normalize: VecNormalize | None = None,
    vec_normalize_path: str | Path | None = None,
) -> pd.DataFrame:
    """Run batched deterministic evaluation across GBM market scenarios.

    Args:
        policy: Trained ``MaskablePPO`` policy.
        scenarios: Scenario names from ``GBM_SCENARIOS`` (defaults to all four).
        n_episodes: Number of independent simulated episodes per scenario.
        seed: Base random seed for reproducible GBM trajectory generation.
        initial_balance: Starting fiat balance per episode.
        transaction_fee_percent: Proportional per-side trading fee.
        log_ret_window: Lookback horizon ``k`` for rolling normalized log returns.
        zscore_window: Trailing estimation window ``W`` for price features.
        include_sunk_cost_features: Whether observations include sunk-cost features.
        gbm_kwargs: Optional overrides forwarded to ``generate_gbm_regimes``
            (e.g. ``dt``, ``duration_days``, ``total_steps``); if ``"dt"`` is
            present, it is also passed to ``CryptoTraderEnv`` so feature
            resolution matches the simulated series.
        vec_normalize: Optional live ``VecNormalize`` instance whose ``obs_rms``
            is used (without mutation) to normalize observations.
        vec_normalize_path: Optional path to a saved ``VecNormalize`` pickle file,
            used when ``vec_normalize`` is ``None`` and the path exists.

    Returns:
        DataFrame with one row per simulated episode across all scenarios.
    """
    scenario_list = (
        tuple(GBM_SCENARIOS.keys()) if scenarios is None else tuple(scenarios)
    )
    rng = np.random.default_rng(seed)
    loaded_norm: VecNormalize | None = vec_normalize
    owns_loaded_norm = False

    extra_gbm_kwargs = dict(gbm_kwargs) if gbm_kwargs is not None else {}
    eval_dt = extra_gbm_kwargs.get("dt")
    if eval_batch_size is not None:
        if eval_batch_size < 1:
            raise ValueError(f"eval_batch_size must be >= 1, got {eval_batch_size}.")
        chunk_size = int(eval_batch_size)
    elif eval_dt is not None and float(eval_dt) < 1.0:
        # Sub-daily 1-year feature matrices are ~78 MiB each; evaluate 1 episode at a
        # time by default to avoid OOM on memory-constrained hosts.
        chunk_size = 1
    else:
        chunk_size = max(int(n_episodes), 1)

    rows: list[dict[str, Any]] = []
    try:
        for scenario_name in scenario_list:
            scenario_params = {**GBM_SCENARIOS[scenario_name], **extra_gbm_kwargs}
            for batch_start in range(0, n_episodes, chunk_size):
                batch_count = min(chunk_size, n_episodes - batch_start)
                envs: list[CryptoTraderEnv] = [
                    CryptoTraderEnv(
                        initial_balance=initial_balance,
                        crypto_prices=generate_gbm_regimes(**scenario_params, seed=rng)[
                            "close_eur"
                        ].to_numpy(),
                        transaction_fee_percent=transaction_fee_percent,
                        log_ret_window=log_ret_window,
                        zscore_window=zscore_window,
                        target_profit=0.0,
                        below_target_penalty=0.0,
                        buy_above_last_sell_penalty=0.0,
                        holding_penalty=0.0,
                        reward_fn=reward_step_excess_log_return,
                        success_fn=success_vs_buy_and_hold,
                        include_sunk_cost_features=include_sunk_cost_features,
                        dt=eval_dt,
                        decision_interval_steps=decision_interval_steps,
                    )
                    for _ in range(batch_count)
                ]

                if (
                    loaded_norm is None
                    and vec_normalize_path is not None
                    and Path(vec_normalize_path).exists()
                ):
                    loaded_norm = _load_frozen_vec_normalize(
                        vec_normalize_path, envs[0]
                    )
                    owns_loaded_norm = True

                obs_batch = np.stack([env.reset()[0] for env in envs], axis=0)
                active = np.ones(batch_count, dtype=bool)
                trade_counts = np.zeros(batch_count, dtype=np.int64)
                in_pos_steps = np.zeros(batch_count, dtype=np.int64)
                total_steps = np.zeros(batch_count, dtype=np.int64)
                terminal_infos: list[dict[str, float]] = [
                    {} for _ in range(batch_count)
                ]

                while np.any(active):
                    active_indices = np.flatnonzero(active)
                    active_obs = obs_batch[active_indices]
                    if loaded_norm is not None and loaded_norm.norm_obs:
                        model_obs = loaded_norm.normalize_obs(active_obs)
                    else:
                        model_obs = active_obs
                    masks = np.stack(
                        [envs[idx].action_masks() for idx in active_indices], axis=0
                    )
                    actions, _ = policy.predict(
                        model_obs, deterministic=True, action_masks=masks
                    )

                    for local_idx, env_idx in enumerate(active_indices):
                        env = envs[int(env_idx)]
                        was_in_pos = env.crypto_holdings > 0.0
                        in_pos_steps[int(env_idx)] += int(was_in_pos)
                        total_steps[int(env_idx)] += 1
                        act = int(actions[local_idx])
                        if (act == int(Actions.Buy) and not was_in_pos) or (
                            act == int(Actions.Sell) and was_in_pos
                        ):
                            trade_counts[int(env_idx)] += 1

                        next_obs, _, terminated, truncated, info = env.step(act)
                        obs_batch[int(env_idx)] = next_obs
                        if terminated or truncated:
                            active[int(env_idx)] = False
                            terminal_infos[int(env_idx)] = {
                                "model_final_value": float(info["portfolio_value"]),
                                "buy_and_hold_final_value": float(
                                    info["baseline_value"]
                                ),
                            }

                for local_ep, t_info in enumerate(terminal_infos):
                    model_val = t_info["model_final_value"]
                    bh_val = t_info["buy_and_hold_final_value"]
                    steps = max(int(total_steps[local_ep]), 1)
                    rows.append(
                        {
                            "scenario": scenario_name,
                            "episode": batch_start + local_ep,
                            "model_final_value": model_val,
                            "buy_and_hold_final_value": bh_val,
                            "excess_log_return": math.log(model_val / bh_val),
                            "trades": int(trade_counts[local_ep]),
                            "in_position_frac": float(in_pos_steps[local_ep])
                            / float(steps),
                        }
                    )
                del envs
    finally:
        if owns_loaded_norm and loaded_norm is not None:
            loaded_norm.close()

    return pd.DataFrame(rows)


def summarize_evaluation_results(
    results_df: pd.DataFrame,
    initial_balance: float = 1000.0,
) -> pd.DataFrame:
    """Aggregate per-episode evaluation outcomes into a per-scenario summary table.

    Args:
        results_df: Output DataFrame from ``evaluate_scenarios_batch``.
        initial_balance: Episode starting fiat balance.

    Returns:
        DataFrame indexed by scenario with win rates, mean values, excess return,
        and average trade counts.
    """
    at_least_bh = results_df["model_final_value"] >= (
        results_df["buy_and_hold_final_value"] * (1.0 - SUCCESS_REL_TOL)
    )
    strict_beat_bh = results_df["model_final_value"] > (
        results_df["buy_and_hold_final_value"] * (1.0 + SUCCESS_REL_TOL)
    )
    bh_above_start = results_df["buy_and_hold_final_value"] > initial_balance
    at_least_start = results_df["model_final_value"] >= initial_balance
    at_least_start_and_bh = at_least_start & at_least_bh

    enriched = results_df.assign(
        **{
            "Model >= Buy & Hold (%)": at_least_bh.astype(np.float64) * 100.0,
            "Model > Buy & Hold (%)": strict_beat_bh.astype(np.float64) * 100.0,
            "B&H > Starting Value (%)": bh_above_start.astype(np.float64) * 100.0,
            "Model >= Starting Value (%)": at_least_start.astype(np.float64) * 100.0,
            "Model >= Start & B&H (%)": at_least_start_and_bh.astype(np.float64)
            * 100.0,
            "Mean Excess Log-Ret": results_df["excess_log_return"].astype(np.float64),
            "Mean Final Value": results_df["model_final_value"].astype(np.float64),
            "Mean B&H Value": results_df["buy_and_hold_final_value"].astype(np.float64),
            "Avg Trades": results_df["trades"].astype(np.float64),
        }
    )
    cols = [
        "Model >= Buy & Hold (%)",
        "Model > Buy & Hold (%)",
        "B&H > Starting Value (%)",
        "Model >= Starting Value (%)",
        "Model >= Start & B&H (%)",
        "Mean Excess Log-Ret",
        "Mean Final Value",
        "Mean B&H Value",
        "Avg Trades",
    ]
    summary_df = enriched.groupby("scenario", sort=False)[cols].mean().round(4)
    summary_df.index.name = "Scenario"
    return summary_df


def evaluate_scenario(
    model: MaskablePPO,
    scenario_name: str,
    *,
    transaction_fee_percent: float = 0.005,
    vec_normalize_path: str | Path | None = DEFAULT_VEC_NORMALIZE_PATH,
) -> dict[str, Any]:
    """Run one deterministic evaluation episode for a single GBM scenario.

    Args:
        model: Loaded MaskablePPO policy to evaluate.
        scenario_name: Preset scenario key from ``GBM_SCENARIOS``.
        transaction_fee_percent: Proportional per-side trading fee.
        vec_normalize_path: Optional path to saved ``VecNormalize`` stats.

    Returns:
        Terminal step ``info`` dictionary from the completed episode.
    """
    base_env = CryptoTraderEnv(
        initial_balance=1000.0,
        transaction_fee_percent=transaction_fee_percent,
        log_ret_window=10,
        zscore_window=60,
        target_profit=0.0,
        below_target_penalty=0.0,
        buy_above_last_sell_penalty=0.0,
        holding_penalty=0.0,
        gbm_scenarios=(scenario_name,),
        reward_fn=reward_step_excess_log_return,
        success_fn=success_vs_buy_and_hold,
    )
    raw_env = DummyVecEnv([lambda: base_env])
    eval_env: VecEnv
    if vec_normalize_path is not None and Path(vec_normalize_path).exists():
        vec_norm = VecNormalize.load(str(vec_normalize_path), raw_env)
        vec_norm.training = False
        vec_norm.norm_reward = False
        eval_env = vec_norm
    else:
        eval_env = raw_env

    obs = eval_env.reset()
    done = False
    terminal_info: dict[str, Any] = {}
    while not done:
        masks = get_action_masks(eval_env)
        action, _ = model.predict(obs, deterministic=True, action_masks=masks)
        action_enum = Actions(int(action[0]))
        step_obs, _, dones, infos = eval_env.step(action)
        if not isinstance(step_obs, np.ndarray):
            raise TypeError("Expected Box ndarray observation from VecEnv.")
        obs = step_obs
        done = bool(dones[0])
        terminal_info = infos[0]
        obs_vec = terminal_info.get("terminal_observation", obs[0]) if done else obs[0]
        obs_dict = dict(
            zip(base_env.feature_names, (float(val) for val in obs_vec), strict=True)
        )
        logger.debug(
            "[%s] Action: %s | Obs: %s", scenario_name, action_enum.name, obs_dict
        )

    logger.info(
        "Evaluation finished | Scenario: %s | Step: %s | Balance: %.2f | "
        "Holdings: %.6f | Price: %.2f | Final Portfolio Value: %.2f | "
        "Buy & Hold Baseline: %.2f | Beat/Match B&H: %s",
        scenario_name,
        terminal_info.get("step"),
        float(terminal_info.get("balance", 0.0)),
        float(terminal_info.get("crypto_holdings", 0.0)),
        float(terminal_info.get("current_price", 0.0)),
        float(terminal_info.get("portfolio_value", 0.0)),
        float(terminal_info.get("baseline_value", 0.0)),
        bool(terminal_info.get("is_success", False)),
    )
    eval_env.close()
    return terminal_info


def evaluate_from_mlflow_run(
    run_id: str,
    *,
    tracking_uri: str | None = None,
    n_episodes: int = 500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a logged MLflow model bundle and run multi-scenario evaluation.

    Args:
        run_id: MLflow run ID containing the logged ``pyfunc`` model bundle.
        tracking_uri: Optional MLflow tracking URI override.
        n_episodes: Number of simulated episodes per scenario.
        seed: Random seed for reproducible scenario generation.

    Returns:
        Tuple ``(results_df, summary_df)``.
    """
    model, vec_norm, env_config = load_model_bundle(
        run_id=run_id, tracking_uri=tracking_uri
    )
    initial_balance = float(env_config.get("initial_balance", 1000.0))
    scenarios = env_config.get("scenarios") or None
    try:
        results_df = evaluate_scenarios_batch(
            policy=model,
            scenarios=scenarios,
            n_episodes=n_episodes,
            seed=seed,
            initial_balance=initial_balance,
            transaction_fee_percent=float(
                env_config.get("transaction_fee_percent", 0.005)
            ),
            log_ret_window=int(env_config.get("log_ret_window", 10)),
            zscore_window=int(env_config.get("zscore_window", 60)),
            include_sunk_cost_features=bool(
                env_config.get("include_sunk_cost_features", False)
            ),
            gbm_kwargs=env_config.get("gbm_kwargs"),
            decision_interval_steps=int(
                env_config.get("decision_interval_steps", 1)
            ),
            vec_normalize=vec_norm,
        )
    finally:
        if vec_norm is not None:
            vec_norm.close()

    summary_df = summarize_evaluation_results(
        results_df, initial_balance=initial_balance
    )
    return results_df, summary_df


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the evaluation entrypoint."""
    parser = argparse.ArgumentParser(
        description="Evaluate a trained MaskablePPO cryptocurrency agent."
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="MLflow run ID to load the model bundle from instead of local files.",
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=None,
        help="Optional MLflow tracking URI override when --run-id is provided.",
    )
    parser.add_argument(
        "--n-episodes",
        type=int,
        default=500,
        help="Number of simulated evaluation episodes per scenario (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible GBM scenario generation (default: 42).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> None:
    """Evaluate a saved MaskablePPO policy across all four GBM market scenarios."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    if args.run_id is not None:
        logger.info("Loading model bundle from MLflow run_id=%s", args.run_id)
        _, summary_df = evaluate_from_mlflow_run(
            run_id=args.run_id,
            tracking_uri=args.tracking_uri,
            n_episodes=args.n_episodes,
            seed=args.seed,
        )
    else:
        model = MaskablePPO.load(str(DEFAULT_MODEL_PATH))
        vec_path = (
            DEFAULT_VEC_NORMALIZE_PATH if DEFAULT_VEC_NORMALIZE_PATH.exists() else None
        )
        results_df = evaluate_scenarios_batch(
            policy=model,
            n_episodes=args.n_episodes,
            seed=args.seed,
            vec_normalize_path=vec_path,
        )
        summary_df = summarize_evaluation_results(results_df, initial_balance=1000.0)
    logger.info("\n%s", summary_df.to_string())


if __name__ == "__main__":
    main()
