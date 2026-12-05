"""Training entrypoint for the MaskablePPO cryptocurrency trading agent."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from trader.callbacks import EpisodeLogger, EpisodeSummaryCallback
from trader.environment import (
    CryptoTraderEnv,
    reward_hybrid_terminal_excess,
    success_vs_buy_and_hold,
    reward_baseline_delta,
    reward_step_excess_return,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Train MaskablePPO on stationary price features and save artifacts."""
    logging.basicConfig(level=logging.INFO)
    log_dir = Path("logs/")
    os.makedirs(log_dir, exist_ok=True)

    sb3_logger = configure(str(log_dir), ["stdout", "csv"])

    logger.info("Initializing dynamic GBM regime trading environment.")
    gbm_kwargs = {
        "regime_lengths": (100, 80, 90, 85),
        "regime_drifts": (0.0012, -0.0004, 0.0013, 0.0002),
        "volatility": 0.0065,
        "ou_theta": 0.15,
        "ou_sigma": 0.0040,
        "initial_price": 100.0,
    }
    # Available reward_fn: reward_realized_trade, reward_step_excess_return,
    # reward_hybrid_terminal_excess, reward_baseline_delta, reward_vs_baseline_ratio
    # Available success_fn: success_vs_buy_and_hold, success_vs_gross_buy_and_hold,
    # success_vs_initial_balance
    base_env = CryptoTraderEnv(
        initial_balance=1000.0,
        transaction_fee_percent=0.005,
        log_ret_window=10,
        zscore_window=60,
        buy_above_last_sell_penalty=0.01,
        target_profit=0.05,
        below_target_penalty=0.02,
        gbm_kwargs=gbm_kwargs,
        reward_fn=reward_hybrid_terminal_excess,
        success_fn=success_vs_buy_and_hold,
    )
    episode_length = base_env.episode_length

    monitored_env: Monitor[np.ndarray, int] = Monitor(
        base_env, str(log_dir), info_keywords=("is_success",)
    )
    env = DummyVecEnv([lambda: monitored_env])

    policy_kwargs = {"net_arch": {"pi": [128, 64], "vf": [128, 64]}}
    model = MaskablePPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        learning_rate=1e-4,
        n_steps=2048,
        batch_size=128,
        n_epochs=5,
        gamma=0.98,
        gae_lambda=0.90,
        ent_coef=0.03,
    )
    model.set_logger(sb3_logger)

    num_episodes_to_train = 10000
    total_timesteps_estimate = num_episodes_to_train * episode_length

    episode_log_callback = EpisodeSummaryCallback(verbose=1)
    episode_logger = EpisodeLogger(logfile=log_dir / "episode_steps_log.tsv")
    callback_list = CallbackList([episode_logger, episode_log_callback])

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

    model.save("maskable_ppo_crypto_trader")
    logger.info("Training complete. Model saved as 'maskable_ppo_crypto_trader'.")


if __name__ == "__main__":
    main()
