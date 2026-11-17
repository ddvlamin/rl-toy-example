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
from trader.environment import CryptoTraderEnv

logger = logging.getLogger(__name__)


def main() -> None:
    """Train MaskablePPO on stationary price features and save artifacts."""
    logging.basicConfig(level=logging.INFO)
    log_dir = Path("logs/")
    os.makedirs(log_dir, exist_ok=True)

    sb3_logger = configure(str(log_dir), ["stdout", "csv"])

    logger.info("Initializing dynamic GBM regime trading environment.")
    base_env = CryptoTraderEnv(
        initial_balance=1000.0,
        log_ret_window=10,
        zscore_window=60,
    )
    episode_length = base_env.episode_length

    monitored_env: Monitor[np.ndarray, int] = Monitor(
        base_env, str(log_dir), info_keywords=("is_success",)
    )
    env = DummyVecEnv([lambda: monitored_env])

    policy_kwargs = {"net_arch": [64, 64]}
    model = MaskablePPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        verbose=1,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
    )
    model.set_logger(sb3_logger)

    num_episodes_to_train = 500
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
