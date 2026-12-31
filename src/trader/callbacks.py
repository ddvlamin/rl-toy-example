"""Custom Stable-Baselines3 callbacks for step and episode logging."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pandas as pd
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

from trader.evaluation import evaluate_scenarios_batch, summarize_evaluation_results

logger = logging.getLogger(__name__)


class EpisodeLogger(BaseCallback):
    """Callback that logs step-level rewards, Q-values, and observations to TSV."""

    def __init__(self, logfile: str | Path, verbose: int = 0) -> None:
        """Initialize the step logger callback.

        Args:
            logfile: Destination path for the tab-separated step log.
            verbose: Verbosity level.
        """
        super().__init__(verbose)
        self.logfile_path: Path = Path(logfile)
        self.logfile: TextIO | None = None
        self.episode_length: int = 1

    def _on_training_start(self) -> None:
        """Open logfile lazily, cache episode length, and write feature header."""
        self.episode_length = int(self.training_env.get_attr("episode_length")[0])
        feature_names: list[str] = self.training_env.get_attr("feature_names")[0]
        if self.logfile is None or self.logfile.closed:
            self.logfile_path.parent.mkdir(parents=True, exist_ok=True)
            self.logfile = self.logfile_path.open("w", encoding="utf-8")
            feature_cols = "\t".join(feature_names)
            self.logfile.write(
                f"episode\tstep\taction\treward\tpolicy_q\ttarget_q\t{feature_cols}\n"
            )

    def _on_step(self) -> bool:
        """Record transition metrics and observations at each environment step."""
        if self.logfile is None or self.logfile.closed:
            raise RuntimeError(
                "EpisodeLogger logfile is not open; ensure _on_training_start ran."
            )

        action = int(self.locals["actions"][0])
        reward = float(self.locals["rewards"][0])
        done = bool(self.locals["dones"][0])

        if done:
            info = self.locals["infos"][0]
            terminal_obs = info.get("terminal_observation")
            if terminal_obs is None:
                raise RuntimeError(
                    "Missing terminal_observation in terminal step info."
                )
            observation: np.ndarray = terminal_obs
            step = int(
                info.get(
                    "step",
                    self.training_env.get_attr("crypto_prices")[0].shape[0] - 1,
                )
            )
            episode = (self.num_timesteps - 1) // self.episode_length
        else:
            observation = self.locals["new_obs"][0]
            step = int(self.training_env.get_attr("current_step")[0])
            episode = self.num_timesteps // self.episode_length

        policy_q, target_q = self._compute_q_values(action)

        obs_str = "\t".join(f"{float(x):.6f}" for x in observation)
        self.logfile.write(
            f"{episode}\t{step}\t{action}\t{reward}\t"
            f"{policy_q:.6f}\t{target_q:.6f}\t{obs_str}\n"
        )
        return True

    def _compute_q_values(self, action: int) -> tuple[float, float]:
        """Compute policy/target Q-values (DQN) or critic state value (Actor-Critic)."""
        if isinstance(self.model, DQN) and self.model._last_obs is not None:
            obs_tensor, _ = self.model.policy.obs_to_tensor(self.model._last_obs)
            with th.no_grad():
                q_values = self.model.q_net(obs_tensor)
                q_values_target = self.model.q_net_target(obs_tensor)
            return float(q_values[0, action].item()), float(
                q_values_target[0, action].item()
            )
        values = self.locals.get("values")
        if isinstance(values, th.Tensor):
            return float(values.flatten()[0].item()), 0.0
        return 0.0, 0.0

    def _on_training_end(self) -> None:
        """Close the TSV logfile when training completes."""
        self.close()

    def close(self) -> None:
        """Flush and close the underlying logfile if still open."""
        if self.logfile is not None and not self.logfile.closed:
            self.logfile.close()


class EpisodeSummaryCallback(BaseCallback):
    """Callback that logs portfolio summary metrics at the end of each episode."""

    def __init__(self, verbose: int = 0) -> None:
        """Initialize the episode summary callback.

        Args:
            verbose: Verbosity level.
        """
        super().__init__(verbose)

    def _on_step(self) -> bool:
        """Log terminal summary statistics preserved in step info before auto-reset."""
        if self.locals["dones"][0]:
            info = self.locals["infos"][0]
            episode = info.get("episode")
            initial_balance = float(self.training_env.get_attr("initial_balance")[0])

            final_asset_value = float(info.get("portfolio_value", initial_balance))
            baseline_value = float(info.get("baseline_value", initial_balance))
            balance = float(info.get("balance", initial_balance))
            crypto_holdings = float(info.get("crypto_holdings", 0.0))
            current_price = float(info.get("current_price", 0.0))
            raw_entry = info.get("entry_price")
            entry_price = 0.0 if raw_entry is None else float(raw_entry)
            scenario = info.get("scenario")

            if self.verbose > 0 and episode is not None:
                scenario_prefix = (
                    f"scenario={scenario} | " if scenario is not None else ""
                )
                logger.info(
                    "Episode End (t=%d) | %slen=%s | rew=%s | value=%.2f | "
                    "baseline=%.2f | PnL=%.2f | balance=%.2f | holdings=%.6f | "
                    "price=%.2f | entry_price=%.2f",
                    self.num_timesteps,
                    scenario_prefix,
                    episode["l"],
                    episode["r"],
                    final_asset_value,
                    baseline_value,
                    final_asset_value - initial_balance,
                    balance,
                    crypto_holdings,
                    current_price,
                    entry_price,
                )
        return True


class StopTrainingOnEpisodeCount(BaseCallback):
    """Callback that stops training once a target episode count is reached."""

    def __init__(self, max_episodes: int, verbose: int = 1) -> None:
        """Initialize the episode-count stopping criterion.

        Args:
            max_episodes: Maximum number of completed episodes before stopping.
            verbose: Verbosity level.
        """
        super().__init__(verbose)
        self.max_episodes: int = max_episodes
        self.episode_count: int = 0

    def _on_step(self) -> bool:
        """Increment episode counter on termination and stop when limit reached."""
        if self.locals["dones"][0]:
            self.episode_count += 1
            if self.verbose > 0:
                logger.info(
                    "Episode %d/%d finished.", self.episode_count, self.max_episodes
                )

        if self.episode_count >= self.max_episodes:
            if self.verbose > 0:
                logger.info(
                    "Stopping training: reached %d episodes.", self.episode_count
                )
            return False
        return True


class EntropyScheduleCallback(BaseCallback):
    """Callback that linearly anneals ``model.ent_coef`` over training timesteps."""

    def __init__(
        self,
        initial_ent_coef: float,
        final_ent_coef: float,
        total_timesteps: int,
        start_timesteps: int = 0,
        verbose: int = 0,
    ) -> None:
        """Initialize the linear entropy schedule callback.

        Args:
            initial_ent_coef: Starting entropy coefficient at ``start_timesteps``.
            final_ent_coef: Ending entropy coefficient at
                ``start_timesteps + total_timesteps``.
            total_timesteps: Planned training timesteps for this run's annealing.
            start_timesteps: Initial ``model.num_timesteps`` at the start of the
                run (non-zero when resuming with ``reset_num_timesteps=False``).
            verbose: Verbosity level.
        """
        super().__init__(verbose)
        self.initial_ent_coef: float = float(initial_ent_coef)
        self.final_ent_coef: float = float(final_ent_coef)
        self.total_timesteps: int = max(int(total_timesteps), 1)
        self.start_timesteps: int = max(int(start_timesteps), 0)

    def _on_step(self) -> bool:
        """Update ``model.ent_coef`` based on elapsed timesteps in this run."""
        elapsed = max(self.num_timesteps - self.start_timesteps, 0)
        progress = min(float(elapsed) / float(self.total_timesteps), 1.0)
        new_ent = self.initial_ent_coef + progress * (
            self.final_ent_coef - self.initial_ent_coef
        )
        if hasattr(self.model, "ent_coef"):
            self.model.ent_coef = new_ent
        if hasattr(self, "logger") and self.logger is not None:
            self.logger.record("train/ent_coef", float(new_ent))
        return True


class ScenarioValidationCallback(BaseCallback):
    """Periodically evaluate across all GBM scenarios and checkpoint best policy."""

    def __init__(
        self,
        scenarios: Sequence[str],
        eval_freq: int,
        n_episodes: int = 50,
        eval_seed: int = 1001,
        best_model_path: str | Path = Path("maskable_ppo_crypto_trader"),
        best_vec_normalize_path: str | Path = Path("vec_normalize.pkl"),
        initial_balance: float = 1000.0,
        transaction_fee_percent: float = 0.005,
        gbm_kwargs: dict[str, Any] | None = None,
        decision_interval_steps: int = 1,
        verbose: int = 1,
    ) -> None:
        """Initialize the periodic multi-scenario validation callback.

        Args:
            scenarios: Scenario keys from ``GBM_SCENARIOS`` to evaluate.
            eval_freq: Evaluation interval in environment timesteps.
            n_episodes: Fixed-seed episodes per scenario per evaluation pass.
            eval_seed: Deterministic seed separate from final test evaluation.
            best_model_path: Output stem for saving the best ``MaskablePPO`` model.
            best_vec_normalize_path: Output path for matching ``VecNormalize`` stats.
            initial_balance: Episode starting balance.
            transaction_fee_percent: Proportional per-side trading fee.
            gbm_kwargs: Optional overrides forwarded to ``evaluate_scenarios_batch``
                so validation matches training resolution and duration.
            verbose: Verbosity level.
        """
        super().__init__(verbose)
        self.scenarios: tuple[str, ...] = tuple(scenarios)
        self.eval_freq: int = max(int(eval_freq), 1)
        self.n_episodes: int = int(n_episodes)
        self.eval_seed: int = int(eval_seed)
        self.best_model_path: Path = Path(best_model_path)
        self.best_vec_normalize_path: Path = Path(best_vec_normalize_path)
        self.initial_balance: float = float(initial_balance)
        self.transaction_fee_percent: float = float(transaction_fee_percent)
        self.gbm_kwargs: dict[str, Any] | None = (
            dict(gbm_kwargs) if gbm_kwargs is not None else None
        )
        self.decision_interval_steps: int = int(decision_interval_steps)
        self._last_eval_step: int = 0
        self.eval_count: int = 0
        self.best_score: float = -math.inf
        self.last_summary: pd.DataFrame | None = None

    def _on_step(self) -> bool:
        """Trigger deterministic multi-scenario evaluation every ``eval_freq`` steps."""
        if self.num_timesteps - self._last_eval_step < self.eval_freq:
            return True

        self._last_eval_step = self.num_timesteps
        self.eval_count += 1
        if not isinstance(self.model, MaskablePPO):
            return True

        vec_norm = (
            self.training_env
            if isinstance(self.training_env, VecNormalize)
            else None
        )
        results_df = evaluate_scenarios_batch(
            policy=self.model,
            scenarios=self.scenarios,
            n_episodes=self.n_episodes,
            seed=self.eval_seed,
            initial_balance=self.initial_balance,
            transaction_fee_percent=self.transaction_fee_percent,
            gbm_kwargs=self.gbm_kwargs,
            decision_interval_steps=self.decision_interval_steps,
            vec_normalize=vec_norm,
        )
        summary_df = summarize_evaluation_results(
            results_df, initial_balance=self.initial_balance
        )
        self.last_summary = summary_df

        excess_col = summary_df["Mean Excess Log-Ret"].to_numpy(dtype=np.float64)
        mean_excess = float(np.mean(excess_col))
        worst_excess = float(np.min(excess_col))
        score = mean_excess + worst_excess

        for scen_name, row in summary_df.iterrows():
            self.logger.record(
                f"eval/{scen_name}/excess_log_ret", float(row["Mean Excess Log-Ret"])
            )
            self.logger.record(
                f"eval/{scen_name}/ge_bh_pct", float(row["Model >= Buy & Hold (%)"])
            )
        self.logger.record("eval/cross_scenario_score", score)

        if self.verbose > 0:
            logger.info(
                "Validation @ t=%d | score=%.4f (mean=%+.4f, worst=%+.4f)\n%s",
                self.num_timesteps,
                score,
                mean_excess,
                worst_excess,
                summary_df.to_string(),
            )

        if score > self.best_score:
            self.best_score = score
            self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.best_model_path))
            if vec_norm is not None:
                self.best_vec_normalize_path.parent.mkdir(parents=True, exist_ok=True)
                vec_norm.save(str(self.best_vec_normalize_path))
            if self.verbose > 0:
                logger.info(
                    "Saved new best cross-scenario checkpoint (score=%.4f) to %s",
                    score,
                    self.best_model_path,
                )
        return True
