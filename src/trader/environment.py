"""Gymnasium environment for reinforcement learning cryptocurrency trading."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from enum import IntEnum
from typing import TYPE_CHECKING, Any, ClassVar

import gymnasium as gym
import numpy as np

if TYPE_CHECKING:
    from trader.config import EnvConfig

from trader.random_walk import (
    DT_DAILY,
    GBM_SCENARIOS,
    generate_gbm_regimes,
    sample_gbm_scenario,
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
from trader.signals import DEFAULT_FEATURE_SET, compute_stationary_price_features

logger = logging.getLogger(__name__)

__all__ = [
    "ENDOGENOUS_FEATURE_NAMES",
    "SUCCESS_REL_TOL",
    "Actions",
    "CryptoTraderEnv",
    "RewardFn",
    "SuccessFn",
    "reward_baseline_delta",
    "reward_hybrid_terminal_excess",
    "reward_realized_trade",
    "reward_step_excess_log_return",
    "reward_step_excess_return",
    "reward_vs_baseline_ratio",
    "success_vs_buy_and_hold",
    "success_vs_gross_buy_and_hold",
    "success_vs_initial_balance",
]

ENDOGENOUS_FEATURE_NAMES: tuple[str, ...] = (
    "position",
    "unrealized_pnl",
    "rel_to_last_sell",
    "holding_steps_norm",
)

SUCCESS_REL_TOL: float = 1e-9

SuccessFn = Callable[["CryptoTraderEnv"], bool]


def success_vs_initial_balance(env: CryptoTraderEnv) -> bool:
    """Return True if portfolio mark-to-market value exceeds initial balance."""
    return bool(env._get_assets_value() > env.initial_balance)


def success_vs_buy_and_hold(env: CryptoTraderEnv) -> bool:
    """Return True if portfolio matches or exceeds fee-adjusted Buy-and-Hold."""
    baseline = env.get_baseline_value(include_fee=True)
    return bool(env._get_assets_value() >= baseline * (1.0 - SUCCESS_REL_TOL))


def success_vs_gross_buy_and_hold(env: CryptoTraderEnv) -> bool:
    """Return True if portfolio matches or exceeds gross Buy-and-Hold index return."""
    baseline = env.get_baseline_value(include_fee=False)
    return bool(env._get_assets_value() >= baseline * (1.0 - SUCCESS_REL_TOL))


class Actions(IntEnum):
    """Discrete trading actions available to the agent."""

    Hold = 0
    Buy = 1
    Sell = 2


class CryptoTraderEnv(gym.Env[np.ndarray, int]):
    """Cryptocurrency trading environment using stationary market and portfolio state.

    The observation vector concatenates exogenous stationary technical features
    precomputed from the price series (normalized rolling log-return window,
    zero-centered Wilder RSI, zero-centered Bollinger Band %B, short/long SMA
    distances and spread, and causal regime metrics ``log_vr_5``,
    ``drift_to_noise``, ``mean_pullback_20``) with endogenous portfolio features
    (``position``, ``unrealized_pnl``, ``rel_to_last_sell``,
    ``holding_steps_norm``).
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["human"]}

    @classmethod
    def from_config(
        cls,
        config: EnvConfig,
        *,
        crypto_prices: Sequence[float] | np.ndarray | None = None,
        gbm_scenarios: Sequence[str] | None = None,
    ) -> CryptoTraderEnv:
        """Construct a ``CryptoTraderEnv`` from a schema-validated ``EnvConfig``.

        Args:
            config: Validated environment configuration.
            crypto_prices: Optional fixed 1D price series for deterministic rollouts.
                When ``None``, dynamic GBM sampling is used with ``gbm_scenarios``
                (falling back to ``config.scenarios``).
            gbm_scenarios: Optional scenario override for dynamic GBM sampling.

        Returns:
            Configured ``CryptoTraderEnv`` instance.
        """
        scenarios = (
            tuple(gbm_scenarios)
            if gbm_scenarios is not None
            else (config.scenarios if crypto_prices is None else None)
        )
        return cls(
            initial_balance=config.initial_balance,
            crypto_prices=crypto_prices,
            transaction_fee_percent=config.transaction_fee_percent,
            log_ret_window=config.log_ret_window,
            zscore_window=config.zscore_window,
            target_profit=0.0,
            below_target_penalty=0.0,
            buy_above_last_sell_penalty=0.0,
            holding_penalty=0.0,
            gbm_kwargs=config.resolved_gbm_kwargs if crypto_prices is None else None,
            gbm_scenarios=scenarios,
            reward_fn=config.resolve_reward_fn(),
            success_fn=config.resolve_success_fn(),
            include_sunk_cost_features=config.include_sunk_cost_features,
            dt=config.resolved_dt,
            decision_interval_steps=config.decision_interval_steps,
            feature_set=config.feature_set,
        )

    def __init__(
        self,
        initial_balance: float = 1000.0,
        crypto_prices: Sequence[float] | np.ndarray | None = None,
        transaction_fee_percent: float = 0.01,
        log_ret_window: int = 10,
        *,
        zscore_window: int = 60,
        max_holding_steps: int | None = None,
        target_profit: float = 0.0,
        below_target_penalty: float = 0.0,
        holding_penalty: float = 0.0001,
        buy_above_last_sell_penalty: float = 0.01,
        gbm_kwargs: dict[str, Any] | None = None,
        gbm_scenarios: Sequence[str] | None = None,
        reward_fn: RewardFn = reward_realized_trade,
        success_fn: SuccessFn = success_vs_buy_and_hold,
        include_sunk_cost_features: bool = False,
        dt: float | None = None,
        decision_interval_steps: int = 1,
        feature_set: str = DEFAULT_FEATURE_SET,
    ) -> None:
        """Initialize the trading environment and precompute price signal features.

        Args:
            initial_balance: Starting fiat balance (must be strictly positive).
            crypto_prices: 1D sequence of strictly positive asset prices. When
                ``None``, ``generate_gbm_regimes`` generates a new stochastic
                price series on initialization and on every ``reset()``.
            transaction_fee_percent: Proportional fee per trade in ``[0, 1)``.
            log_ret_window: Lookback horizon ``k`` for rolling normalized log returns.
            zscore_window: Trailing estimation window ``W`` (``W >= k``) for
                log-return Z-score standardization.
            max_holding_steps: Normalization horizon ``T_max`` for
                ``holding_steps_norm``. Defaults to ``episode_length``.
            target_profit: Net realized return threshold below which
                ``below_target_penalty`` is subtracted on trade exit.
            below_target_penalty: Non-negative penalty subtracted from exit reward
                when realized net return falls below ``target_profit``.
            holding_penalty: Non-negative step cost subtracted while holding an
                open position (``position == 1``).
            buy_above_last_sell_penalty: Non-negative shaping penalty subtracted
                when buying at ``P_t > P_last_sell``.
            gbm_kwargs: Optional keyword arguments forwarded to
                ``sample_gbm_scenario`` (e.g. ``dt``, ``duration_days``,
                ``total_steps``) when ``gbm_scenarios`` is set, or to
                ``generate_gbm_regimes`` otherwise when ``crypto_prices`` is
                ``None``.
            gbm_scenarios: Optional sequence of preset names from
                ``GBM_SCENARIOS`` sampled uniformly on initialization and on
                every ``reset()`` when ``crypto_prices`` is ``None``.
            reward_fn: Callable computing scalar step reward. Defaults to
                ``reward_realized_trade``.
            success_fn: Callable evaluating ``info["is_success"]``. Defaults to
                ``success_vs_buy_and_hold``.
            include_sunk_cost_features: When ``True``, appends historical entry/exit
                features (``unrealized_pnl``, ``rel_to_last_sell``,
                ``holding_steps_norm``) after ``position``. Defaults to ``False``
                so a fee-only mark-to-market MDP observes only binary ``position``.
            dt: Optional time step size in days forwarded to
                ``compute_stationary_price_features``. When ``None``, uses
                ``gbm_kwargs["dt"]`` if dynamic GBM generation is enabled and
                ``"dt"`` is present, otherwise defaults to ``DT_DAILY`` (``1.0``).
            decision_interval_steps: Number of underlying price ticks advanced
                per agent ``step()`` call (>= 1). Defaults to ``1``.
        """
        super().__init__()

        if not callable(reward_fn):
            raise TypeError("reward_fn must be callable.")
        if not callable(success_fn):
            raise TypeError("success_fn must be callable.")

        self._validate_config(
            initial_balance=initial_balance,
            transaction_fee_percent=transaction_fee_percent,
            max_holding_steps=max_holding_steps,
            target_profit=target_profit,
            below_target_penalty=below_target_penalty,
            holding_penalty=holding_penalty,
            buy_above_last_sell_penalty=buy_above_last_sell_penalty,
        )

        self.initial_balance: float = float(initial_balance)
        self.transaction_fee_percent: float = float(transaction_fee_percent)
        self.log_ret_window: int = log_ret_window
        self.zscore_window: int = zscore_window
        self.target_profit: float = float(target_profit)
        self.below_target_penalty: float = float(below_target_penalty)
        self.holding_penalty: float = float(holding_penalty)
        self.buy_above_last_sell_penalty: float = float(buy_above_last_sell_penalty)
        self._use_dynamic_gbm: bool = crypto_prices is None
        self.gbm_kwargs: dict[str, Any] = (
            dict(gbm_kwargs) if gbm_kwargs is not None else {}
        )
        if gbm_scenarios is not None:
            scenario_tuple = tuple(gbm_scenarios)
            if not scenario_tuple:
                raise ValueError("gbm_scenarios must be non-empty.")
            unknown = [name for name in scenario_tuple if name not in GBM_SCENARIOS]
            if unknown:
                raise ValueError(
                    f"Unknown GBM scenario(s): {unknown}. "
                    f"Valid options: {sorted(GBM_SCENARIOS)}."
                )
            self.gbm_scenarios: tuple[str, ...] | None = scenario_tuple
        else:
            self.gbm_scenarios = None
        self.current_scenario: str | None = None
        self._configured_max_holding_steps: int | None = max_holding_steps
        self.include_sunk_cost_features: bool = bool(include_sunk_cost_features)
        if dt is not None:
            raw_dt: Any = dt
        elif self._use_dynamic_gbm and "dt" in self.gbm_kwargs:
            raw_dt = self.gbm_kwargs["dt"]
        else:
            raw_dt = DT_DAILY
        if isinstance(raw_dt, (bool, np.bool_)) or not isinstance(
            raw_dt, (int, float, np.integer, np.floating)
        ):
            raise ValueError(  # noqa: TRY004
                f"dt must be a real number (not bool), got {type(raw_dt).__name__}."
            )
        if isinstance(decision_interval_steps, (bool, np.bool_)) or not isinstance(
            decision_interval_steps, (int, np.integer)
        ):
            raise ValueError(  # noqa: TRY004
                "decision_interval_steps must be an integer >= 1, "
                f"got {decision_interval_steps!r}."
            )
        if int(decision_interval_steps) < 1:
            raise ValueError(
                f"decision_interval_steps must be >= 1, got {decision_interval_steps}."
            )
        self.decision_interval_steps: int = int(decision_interval_steps)
        self.dt: float = float(raw_dt)
        self.feature_set: str = str(feature_set)
        self.reward_fn: RewardFn = reward_fn
        self.success_fn: SuccessFn = success_fn

        self.crypto_prices: np.ndarray
        self.start_step: int
        self.episode_length: int
        self.max_holding_steps: int
        self.price_features: np.ndarray
        self.feature_names: list[str]

        if crypto_prices is None:
            initial_prices: Sequence[float] | np.ndarray = (
                self._generate_dynamic_prices()
            )
        else:
            initial_prices = crypto_prices
        self._set_price_series(initial_prices)

        self.action_space = gym.spaces.Discrete(len(Actions))
        f32_bounds = np.finfo(np.float32)
        self.observation_space = gym.spaces.Box(
            low=f32_bounds.min,
            high=f32_bounds.max,
            shape=(len(self.feature_names),),
            dtype=np.float32,
        )

        self.balance: float = self.initial_balance
        self.crypto_holdings: float = 0.0
        self.current_step: int = self.start_step
        self.entry_price: float | None = None
        self.entry_step: int | None = None
        self.last_sell_price: float | None = None

    def _generate_dynamic_prices(
        self, seed: int | np.random.Generator | None = None
    ) -> np.ndarray:
        """Generate a dynamic GBM price trajectory from scenarios or gbm_kwargs."""
        kwargs = (
            {**self.gbm_kwargs, "seed": seed} if seed is not None else self.gbm_kwargs
        )
        if self.gbm_scenarios is not None:
            scenario_name, gbm_df = sample_gbm_scenario(self.gbm_scenarios, **kwargs)
            self.current_scenario = scenario_name
        else:
            self.current_scenario = None
            gbm_df = generate_gbm_regimes(**kwargs)
        return gbm_df["close_eur"].to_numpy(dtype=np.float64)

    def _set_price_series(self, crypto_prices: Sequence[float] | np.ndarray) -> None:
        """Precompute stationary price features and episode bounds for a price series."""
        raw_features, price_feature_names, start_step = (
            compute_stationary_price_features(
                crypto_prices,
                log_ret_window=self.log_ret_window,
                zscore_window=self.zscore_window,
                dt=self.dt,
                feature_set=self.feature_set,
            )
        )
        prices_arr = np.asarray(crypto_prices, dtype=np.float64)
        if prices_arr.shape[0] <= start_step + 1:
            raise ValueError(
                f"crypto_prices length ({prices_arr.shape[0]}) must exceed warmup "
                f"plus one step ({start_step + 1})."
            )
        self.crypto_prices = prices_arr
        self.start_step = start_step
        remaining_ticks = int(prices_arr.shape[0] - start_step - 1)
        self.episode_length = (
            remaining_ticks + self.decision_interval_steps - 1
        ) // self.decision_interval_steps
        self.max_holding_steps = (
            remaining_ticks
            if self._configured_max_holding_steps is None
            else self._configured_max_holding_steps
        )
        self.price_features = np.ascontiguousarray(raw_features, dtype=np.float32)
        endogenous_names = (
            ENDOGENOUS_FEATURE_NAMES
            if self.include_sunk_cost_features
            else ("position",)
        )
        self.feature_names = [
            *price_feature_names,
            *endogenous_names,
        ]

    @staticmethod
    def _validate_config(
        initial_balance: float,
        transaction_fee_percent: float,
        max_holding_steps: int | None,
        target_profit: float,
        below_target_penalty: float,
        holding_penalty: float,
        buy_above_last_sell_penalty: float,
    ) -> None:
        """Validate environment financial, duration, and reward parameters."""
        if initial_balance <= 0.0 or not math.isfinite(initial_balance):
            raise ValueError(
                f"initial_balance must be finite and > 0, got {initial_balance}."
            )
        if not 0.0 <= transaction_fee_percent < 1.0:
            raise ValueError(
                "transaction_fee_percent must be in [0, 1), "
                f"got {transaction_fee_percent}."
            )
        if max_holding_steps is not None and max_holding_steps < 1:
            raise ValueError(
                f"max_holding_steps must be >= 1, got {max_holding_steps}."
            )
        if not math.isfinite(target_profit):
            raise ValueError(f"target_profit must be finite, got {target_profit}.")
        if below_target_penalty < 0.0 or not math.isfinite(below_target_penalty):
            raise ValueError(
                "below_target_penalty must be finite and >= 0, "
                f"got {below_target_penalty}."
            )
        if holding_penalty < 0.0 or not math.isfinite(holding_penalty):
            raise ValueError(
                f"holding_penalty must be finite and >= 0, got {holding_penalty}."
            )
        if buy_above_last_sell_penalty < 0.0 or not math.isfinite(
            buy_above_last_sell_penalty
        ):
            raise ValueError(
                "buy_above_last_sell_penalty must be finite and >= 0, "
                f"got {buy_above_last_sell_penalty}."
            )

    def action_masks(self) -> np.ndarray:
        """Return boolean mask of valid discrete actions ``[Hold, Buy, Sell]``.

        Returns:
            Boolean ``ndarray`` of shape ``(3,)`` indicating legal actions for
            ``sb3_contrib.MaskablePPO``.
        """
        return np.array(
            [True, self.balance > 0.0, self.crypto_holdings > 0.0],
            dtype=bool,
        )

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment to the first post-warmup timestep.

        Args:
            seed: Optional random seed for the environment RNG.
            options: Optional reset configuration dictionary.

        Returns:
            Tuple of ``(initial_observation, info_dict)``.
        """
        super().reset(seed=seed)
        if self._use_dynamic_gbm:
            self._set_price_series(self._generate_dynamic_prices(seed=self.np_random))
        self.balance = self.initial_balance
        self.crypto_holdings = 0.0
        self.current_step = self.start_step
        self.entry_price = None
        self.entry_step = None
        self.last_sell_price = None
        reset_info: dict[str, Any] = (
            {"scenario": self.current_scenario}
            if self.current_scenario is not None
            else {}
        )
        return self._get_observation(), reset_info

    def step(
        self, action: int | np.integer
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute one trading step and advance the market clock.

        Args:
            action: Discrete action index (``0=Hold``, ``1=Buy``, ``2=Sell``).

        Returns:
            Tuple ``(observation, reward, terminated, truncated, info)``.
        """
        if self.current_step >= self.crypto_prices.shape[0] - 1:
            raise RuntimeError(
                "Cannot call step() on a terminated episode; call reset() first."
            )

        prev_price = float(self.crypto_prices[self.current_step])
        prev_portfolio_value = self._get_assets_value()

        trade_reward = self._execute_trade(action)

        last_step = self.crypto_prices.shape[0] - 1
        self.current_step = min(
            self.current_step + self.decision_interval_steps, last_step
        )
        terminated = bool(self.current_step >= last_step)
        current_price = float(self.crypto_prices[self.current_step])

        reward = float(
            self.reward_fn(
                self, trade_reward, prev_portfolio_value, prev_price, terminated
            )
        )

        current_portfolio_value = self._get_assets_value()
        baseline_value = self.get_baseline_value(include_fee=True)
        obs = self._get_observation()
        info: dict[str, Any] = {
            "is_success": bool(self.success_fn(self)),
            "portfolio_value": current_portfolio_value,
            "baseline_value": baseline_value,
            "balance": self.balance,
            "crypto_holdings": self.crypto_holdings,
            "current_price": current_price,
            "entry_price": self.entry_price,
            "step": self.current_step,
            "scenario": self.current_scenario,
        }
        return obs, reward, terminated, False, info

    def _compute_exit_reward(self, exit_price: float, entry_price: float) -> float:
        """Compute realized round-trip return after fees and target-profit penalty."""
        fee = self.transaction_fee_percent
        net_return = (
            exit_price * (1.0 - fee) - entry_price * (1.0 + fee)
        ) / entry_price
        if net_return < self.target_profit:
            return net_return - self.below_target_penalty
        return net_return

    def _execute_trade(self, action: int | np.integer) -> float:
        """Execute Buy/Sell/Hold order and return immediate trade reward/shaping."""
        try:
            parsed_action = Actions(int(action))
        except ValueError as exc:
            raise ValueError(f"Invalid action: {action}.") from exc

        current_price = float(self.crypto_prices[self.current_step])

        if parsed_action == Actions.Buy:
            if self.balance > 0.0:
                shaping = (
                    -self.buy_above_last_sell_penalty
                    if (
                        self.last_sell_price is not None
                        and current_price > self.last_sell_price
                    )
                    else 0.0
                )
                fee = self.transaction_fee_percent * self.balance
                buy_amount = self.balance - fee
                self.crypto_holdings += buy_amount / current_price
                self.balance = 0.0
                self.entry_price = current_price
                self.entry_step = self.current_step
                return shaping
            return 0.0

        if parsed_action == Actions.Sell:
            if self.crypto_holdings > 0.0 and self.entry_price is not None:
                exit_reward = self._compute_exit_reward(current_price, self.entry_price)
                sell_amount = self.crypto_holdings * current_price
                fee = self.transaction_fee_percent * sell_amount
                self.balance += sell_amount - fee
                self.crypto_holdings = 0.0
                self.entry_price = None
                self.entry_step = None
                self.last_sell_price = current_price
                return exit_reward
            return 0.0

        return 0.0

    def _get_observation(self) -> np.ndarray:
        """Assemble exogenous market features and endogenous portfolio features."""
        num_price_features = self.price_features.shape[1]
        obs = np.empty(len(self.feature_names), dtype=np.float32)
        obs[:num_price_features] = self.price_features[self.current_step]

        in_position = self.crypto_holdings > 0.0
        obs[num_price_features] = 1.0 if in_position else 0.0

        if self.include_sunk_cost_features:
            current_price = float(self.crypto_prices[self.current_step])
            unrealized_pnl = (
                (current_price - self.entry_price) / self.entry_price
                if in_position and self.entry_price is not None
                else 0.0
            )
            rel_to_last_sell = (
                (current_price - self.last_sell_price) / self.last_sell_price
                if self.last_sell_price is not None
                else 0.0
            )
            holding_steps_norm = (
                float(self.current_step - self.entry_step)
                / float(self.max_holding_steps)
                if in_position and self.entry_step is not None
                else 0.0
            )
            obs[num_price_features + 1] = unrealized_pnl
            obs[num_price_features + 2] = rel_to_last_sell
            obs[num_price_features + 3] = holding_steps_norm
        return obs

    def _get_assets_value(self) -> float:
        """Compute total portfolio mark-to-market value in high-precision float."""
        current_price = float(self.crypto_prices[self.current_step])
        return self.balance + self.crypto_holdings * current_price

    def get_baseline_value(self, include_fee: bool = True) -> float:
        """Compute Buy-and-Hold baseline value at ``current_step`` from ``start_step``.

        Args:
            include_fee: When ``True``, deducts the initial buy fee so the
                benchmark is directly comparable to the agent's portfolio.

        Returns:
            Mark-to-market Buy-and-Hold baseline portfolio value in fiat.
        """
        start_price = float(self.crypto_prices[self.start_step])
        current_price = float(self.crypto_prices[self.current_step])
        fee_factor = 1.0 - self.transaction_fee_percent if include_fee else 1.0
        return self.initial_balance * fee_factor * (current_price / start_price)

    def render(self) -> None:
        """Log human-readable portfolio state at the current step."""
        current_price = float(self.crypto_prices[self.current_step])
        portfolio_value = self._get_assets_value()
        logger.info(
            "Step: %d | Balance: %.2f | Holdings: %.6f | Price: %.2f | Value: %.2f",
            self.current_step,
            self.balance,
            self.crypto_holdings,
            current_price,
            portfolio_value,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    dummy_prices = np.linspace(100.0, 110.0, 120) + rng.normal(0.0, 1.0, 120)
    demo_env = CryptoTraderEnv(crypto_prices=dummy_prices, log_ret_window=10)
    _obs, _info = demo_env.reset()
    episode_done = False
    total_reward = 0.0

    while not episode_done:
        sampled_action = demo_env.action_space.sample()
        _obs, step_reward, episode_done, _truncated, _info = demo_env.step(
            sampled_action
        )
        total_reward += step_reward
        demo_env.render()

    logger.info("Total reward: %.6f", total_reward)
