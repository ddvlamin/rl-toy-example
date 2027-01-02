"""Unit and integration tests for CryptoTraderEnv, reward shaping, and MaskablePPO."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from trader.callbacks import (
    EpisodeLogger,
    EpisodeSummaryCallback,
    StopTrainingOnEpisodeCount,
)
from trader.environment import (
    Actions,
    CryptoTraderEnv,
    reward_baseline_delta,
    reward_hybrid_terminal_excess,
    reward_realized_trade,
    reward_step_excess_return,
    reward_vs_baseline_ratio,
    success_vs_buy_and_hold,
    success_vs_gross_buy_and_hold,
    success_vs_initial_balance,
)
from trader.random_walk import (
    GBM_SCENARIOS,
    generate_gbm_regimes,
    sample_gbm_scenario,
)
from trader.signals import build_stationary_features


def _make_prices(n: int = 120, seed: int = 123) -> np.ndarray:
    """Generate a strictly positive synthetic price trajectory."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(loc=0.002, scale=0.015, size=n)
    return 100.0 * np.exp(np.cumsum(returns))


def test_gymnasium_env_checker_compliance() -> None:
    """Verify CryptoTraderEnv strictly complies with Gymnasium's env_checker."""
    prices = _make_prices(120)
    env = CryptoTraderEnv(crypto_prices=prices, log_ret_window=10, zscore_window=60)
    check_env(env, skip_render_check=True)


def test_no_legacy_or_unspecified_attributes() -> None:
    """Verify legacy attributes have been removed."""
    env = CryptoTraderEnv(crypto_prices=_make_prices(100))
    for removed_name in (
        "window_size",
        "avg_cost_of_holdings",
        "avg_profit",
        "last_action_price",
        "last_portfolio_value",
        "invalid_action_penalty",
        "done",
        "include_portfolio_state",
    ):
        assert not hasattr(env, removed_name), f"Unexpected attribute: {removed_name}"


def test_observation_space_and_cash_hold_zero_reward() -> None:
    """Verify observations align with signals and cash Hold yields 0.0 reward."""
    prices = _make_prices(130, seed=9)
    df = pd.DataFrame({"close": prices})
    expected_price_df = build_stationary_features(
        df, price_col="close", log_ret_window=10, zscore_window=60
    )

    env = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        log_ret_window=10,
        zscore_window=60,
    )
    assert env.observation_space.shape == (27,)
    assert env.observation_space.dtype == np.float32
    assert env.start_step == 60
    assert env.episode_length == 130 - 60 - 1
    assert env.feature_names[-12:] == [
        "log_vr_5",
        "drift_to_noise",
        "mean_pullback_20",
        "log_vr_5_20",
        "drift_to_noise_20",
        "roll_std_20",
        "roll_std",
        "exp_std",
        "autocorr_1",
        "exp_autocorr_1",
        "exp_log_vr_5",
        "position",
    ]

    obs, info = env.reset()
    assert info == {}
    np.testing.assert_allclose(
        obs[:26], expected_price_df.iloc[0].to_numpy(dtype=np.float32), atol=1e-6
    )
    np.testing.assert_allclose(obs[26:], np.zeros(1, dtype=np.float32))

    step_idx = 0
    terminated = False
    while not terminated:
        obs, reward, terminated, truncated, step_info = env.step(int(Actions.Hold))
        step_idx += 1
        assert reward == pytest.approx(0.0, abs=1e-12)
        assert not truncated
        assert "is_success" in step_info
        np.testing.assert_allclose(
            obs[:26],
            expected_price_df.iloc[step_idx].to_numpy(dtype=np.float32),
            atol=1e-6,
        )
        np.testing.assert_allclose(obs[26:], np.zeros(1, dtype=np.float32))

    assert step_idx == env.episode_length


def test_realized_exit_reward_holding_penalty_and_target_profit() -> None:
    """Verify R_exit formula, holding_penalty, and below_target_penalty."""
    prices = np.full(80, 100.0, dtype=np.float64)
    # Add small variation in warmup so std > 0, then set exact trade prices
    prices[:60] = np.linspace(95.0, 100.0, 60)
    prices[60] = 100.0  # Buy at 100.0
    prices[61] = 102.0  # Hold in position
    prices[62] = 110.0  # Sell #1 at 110.0 -> net = (110*0.99 - 100*1.01)/100 = +0.079
    prices[63] = 100.0  # Buy #2 at 100.0 (<= 110.0, no buy-above-last-sell penalty)
    prices[64] = 105.0  # Sell #2 at 105.0 -> net = (105*0.99 - 100*1.01)/100 = +0.0295

    env = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        log_ret_window=10,
        zscore_window=60,
        target_profit=0.05,
        below_target_penalty=0.02,
        holding_penalty=0.0001,
        buy_above_last_sell_penalty=0.01,
    )
    env.reset()
    np.testing.assert_array_equal(env.action_masks(), np.array([True, True, False]))

    # Step 60 -> 61: Buy at 100.0 -> holding penalty -0.0001
    _, rew_buy1, _, _, _ = env.step(int(Actions.Buy))
    assert rew_buy1 == pytest.approx(-0.0001, abs=1e-12)
    np.testing.assert_array_equal(env.action_masks(), np.array([True, False, True]))

    # Step 61 -> 62: Hold in position -> holding penalty -0.0001
    _, rew_hold1, _, _, _ = env.step(int(Actions.Hold))
    assert rew_hold1 == pytest.approx(-0.0001, abs=1e-12)

    # Step 62 -> 63: Sell at 110.0 -> net +0.079 >= 0.05 target -> no penalty
    _, rew_sell1, _, _, _ = env.step(int(Actions.Sell))
    assert rew_sell1 == pytest.approx(0.079, abs=1e-12)
    np.testing.assert_array_equal(env.action_masks(), np.array([True, True, False]))

    # Step 63 -> 64: Buy at 100.0 <= 110.0 last_sell -> only holding penalty -0.0001
    _, rew_buy2, _, _, _ = env.step(int(Actions.Buy))
    assert rew_buy2 == pytest.approx(-0.0001, abs=1e-12)

    # Step 64 -> 65: Sell at 105.0 -> net +0.0295 < 0.05 target -> 0.0095
    _, rew_sell2, _, _, _ = env.step(int(Actions.Sell))
    assert rew_sell2 == pytest.approx(0.0095, abs=1e-12)

    # Unmasked direct Sell while in cash is a safe no-op with 0.0 reward
    balance_after_sell2 = env.balance
    _, rew_noop_sell, _, _, _ = env.step(int(Actions.Sell))
    assert rew_noop_sell == pytest.approx(0.0, abs=1e-12)
    assert env.balance == pytest.approx(balance_after_sell2, abs=1e-12)


def test_condition_aware_shaping_buy_above_last_sell() -> None:
    """Verify soft penalty applies when buying at P_t > P_last_sell."""
    prices = np.linspace(95.0, 100.0, 70)
    prices[60] = 100.0  # Buy #1
    prices[61] = 105.0  # Sell #1 -> last_sell_price = 105.0
    prices[62] = 108.0  # Buy #2 at 108.0 > 105.0 -> incurs buy_above_last_sell_penalty

    env = CryptoTraderEnv(
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        holding_penalty=0.0001,
        buy_above_last_sell_penalty=0.015,
    )
    env.reset()

    env.step(int(Actions.Buy))
    env.step(int(Actions.Sell))
    obs_rebuy, rew_rebuy, _, _, _ = env.step(int(Actions.Buy))

    assert rew_rebuy == pytest.approx(-0.015 - 0.0001, abs=1e-12)
    assert obs_rebuy[26] == pytest.approx(1.0)

    # Unmasked direct Buy while already holding is a safe no-op (only holding penalty)
    holdings_before = env.crypto_holdings
    entry_before = env.entry_price
    _, rew_noop_buy, _, _, _ = env.step(int(Actions.Buy))
    assert rew_noop_buy == pytest.approx(-0.0001, abs=1e-12)
    assert env.crypto_holdings == pytest.approx(holdings_before, abs=1e-12)
    assert env.entry_price == pytest.approx(entry_before, abs=1e-12)


def test_endogenous_portfolio_features_lifecycle() -> None:
    """Verify opt-in sunk-cost features and default position-only observation."""
    prices = _make_prices(120, seed=42)
    env_minimal = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        log_ret_window=10,
        zscore_window=60,
    )
    obs_min0, _ = env_minimal.reset()
    assert obs_min0.shape == (27,)
    assert obs_min0[26] == pytest.approx(0.0)
    obs_min_buy, _, _, _, _ = env_minimal.step(int(Actions.Buy))
    assert obs_min_buy[26] == pytest.approx(1.0)
    obs_min_sell, _, _, _, _ = env_minimal.step(int(Actions.Sell))
    assert obs_min_sell[26] == pytest.approx(0.0)

    env = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        log_ret_window=10,
        zscore_window=60,
        max_holding_steps=100,
        include_sunk_cost_features=True,
    )
    assert env.observation_space.shape == (30,)
    obs0, _ = env.reset()
    np.testing.assert_allclose(obs0[26:], np.zeros(4, dtype=np.float32))

    entry_price = float(prices[env.current_step])
    obs_buy, _, _, _, _ = env.step(int(Actions.Buy))
    price_1 = float(prices[env.current_step])
    assert obs_buy[26] == pytest.approx(1.0)
    assert obs_buy[27] == pytest.approx((price_1 - entry_price) / entry_price, abs=1e-6)
    assert obs_buy[28] == pytest.approx(0.0)
    assert obs_buy[29] == pytest.approx(0.01, abs=1e-6)

    for _ in range(11):
        obs_12, _, _, _, _ = env.step(int(Actions.Hold))
    price_12 = float(prices[env.current_step])
    assert obs_12[26] == pytest.approx(1.0)
    assert obs_12[27] == pytest.approx((price_12 - entry_price) / entry_price, abs=1e-6)
    assert obs_12[29] == pytest.approx(0.12, abs=1e-6)

    sell_price = float(prices[env.current_step])
    obs_sell, _, _, _, _ = env.step(int(Actions.Sell))
    price_after_sell = float(prices[env.current_step])
    assert obs_sell[26] == pytest.approx(0.0)
    assert obs_sell[27] == pytest.approx(0.0)
    assert obs_sell[28] == pytest.approx(
        (price_after_sell - sell_price) / sell_price, abs=1e-6
    )
    assert obs_sell[29] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="Invalid action"):
        env.step(99)


def test_terminal_open_position_evaluates_r_exit_and_guards_post_done() -> None:
    """Verify open position at episode end receives terminal R_exit at P_T."""
    prices = np.linspace(90.0, 100.0, 65)
    prices[60] = 100.0  # Entry
    prices[64] = 90.0  # Final terminal price P_T (loss!)

    env = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        target_profit=0.0,
        below_target_penalty=0.03,
        holding_penalty=0.0001,
    )
    env.reset()

    _, _, terminated, _, info = env.step(int(Actions.Buy))
    final_reward = 0.0
    while not terminated:
        _, final_reward, terminated, _, info = env.step(int(Actions.Hold))

    expected_net = (90.0 * 0.99 - 100.0 * 1.01) / 100.0  # -0.119 < 0.0
    expected_terminal_rew = -0.0001 + expected_net - 0.03
    assert final_reward == pytest.approx(expected_terminal_rew, abs=1e-12)
    assert info["entry_price"] == pytest.approx(100.0)

    with pytest.raises(RuntimeError, match="reset"):
        env.step(int(Actions.Hold))


def test_invalid_env_configuration_raises_value_error() -> None:
    """Verify constructor validates prices, fees, durations, and reward penalties."""
    with pytest.raises(ValueError, match="non-empty"):
        CryptoTraderEnv(crypto_prices=[])

    with pytest.raises(ValueError, match="exceed warmup"):
        CryptoTraderEnv(crypto_prices=np.linspace(100.0, 110.0, 61))

    with pytest.raises(ValueError, match="initial_balance"):
        CryptoTraderEnv(initial_balance=0.0, crypto_prices=_make_prices(100))

    with pytest.raises(ValueError, match="max_holding_steps"):
        CryptoTraderEnv(crypto_prices=_make_prices(100), max_holding_steps=0)

    with pytest.raises(ValueError, match="holding_penalty"):
        CryptoTraderEnv(crypto_prices=_make_prices(100), holding_penalty=-0.001)

    with pytest.raises(ValueError, match="below_target_penalty"):
        CryptoTraderEnv(crypto_prices=_make_prices(100), below_target_penalty=-0.01)

    with pytest.raises(ValueError, match="buy_above_last_sell_penalty"):
        CryptoTraderEnv(
            crypto_prices=_make_prices(100), buy_above_last_sell_penalty=-0.01
        )

    with pytest.raises(ValueError, match="target_profit"):
        CryptoTraderEnv(crypto_prices=_make_prices(100), target_profit=float("nan"))


def test_maskable_ppo_and_callbacks_integration(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify MaskablePPO + DummyVecEnv + EpisodeLogger + EpisodeSummaryCallback."""
    prices = np.linspace(100.0, 180.0, 100)
    base_env = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        log_ret_window=10,
    )
    monitored: Monitor[np.ndarray, int] = Monitor(
        base_env, str(tmp_path), info_keywords=("is_success",)
    )
    vec_env = DummyVecEnv([lambda: monitored])

    log_file = tmp_path / "episode_steps_log.tsv"
    ep_logger = EpisodeLogger(logfile=log_file)
    assert not log_file.exists()

    ep_summary = EpisodeSummaryCallback(verbose=1)
    stop_cb = StopTrainingOnEpisodeCount(max_episodes=2, verbose=0)

    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        policy_kwargs={"net_arch": [32, 32]},
        n_steps=64,
        batch_size=32,
        n_epochs=2,
        seed=1,
        verbose=0,
    )

    total_steps = base_env.episode_length * 2
    with caplog.at_level(logging.INFO, logger="trader.callbacks"):
        model.learn(
            total_timesteps=total_steps + 100,
            callback=CallbackList([ep_logger, ep_summary, stop_cb]),
        )

    logged_df = pd.read_csv(log_file, sep="\t")
    assert len(logged_df) == total_steps
    assert len(logged_df.columns) == 6 + len(base_env.feature_names)
    assert list(logged_df.columns[6:]) == base_env.feature_names
    assert np.all(np.isfinite(logged_df.select_dtypes(include=[np.number]).to_numpy()))

    summary_msgs = [r.message for r in caplog.records if "Episode End" in r.message]
    assert len(summary_msgs) == 2

    # Verify deterministic rollout with action_masks never selects illegal actions
    obs = vec_env.reset()
    done = False
    while not done:
        masks = get_action_masks(vec_env)
        action, _ = model.predict(obs, deterministic=True, action_masks=masks)
        assert bool(masks[0, int(action[0])]) is True
        step_obs, _, dones, _ = vec_env.step(action)
        assert isinstance(step_obs, np.ndarray)
        obs = step_obs
        done = bool(dones[0])


def test_generate_gbm_regimes_properties_and_validation() -> None:
    """Verify GBM regime generator output, trend directions, seeding, and errors."""
    df = generate_gbm_regimes(
        regime_lengths=(80, 50, 70),
        regime_drifts=(0.004, 0.0, -0.004),
        volatility=0.015,
        ou_theta=0.15,
        ou_sigma=0.02,
        initial_price=125.0,
        seed=7,
    )
    assert list(df.columns) == ["timestamp", "close_eur"]
    assert len(df) == 200
    prices = df["close_eur"].to_numpy()
    assert prices[0] == pytest.approx(125.0)
    assert np.all(np.isfinite(prices))
    assert np.all(prices > 0.0)

    df_same = generate_gbm_regimes(
        regime_lengths=(80, 50, 70),
        regime_drifts=(0.004, 0.0, -0.004),
        volatility=0.015,
        ou_theta=0.15,
        ou_sigma=0.02,
        initial_price=125.0,
        seed=7,
    )
    np.testing.assert_allclose(prices, df_same["close_eur"].to_numpy())

    # Deterministic drift verification with zero volatility and zero OU swings
    up = generate_gbm_regimes(
        regime_lengths=(20,),
        regime_drifts=(0.005,),
        volatility=0.0,
        ou_theta=0.0,
        ou_sigma=0.0,
        initial_price=100.0,
    )["close_eur"].to_numpy()
    assert np.all(np.diff(up) > 0.0)

    flat = generate_gbm_regimes(
        regime_lengths=(20,),
        regime_drifts=(0.0,),
        volatility=0.0,
        ou_theta=0.0,
        ou_sigma=0.0,
        initial_price=100.0,
    )["close_eur"].to_numpy()
    np.testing.assert_allclose(flat, np.full(20, 100.0))

    down = generate_gbm_regimes(
        regime_lengths=(20,),
        regime_drifts=(-0.005,),
        volatility=0.0,
        ou_theta=0.0,
        ou_sigma=0.0,
        initial_price=100.0,
    )["close_eur"].to_numpy()
    assert np.all(np.diff(down) < 0.0)

    with pytest.raises(ValueError, match="same length"):
        generate_gbm_regimes(regime_lengths=(10, 20), regime_drifts=(0.0,))
    with pytest.raises(ValueError, match="volatility"):
        generate_gbm_regimes(volatility=-0.1)
    with pytest.raises(ValueError, match="ou_theta"):
        generate_gbm_regimes(ou_theta=1.5)
    with pytest.raises(ValueError, match="initial_price"):
        generate_gbm_regimes(initial_price=0.0)


def test_env_reset_generates_new_gbm_series_each_time() -> None:
    """Verify CryptoTraderEnv regenerates a new GBM series upon reset()."""
    env = CryptoTraderEnv(
        initial_balance=1000.0,
        log_ret_window=10,
        zscore_window=60,
    )
    check_env(env, skip_render_check=True)

    obs1, _ = env.reset(seed=101)
    prices1 = env.crypto_prices.copy()

    obs2, _ = env.reset()
    prices2 = env.crypto_prices.copy()

    assert prices1.shape == prices2.shape
    assert not np.allclose(prices1, prices2)
    assert not np.allclose(obs1, obs2)

    obs3, _ = env.reset(seed=101)
    np.testing.assert_allclose(prices1, env.crypto_prices)
    np.testing.assert_allclose(obs1, obs3)


def test_sample_gbm_scenario_and_presets() -> None:
    """Verify canonical GBM_SCENARIOS presets, uniform sampling, and validation."""
    expected_scenarios = {
        "range_bound",
        "high_beta_pullbacks",
        "boom_and_bust",
        "steady_grind",
    }
    assert set(GBM_SCENARIOS.keys()) == expected_scenarios

    for name in expected_scenarios:
        chosen, df = sample_gbm_scenario(scenarios=(name,), seed=12)
        assert chosen == name
        assert len(df) == 355
        prices = df["close_eur"].to_numpy()
        assert np.all(np.isfinite(prices))
        assert np.all(prices > 0.0)

    chosen_a, df_a = sample_gbm_scenario(seed=42)
    chosen_b, df_b = sample_gbm_scenario(seed=42)
    assert chosen_a == chosen_b
    np.testing.assert_allclose(
        df_a["close_eur"].to_numpy(), df_b["close_eur"].to_numpy()
    )

    rng = np.random.default_rng(0)
    seen = {sample_gbm_scenario(seed=rng)[0] for _ in range(40)}
    assert seen == expected_scenarios

    with pytest.raises(ValueError, match="non-empty"):
        sample_gbm_scenario(scenarios=())
    with pytest.raises(ValueError, match="Unknown GBM scenario"):
        sample_gbm_scenario(scenarios=("not_a_scenario",))


def test_env_multi_scenario_sampling_and_callbacks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify CryptoTraderEnv samples scenarios on reset() and exposes info['scenario']."""
    all_scenarios = tuple(GBM_SCENARIOS.keys())
    env = CryptoTraderEnv(
        initial_balance=1000.0,
        log_ret_window=10,
        zscore_window=60,
        gbm_scenarios=all_scenarios,
    )
    check_env(env, skip_render_check=True)
    assert env.current_scenario in GBM_SCENARIOS

    obs1, reset_info1 = env.reset(seed=7)
    scenario1 = env.current_scenario
    prices1 = env.crypto_prices.copy()
    assert reset_info1["scenario"] == scenario1
    _, _, _, _, step_info = env.step(int(Actions.Hold))
    assert step_info["scenario"] == scenario1

    obs1_repeat, reset_info1_repeat = env.reset(seed=7)
    assert env.current_scenario == scenario1
    assert reset_info1_repeat["scenario"] == scenario1
    np.testing.assert_allclose(prices1, env.crypto_prices)
    np.testing.assert_allclose(obs1, obs1_repeat)

    seen_scenarios: set[str | None] = set()
    for _ in range(40):
        env.reset()
        seen_scenarios.add(env.current_scenario)
    assert seen_scenarios == set(GBM_SCENARIOS.keys())

    with pytest.raises(ValueError, match="non-empty"):
        CryptoTraderEnv(gbm_scenarios=())
    with pytest.raises(ValueError, match="Unknown GBM scenario"):
        CryptoTraderEnv(gbm_scenarios=("unknown_regime",))

    monitored: Monitor[np.ndarray, int] = Monitor(
        CryptoTraderEnv(
            initial_balance=1000.0,
            gbm_scenarios=("boom_and_bust",),
        ),
        str(tmp_path),
        info_keywords=("is_success", "scenario"),
    )
    vec_env = DummyVecEnv([lambda: monitored])
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        policy_kwargs={"net_arch": [16, 16]},
        n_steps=64,
        batch_size=32,
        n_epochs=1,
        seed=1,
        verbose=0,
    )
    with caplog.at_level(logging.INFO, logger="trader.callbacks"):
        model.learn(
            total_timesteps=320,
            callback=CallbackList(
                [
                    EpisodeSummaryCallback(verbose=1),
                    StopTrainingOnEpisodeCount(max_episodes=1, verbose=0),
                ]
            ),
        )
    summary_msgs = [r.message for r in caplog.records if "Episode End" in r.message]
    assert len(summary_msgs) == 1
    assert "scenario=boom_and_bust" in summary_msgs[0]
    monitor_df = pd.read_csv(tmp_path / "monitor.csv", skiprows=1)
    assert list(monitor_df["scenario"]) == ["boom_and_bust"]


def test_custom_success_functions_and_baseline_value() -> None:
    """Verify baseline_value and pluggable success_fn options across bull/bear paths."""
    # Bullish path: 100.0 at start_step=60 -> 120.0 at terminal step=64
    bull_prices = np.linspace(95.0, 100.0, 65)
    bull_prices[60:] = np.linspace(100.0, 120.0, 5)

    env_bh = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=bull_prices,
        transaction_fee_percent=0.01,
        success_fn=success_vs_buy_and_hold,
    )
    env_gross = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=bull_prices,
        transaction_fee_percent=0.01,
        success_fn=success_vs_gross_buy_and_hold,
    )

    env_bh.reset()
    env_gross.reset()
    terminated = False
    info_bh: dict[str, object] = {}
    info_gross: dict[str, object] = {}
    while not terminated:
        _, _, terminated, _, info_bh = env_bh.step(int(Actions.Hold))
        _, _, _, _, info_gross = env_gross.step(int(Actions.Hold))

    assert env_bh.get_baseline_value(include_fee=True) == pytest.approx(1188.0)
    assert env_bh.get_baseline_value(include_fee=False) == pytest.approx(1200.0)
    assert info_bh["baseline_value"] == pytest.approx(1188.0)
    assert info_bh["is_success"] is False
    assert info_gross["is_success"] is False

    # Bearish path: 100.0 at start_step=60 -> 80.0 at terminal step=64
    bear_prices = np.linspace(95.0, 100.0, 65)
    bear_prices[60:] = np.linspace(100.0, 80.0, 5)

    env_bear_bh = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=bear_prices,
        transaction_fee_percent=0.01,
        success_fn=success_vs_buy_and_hold,
    )
    env_bear_init = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=bear_prices,
        transaction_fee_percent=0.01,
        success_fn=success_vs_initial_balance,
    )

    env_bear_bh.reset()
    env_bear_init.reset()
    terminated = False
    info_bear_bh: dict[str, object] = {}
    info_bear_init: dict[str, object] = {}
    while not terminated:
        _, _, terminated, _, info_bear_bh = env_bear_bh.step(int(Actions.Hold))
        _, _, _, _, info_bear_init = env_bear_init.step(int(Actions.Hold))

    assert info_bear_bh["baseline_value"] == pytest.approx(792.0)
    assert info_bear_bh["is_success"] is True
    assert info_bear_init["is_success"] is False

    # Pure Buy-and-Hold matches fee-adjusted baseline within float rounding -> True
    for terminal_price in (137.37, 121.28, 73.19, 100.0):
        bh_prices = np.linspace(95.0, 100.0, 65)
        bh_prices[60:] = np.linspace(100.0, terminal_price, 5)
        env_exact = CryptoTraderEnv(
            initial_balance=1000.0,
            crypto_prices=bh_prices,
            transaction_fee_percent=0.005,
            success_fn=success_vs_buy_and_hold,
        )
        env_exact.reset()
        _, _, terminated, _, info_exact = env_exact.step(int(Actions.Buy))
        while not terminated:
            _, _, terminated, _, info_exact = env_exact.step(int(Actions.Hold))
        assert info_exact["is_success"] is True

    # Zero-fee Pure Buy-and-Hold matches gross Buy-and-Hold -> True
    env_gross_exact = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=bull_prices,
        transaction_fee_percent=0.0,
        success_fn=success_vs_gross_buy_and_hold,
    )
    env_gross_exact.reset()
    _, _, terminated, _, info_gross_exact = env_gross_exact.step(int(Actions.Buy))
    while not terminated:
        _, _, terminated, _, info_gross_exact = env_gross_exact.step(int(Actions.Hold))
    assert info_gross_exact["is_success"] is True


def test_custom_reward_functions_step_excess_and_hybrid_terminal() -> None:
    """Verify reward_step_excess_return, reward_hybrid_terminal_excess, and validation."""
    prices = np.linspace(95.0, 100.0, 65)
    prices[60] = 100.0
    prices[61] = 110.0  # +10%
    prices[62] = 99.0  # -10%
    prices[63] = 105.0
    prices[64] = 120.0

    env_excess = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        reward_fn=reward_step_excess_return,
    )
    env_excess.reset()
    _, rew_up, _, _, _ = env_excess.step(int(Actions.Hold))
    assert rew_up == pytest.approx(-0.10, abs=1e-12)
    _, rew_down, _, _, _ = env_excess.step(int(Actions.Hold))
    assert rew_down == pytest.approx(+0.10, abs=1e-12)

    env_realized = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        reward_fn=reward_realized_trade,
    )
    env_hybrid = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        reward_fn=reward_hybrid_terminal_excess,
    )
    env_realized.reset()
    env_hybrid.reset()

    # Step 60->61 (Hold in cash): intermediate steps match reward_realized_trade
    _, r_real_1, _, _, _ = env_realized.step(int(Actions.Hold))
    _, r_hyb_1, _, _, _ = env_hybrid.step(int(Actions.Hold))
    assert r_hyb_1 == pytest.approx(r_real_1, abs=1e-12)

    terminated = False
    r_real_last = 0.0
    r_hyb_last = 0.0
    info_hyb: dict[str, object] = {}
    while not terminated:
        _, r_real_last, _, _, _ = env_realized.step(int(Actions.Hold))
        _, r_hyb_last, terminated, _, info_hyb = env_hybrid.step(int(Actions.Hold))

    expected_excess = (1000.0 - float(info_hyb["baseline_value"])) / 1000.0
    assert r_hyb_last == pytest.approx(r_real_last + expected_excess, abs=1e-12)

    with pytest.raises(TypeError, match="reward_fn"):
        CryptoTraderEnv(crypto_prices=prices, reward_fn="invalid")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="success_fn"):
        CryptoTraderEnv(crypto_prices=prices, success_fn="invalid")  # type: ignore[arg-type]


def test_reward_baseline_delta_and_vs_baseline_ratio() -> None:
    """Verify reward_baseline_delta telescoping property and reward_vs_baseline_ratio."""
    prices = np.linspace(95.0, 100.0, 65)
    prices[60] = 100.0
    prices[61] = 110.0
    prices[62] = 99.0
    prices[63] = 105.0
    prices[64] = 120.0

    env_delta = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        reward_fn=reward_baseline_delta,
    )
    env_delta.reset()
    v0 = env_delta.initial_balance
    b0 = env_delta.get_baseline_value(include_fee=True)  # 990.0

    # Step 60 -> 61: Hold in cash (portfolio stays 1000, baseline goes 990 -> 1089)
    _, r1, _, _, info1 = env_delta.step(int(Actions.Hold))
    expected_r1 = ((1000.0 - 1089.0) - (v0 - b0)) / v0
    assert r1 == pytest.approx(expected_r1, abs=1e-12)

    total_reward = r1
    terminated = False
    info_last = info1
    for action in (int(Actions.Buy), int(Actions.Hold), int(Actions.Sell)):
        _, r_step, terminated, _, info_last = env_delta.step(action)
        total_reward += r_step
    assert terminated is True

    expected_total = (
        (float(info_last["portfolio_value"]) - float(info_last["baseline_value"]))
        - (v0 - b0)
    ) / v0
    assert total_reward == pytest.approx(expected_total, abs=1e-12)

    env_ratio = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.01,
        reward_fn=reward_vs_baseline_ratio,
    )
    env_ratio.reset()
    _, r_ratio_1, _, _, info_ratio_1 = env_ratio.step(int(Actions.Hold))
    b1 = float(info_ratio_1["baseline_value"])
    v1 = float(info_ratio_1["portfolio_value"])
    assert r_ratio_1 == pytest.approx((v1 - b1) / b1, abs=1e-12)


def test_gbm_scenarios_forwards_gbm_kwargs_for_minute_resolution() -> None:
    """Verify gbm_kwargs (dt, duration_days) forward into env and multi-scale signals."""
    from trader.random_walk import DT_MINUTE, MINUTES_PER_DAY

    duration_days = 202.0
    expected_steps = int(duration_days * MINUTES_PER_DAY)
    env = CryptoTraderEnv(
        gbm_scenarios=("range_bound",),
        gbm_kwargs={"dt": DT_MINUTE, "duration_days": duration_days},
    )
    assert env.crypto_prices.shape[0] == expected_steps
    assert env.start_step == 200 * MINUTES_PER_DAY
    assert env.observation_space.shape == (50,)
    assert env.price_features.dtype == np.float32
    assert "norm_log_ret_2w" in env.feature_names
    assert "norm_log_ret_50d" in env.feature_names
    assert "norm_log_ret_200d" in env.feature_names
    assert "ema_cross_50d_200d" in env.feature_names
    assert "log_vr_1d_2w" in env.feature_names
    assert env.current_scenario == "range_bound"

    obs, info = env.reset(seed=7)
    assert env.crypto_prices.shape[0] == expected_steps
    assert info["scenario"] == "range_bound"
    assert obs.shape == (50,)
    assert np.all(np.isfinite(obs))

    # Explicit dt works for precomputed minute price arrays
    env_explicit = CryptoTraderEnv(crypto_prices=env.crypto_prices, dt=DT_MINUTE)
    assert env_explicit.observation_space.shape == (50,)
    assert env_explicit.start_step == 200 * MINUTES_PER_DAY

    # Series shorter than the 200-day multi-scale warmup raises ValueError
    with pytest.raises(ValueError, match="exceed warmup"):
        CryptoTraderEnv(
            gbm_scenarios=("range_bound",),
            gbm_kwargs={"dt": DT_MINUTE, "duration_days": 1.0},
        )

    # Legacy feature_set='v1' preserves 40-dim obs and 14-day warmup
    env_v1 = CryptoTraderEnv(
        gbm_scenarios=("range_bound",),
        gbm_kwargs={"dt": DT_MINUTE, "duration_days": 16.0},
        feature_set="v1",
    )
    assert env_v1.start_step == 14 * MINUTES_PER_DAY
    assert env_v1.observation_space.shape == (40,)
    obs_v1, _ = env_v1.reset(seed=7)
    assert obs_v1.shape == (40,)
    assert np.all(np.isfinite(obs_v1))


def test_env_explicit_dt_overrides_gbm_kwargs_and_rejects_invalid_dt() -> None:
    """Verify explicit dt overrides gbm_kwargs['dt'] and rejects bool/non-numeric."""
    from trader.random_walk import DT_DAILY, DT_MINUTE

    env = CryptoTraderEnv(
        gbm_scenarios=("range_bound",),
        gbm_kwargs={"dt": DT_MINUTE, "duration_days": 1.0},
        dt=DT_DAILY,
    )
    assert env.dt == DT_DAILY
    assert env.start_step == 60
    assert env.observation_space.shape == (27,)
    assert "norm_log_ret" in env.feature_names

    for bad_dt in (True, False, "1.0"):
        with pytest.raises(ValueError, match="dt"):
            CryptoTraderEnv(crypto_prices=_make_prices(100), dt=bad_dt)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="dt"):
            CryptoTraderEnv(
                gbm_scenarios=("range_bound",),
                gbm_kwargs={"dt": bad_dt, "duration_days": 1.0},
            )


def test_decision_interval_steps_advances_clock_and_preserves_telescoping() -> None:
    """Verify decision_interval_steps advances by k ticks, clamps at end, and telescopes."""
    from trader.rewards import reward_step_excess_log_return

    rng = np.random.default_rng(123)
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=125)))
    env = CryptoTraderEnv(
        initial_balance=1000.0,
        crypto_prices=prices,
        transaction_fee_percent=0.005,
        reward_fn=reward_step_excess_log_return,
        include_sunk_cost_features=True,
        decision_interval_steps=10,
    )
    # start_step=60, last_idx=124 -> remaining_ticks=64 -> ceil(64/10) = 7 steps
    assert env.start_step == 60
    assert env.episode_length == 7

    obs, _ = env.reset()
    assert env.current_step == 60

    steps_visited = [env.current_step]
    total_reward = 0.0
    terminated = False
    actions = [
        Actions.Buy,
        Actions.Hold,
        Actions.Sell,
        Actions.Buy,
        Actions.Hold,
        Actions.Hold,
        Actions.Hold,
    ]
    for act in actions:
        obs, r, terminated, truncated, info = env.step(int(act))
        assert truncated is False
        steps_visited.append(env.current_step)
        total_reward += r
        assert 0.0 <= float(obs[-1]) <= 1.0

    assert terminated is True
    assert steps_visited == [60, 70, 80, 90, 100, 110, 120, 124]

    expected_total = float(
        np.log(float(info["portfolio_value"]) / env.initial_balance)
        - np.log(prices[-1] / prices[60])
    )
    assert total_reward == pytest.approx(expected_total, abs=1e-12)


@pytest.mark.parametrize("bad_interval", [0, -5, True, False, 2.5, "60"])
def test_decision_interval_steps_rejects_invalid_values(bad_interval: object) -> None:
    """Verify invalid decision_interval_steps values raise ValueError."""
    prices = np.linspace(100.0, 110.0, 80)
    with pytest.raises(ValueError, match="decision_interval_steps"):
        CryptoTraderEnv(
            crypto_prices=prices,
            decision_interval_steps=bad_interval,  # type: ignore[arg-type]
        )
