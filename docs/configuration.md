# Training Configuration & Resume Precedence

Training is configured via [`TrainingConfig`](../src/trader/config.py) (YAML or JSON) and invoked through `trader.learn`.

## CLI Usage

```bash
# Fresh run with a config file
uv run python -m trader.learn --config configs/default.yaml

# Resume from an MLflow run with default budget/eval settings
uv run python -m trader.learn --resume-run-id <RUN_ID>

# Resume with a custom fine-tuning config
uv run python -m trader.learn --config configs/finetune.yaml --resume-run-id <RUN_ID>

# Resume and reset SB3 timestep counter / schedules from scratch
uv run python -m trader.learn --config configs/finetune.yaml --resume-run-id <RUN_ID> --reset-num-timesteps
```

See [`configs/default.yaml`](../configs/default.yaml) for a full training config and [`configs/finetune.yaml`](../configs/finetune.yaml) for a minimal resume/fine-tuning config.

## Parameter Precedence on `--resume-run-id`

When `--resume-run-id` is combined with `--config`, parameters are resolved from either the **parent MLflow run** or the **`--config` file** (falling back to `TrainingConfig` defaults when `--config` is omitted or a field is left out):

| Parameter Group | Fields | Source on Resume | Notes |
| :--- | :--- | :--- | :--- |
| **Environment** | `env.*` (`initial_balance`, `transaction_fee_percent`, `log_ret_window`, `zscore_window`, `include_sunk_cost_features`, `decision_interval_steps`, `scenarios`, `dt`, `gbm_kwargs`, `reward_fn`, `success_fn`) | **Parent MLflow run** (`env_config.json`) | Locked to parent so observation shape, features, and `VecNormalize` stats stay compatible. Any `env:` section in `--config` is ignored. |
| **Policy & Normalization State** | Model weights, `VecNormalize` running mean/var | **Parent MLflow run** (`model` bundle) | `VecNormalize` is restored in training mode (`training=True`, `norm_reward=True`). |
| **PPO Model Hyperparameters** | `ppo.policy`, `ppo.policy_kwargs`, `ppo.n_steps`, `ppo.batch_size`, `ppo.n_epochs`, `ppo.gamma`, `ppo.gae_lambda` | **Parent MLflow run** (saved `.zip` checkpoint) | Loaded from the checkpoint and written back into the resolved config logged to MLflow. |
| **PPO Schedules** (default, without `--reset-num-timesteps`) | `ppo.initial_lr`, `ppo.final_lr`, `ppo.initial_ent_coef`, `ppo.final_ent_coef` | **Parent ending value**, unless explicitly set in `--config` | Omitted start values continue from the parent run's ending LR / entropy coef (and omitted `final_*` is clamped to `min(default_final, parent_end)`). Explicitly specified values in `--config` override the parent for warm restarts. |
| **PPO Schedules** (with `--reset-num-timesteps`) | `ppo.initial_lr`, `ppo.final_lr`, `ppo.initial_ent_coef`, `ppo.final_ent_coef` | **`--config`** (or `TrainingConfig` defaults) | SB3 `num_timesteps` resets to `0`; schedules run fresh from `initial_*` to `final_*`. |
| **Training Budget & Workers** | `num_episodes_to_train`, `envs_per_scenario` | **`--config`** (or `TrainingConfig` defaults) | Controls additional episodes trained in the resumed run and parallel worker count. |
| **Evaluation** | `eval.eval_every_n_episodes`, `eval.eval_n_episodes`, `eval.eval_seed`, `eval.eval_batch_size` | **`--config`** (or `TrainingConfig` defaults) | Controls periodic validation cadence and batching. |
| **Output Paths** | `log_dir`, `model_save_path`, `vec_normalize_path` | **`--config`** (or `TrainingConfig` defaults) | Local paths for logs and best-checkpoint outputs. |

### Implementation Reference

- CLI & resume resolution: [`parse_args`](../src/trader/learn.py), [`prepare_resumed_training`](../src/trader/learn.py), [`resolve_resume_schedule_bounds`](../src/trader/learn.py) in [`src/trader/learn.py`](../src/trader/learn.py).
- Schema defaults & validation: [`EnvConfig`, `PPOConfig`, `EvalConfig`, `TrainingConfig`](../src/trader/config.py).
