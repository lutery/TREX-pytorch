# AGENTS.md

Research code — no tests, lint, CI, or pinned dependencies. Verify anything below before changing it.

## What this is

PyTorch implementation of TREX (inverse RL from observations, arXiv:1904.06387), partial-trajectory variant. Two independent stages:

1. **`train_trex.py`** (repo root) — trains a `RewardNet` (root `models.py`) from ranked demo files via `dataset.py`. Only uses a standard Gym env to read obs/action dims and seed; never steps it.
2. **`pytorch-trpo/main_trex.py`** — TRPO (from ikostrikov/pytorch-trpo) against the learned reward, injected into a custom env via `env.set_reward_net()`. `pytorch-trpo/main.py` is vanilla TRPO with the true reward.

`models.py` exists in both the root (`RewardNet`) and `pytorch-trpo/` (`Policy`, `Value`) with different contents.

## Setup

- `requirements.txt` is unpinned and incomplete: the code also needs `scipy`, `tensorboard`, `numpy`.
- Written against the pre-0.26 Gym API (`env.seed()`, 4-tuple `step()`) and `mujoco-py`. Unpinned `gym` installs ≥0.26 where both are gone — needs `gym<0.26`.
- `custom_envs/` must be on `sys.path` as a root so `hopper` and `walker2d` are top-level packages (not `custom_envs.hopper`). README does this via `cd custom_envs && pip install -e .` (`setup.py` lists no packages); `PYTHONPATH=custom_envs` is equivalent.
- Custom env IDs `CustomHopper-v0` / `CustomWalker2d-v0` are registered as a side effect of `import hopper` / `import walker2d` — import before `gym.make()`. Standard `Hopper-v3` etc. do not accept `reward_mode` or `set_reward_net`.

## Running

- Run `train_trex.py` from the repo root; run `pytorch-trpo/*.py` from `pytorch-trpo/` (sibling-module imports).
- The full training command is in `README.md`. Gotchas:
  - Flag is `--train_traj_nums` (README prose says `--train_traj_num`); one int per `--train_demo_files` entry, index-aligned.
  - `--output_model_path`, `--traj_len`, `--train_demo_files`, `--test_demo_files` have no argparse default but are used unconditionally — always pass them.
  - `--mode` sets the reward-net input dim: `state_only`=obs, `state_action`=obs+action, `state_pair`=2·obs. Must match between training and `main_trex.py`.
  - `--seed` does not reach dataset pair sampling (hard-coded 1234 in `dataset.py`).
  - Hard-coded caps: ≤~5000 train batches and ≤~10000 test batches per epoch. Evaluation + checkpointing happen only every `--save-interval` epochs, *before* that epoch's training; `--output_model_path` ends up holding the best-test-accuracy checkpoint, not the last.
- `main_trex.py` checkpoints to `<output_path>/epoch_%07d_rew_%.2f.pth` as `{'policy', 'value'}`; eval is 20 episodes on `--test-env-name` with seed 1234.
- `pytorch-trpo/*.py` sets the global default tensor to float64; the reward net is explicitly float32 (`.float()`, `compute_reward` casts).
- `.pth` is gitignored (checkpoints); `demo/*.pt` are tracked (data).

## Demo data

- `demo/*.pt` are pickle dicts: `traj` (500 trajectories), `reward` (per-step lists), `confidence` (unused by code). Each step is a `float64` array `[obs, action]` (Hopper: 11+3); a trajectory has T+1 steps with a dummy final action, and `reward` has T entries.
- `rew_X` in a filename is the mean episode return of that file's 500 trajs — the ranking signal between files.
- No demo-collection script is in the repo, and `main.py` saves no checkpoints.

## Known broken paths

- `pytorch-trpo/main_trex.py` fails at import: it imports `swimmer`, `reacher`, `inverted_double_pendulum`, `halfcheetah`, which don't exist in `custom_envs/`. It also uses `RewardNet`, which is not defined in `pytorch-trpo/models.py` (only in root `models.py`).
- `--dataset_mode traj` references `dataset.RankingTrajDataset`, which doesn't exist (`RankingLimitTrajDataset` does). Only `partial` works.
- `state_pair` mode: `obseravtion` typo in both custom envs' `step()`.
- `state_action_state` exists only in the custom envs, not in training.
- README's test command passes `--env-name Hopper-v0`; the learned-reward path requires `CustomHopper-v0`.
