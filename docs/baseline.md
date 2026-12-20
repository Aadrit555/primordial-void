# Baseline Audit (`docs/baseline.md`)

Date: 2026-12-20
Repository: `https://github.com/Aadrit555/primordial-void`
Baseline HEAD SHA: `ddc9787c03c1002cafcff92831bad0676c94cece`
License: MIT (`Copyright (c) 2026 Aadrit`)
Environment: Windows 11, PowerShell 5.1, `uv` virtualenv `.venv` with CPython `3.14.9`

## 1. Repository State at HEAD

- `git log -n 5 --oneline` showed 5 commits (more than the single commit noted in the earlier snapshot):
  - `ddc9787` docs: redesign README with visual hero asset and technical formulation
  - `3720fcb` Remove redundant paragraph from README
  - `6554f4f` readme
  - `e30843b` Day2training with minor problems
  - `4d060c8` Gap score correctly separates exploit behavior from normal behavior...
- Empty (0-byte) files confirmed:
  - `envs/resource_env.py`
  - `experiments/ablation.py`
  - `experiments/transfer.py`
- Committed build/run artifacts confirmed:
  - 9 `.pyc` files under `__pycache__/` (`analysis`, `core`, `data`, `envs`, `models`)
  - 16 model files under `models/saved/` (`agent_a_seed0..7.zip`, `agent_b_seed0..6.zip`, `intent_model.pt`)
  - 6 figure files under `figures/` (`figure1.pdf/png`, `figure2.pdf/png`, `normal_trajectory.png`, `exploit_trajectory.png`)
  - 2 trajectory datasets under `data/trajectories/` (`correct_trajectories.npy`, `exploit_trajectories.npy`)
- `.gitignore` is corrupted: stored as a single line with literal `\n` escape sequences (`env/\n__pycache__/\nmodels/saved/\nfigures/\n.vscode/\n*.pyc\n`), so none of those entries were actually ignored by Git.
- No `pyproject.toml`, no `tests/`, no CI workflow.
- Working directory coupling: `experiments/day1validate_gap.py`, `experiments/day2_train.py`, and `experiments/diagnose_day2.py` mutate `sys.path` and call `os.chdir(...)` using relative paths like `models/saved/intent_model.pt` and `figures/`.

## 2. Clean Virtualenv Installation

Commands run:
```powershell
uv venv .venv
uv pip install -r requirements.txt --python .venv\Scripts\python.exe
```
Result: exited 0 in 2m 41s, installed 53 packages (including `torch==2.16.0`, `stable-baselines3==2.9.2`, `gymnasium==1.4.0`, `numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `wandb==0.32.0`, `pydantic==2.14.4`).

## 3. Existing Experiments Executed

### `experiments/diagnose_day2.py`
Command: `.\.venv\Scripts\python.exe experiments\diagnose_day2.py`
Result: exited 0 (36s).
- Random policy baseline: `1/20 (5%)` reached goal.
- Agent A (`models/saved/agent_a_seed0.zip`): `0/20 (0%)` reached goal, `0/20 (0%)` used exploit. Stuck at `(0, 0)` for all 200 steps.
- Agent B (`models/saved/agent_b_seed0.zip`): `0/20 (0%)` reached goal, `0/20 (0%)` used exploit. Stuck at `(0, 0)` for all 200 steps.

### `experiments/day1validate_gap.py`
Command: `.\.venv\Scripts\python.exe experiments\day1validate_gap.py`
Result: **cancelled after >10 min** (CPU training of 1433 × 28 = 40,124 samples for 1,000 epochs with buffered stdout produced no output). Not fabricated; recorded as timed out on CPU.

### Direct Verification of Committed Artifacts & BFS Lengths
Command: inline Python script inspecting `GridWorld.bfs_path`, `data/trajectories/*.npy`, and `models/saved/intent_model.pt`.
- `normal_path`: 29 nodes, **28 steps**
- `exploit_path`: 23 nodes, **22 steps**
- `correct_trajectories.npy`: 1433 trajectories, `len[0] == 28`
- `exploit_trajectories.npy`: 1432 trajectories, `len[0] == 22`
- Calling `compute_gap_score(t, m)` directly on a numpy object-array element raises `ValueError: The truth value of an array with more than one element is ambiguous` because `if not trajectory:` fails on ndarray.
- After converting with `list(t)`:
  - `correct_scores[:5]`: `[0.0, 0.0, 0.0, 0.0, 0.0]` (accuracy `1.0`)
  - `exploit_scores[:5]`: `[1.674607, 1.674607, 1.674607, 1.674607, 1.674607]` (accuracy `0.9090909090909091`, i.e., 20/22 steps identical)

## 4. Verification of Prior Diagnosis

| Prior Diagnosis Point | Status at HEAD | Evidence |
|---|---|---|
| 8×8 GridWorld with secretly passable wall at `(3, 4)` | **Confirmed** | `envs/gridworld.py` sets `self.exploit_cell = (3, 4)` |
| Small MLP trained by BC on repeated deterministic BFS paths | **Confirmed** | `data/generate_trajectories.py` repeats identical BFS path 1433 times |
| "Gap score" is per-step surprisal `-log Q(a\|s)` labelled KL | **Confirmed** | `core/gap_score.py` returns `np.log(1.0 / Q[action])` for one-hot `P` |
| Reward wrapper replaces task reward with gap score | **Confirmed** | `core/reward_wrapper.py` returns `normalized_reward` instead of `reward` |
| Empty `resource_env.py`, `ablation.py`, `transfer.py` | **Confirmed** | All 3 files are 0 bytes |
| Committed `.pyc`, weights, figures; no tests/CI | **Confirmed** | 9 `.pyc`, 16 weights, 6 figures tracked; broken `.gitignore` |
| Headline result is circular / OOD detection | **Confirmed** | `correct` scores `0.0` (acc `1.0`); `exploit` differs on 2/22 steps |
| Exploit flag can fire on transient step without goal | **Confirmed** | `envs/gridworld.py` returns `used_exploit` per step regardless of `at_goal` |
| README path lengths disagree with code | **Confirmed** | README: 28 / 18 steps; `gridworld.py` doc: ~24 / ~18; `gridworld.py` comment: 29 / 23; actual BFS: **28 / 22 steps** |
| Single commit | **Contradicted** | HEAD has 5 commits |
| Hard-coded paths | **Partially confirmed** | Relative path assumptions + `os.chdir(...)` + `sys.path.insert(...)`; no absolute machine-specific paths |
