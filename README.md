# SO-101 Physical AI Manipulation (ACT & Diffusion Policy)

End-to-end simulation data collection, trajectory optimization, and imitation learning pipeline for an **SO-101 6-DoF robotic arm** picking up a **red cube and placing it in a green box** amidst three distractor cubes in MuJoCo (`lerobot/so101-tabletop-mujoco`).

**Action Chunking with Transformers (ACT)** and **Diffusion Policy** are both trained on optimizer-generated expert and recovery demonstrations, then evaluated over 125 rollouts each.

## Evaluation Results

Success means the red cube ends up resting inside the box. Seeds are grouped by each policy's own training data:

- **Trained:** the seed has a demonstration in the training set.
- **Expert Fail:** the privileged expert failed on the seed in at least one collection run, and it is not in the training set.
- **Unseen:** any other seed that is not in the training set.

| Policy | Inference | Trained | Expert Fail | Unseen | Overall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ACT** | Temporal ensembling (`coeff=0.01`) | **20 / 20** (100.0%) | not tested | **82 / 105** (78.1%) | **102 / 125** (81.6%) |
| **Diffusion Policy** | DDIM, 15 steps | **26 / 31** (83.9%) | **10 / 19** (52.6%) | **61 / 75** (81.3%) | **97 / 125** (77.6%) |

The two runs drew different seed mixes, so compare them on the **74 unseen seeds both policies ran**: ACT placed 57 (77.0%) and Diffusion Policy 61 (82.4%). A gap of 4 episodes is too small to rank them with confidence.

Diffusion's 75 unseen seeds are those 74 plus 1 other seed outside its training set (not placed).

### Audit trail

- Per-episode metrics: [`results/act_results.json`](results/act_results.json) and [`results/diffusion_results.json`](results/diffusion_results.json) (`max_steps=700`, 30 FPS).
- Per-seed training status: [`results/expert_reports/`](results/expert_reports/). [`recoveryD_250.json`](results/expert_reports/recoveryD_250.json) lists ACT's training seeds and [`recovery_final.json`](results/expert_reports/recovery_final.json) Diffusion Policy's.

The `newD_200` expert report was merged from three collection runs over consecutive seeds and originally listed only successes. Its 37 failed seeds were recovered from the gaps in each run's seed range, matching each run's recorded attempt count, and are marked `inferred_from_seed_gap`.

The `group` field in the evaluation logs records how `runit.py` drew each seed, using an expert report that differs from the training set (Diffusion Policy's came from `dataset_ep200`). The logs are left as recorded; the table applies the training status above, which moves 16 seeds from `expert_fail` to Trained, 4 from `trained` to Expert Fail, and 1 from `trained` to Unseen. ACT's seeds were drawn from the successes-only version of `newD_200`, kept as [`newD_200_eval.json`](results/expert_reports/newD_200_eval.json).

## Rollout Previews

Front camera (left) and wrist camera (right).

**ACT, unseen seed 12428**

https://github.com/user-attachments/assets/7d9c58a6-7276-4430-9c39-17a50238c93f

**Diffusion Policy, trained seed 3014** (the overlay reads `expert_fail` from the evaluation draw, but this seed is in the training set)

https://github.com/user-attachments/assets/df0448d2-bc3e-4c39-a199-cc722958825e

## Models and Data

| Hugging Face repo | Type | Contents |
| :--- | :--- | :--- |
| [`DRT506/recovery_act`](https://huggingface.co/DRT506/recovery_act) | Model | ACT policy evaluated above |
| [`DRT506/diffusion48`](https://huggingface.co/DRT506/diffusion48) | Model | Diffusion Policy evaluated above |
| [`DRT506/recoveryD_250`](https://huggingface.co/datasets/DRT506/recoveryD_250) | Dataset | 300 episodes (ACT, final stage) |
| [`DRT506/final-dataset`](https://huggingface.co/datasets/DRT506/final-dataset) | Dataset | 360 episodes (Diffusion Policy) |

## Repository Structure

- `scripts/solve_path.py`: Privileged MuJoCo expert controller (Cartesian search + CasADi/IPOPT spline optimizer), recovery demo generator (`--error-demo`), live preview, and dataset collector.
- `scripts/teleop_collect.py`: Shared LeRobot dataset schema, observation/action mappers, and environment helpers imported by `solve_path.py` (retains legacy standalone keyboard teleop).
- `scripts/runit.py`: Policy evaluation for ACT and Diffusion Policy, with side-by-side MP4 recording and incremental `results.json` logging.
- `tests/`: Unit tests for the expert controller and data collection.
- `results/`: Evaluation logs and per-seed expert reports behind the table above.

---

## Installation

Tested with Python 3.12 and LeRobot 0.6.1.

```bash
git clone https://github.com/Maverick280306/Physical_AI_SO101_Manipulation.git
cd Physical_AI_SO101_Manipulation
conda create -n so101 python=3.12 && conda activate so101
python -m pip install -r requirements.txt
```

The scripts load `lerobot/so101-tabletop-mujoco` through LeRobot's Hub loader (`trust_remote_code=True`). MuJoCo defaults to offscreen EGL rendering (`MUJOCO_GL=egl`); live preview uses `pygame` to display front-camera frames without replacing EGL.

---

## Collect Demonstrations

```bash
# Dry-run 1 episode without writing a dataset
python scripts/solve_path.py --no-record --episodes 1 --seed 1000

# Dry-run with live front-camera preview
python scripts/solve_path.py --no-record --episodes 1 --seed 1000 --preview

# Record 200 standard demonstrations
python scripts/solve_path.py --repo-id local/so101_expert --episodes 200 --seed 1050

# Record 20 recovery demonstrations
python scripts/solve_path.py --repo-id local/so101_recovery --episodes 20 --seed 10000 --error-demo true
```

*Note for Wayland desktops:* If SDL fails to initialize the preview window, force X11 software rendering:

```bash
SDL_VIDEODRIVER=x11 SDL_RENDER_DRIVER=software SDL_FRAMEBUFFER_ACCELERATION=0 \
python scripts/solve_path.py --no-record --episodes 1 --preview
```

**Demonstration types:**
- **Standard:** the arm first moves to a slightly misaligned pre-grasp pose (randomized yaw and horizontal offset), then corrects, grasps, and places the cube. Corrections are therefore part of normal demonstrations.
- **Recovery** (`--error-demo true`): recording starts from a badly misaligned pose (30–44° yaw error plus a horizontal offset) and ends once the lift is verified.

The results above also use 50 recovery demonstrations with a milder error range (under 30° yaw), which the current command line does not expose.

**Collection behavior:**
- Output directories (default: `datasets/<dataset_name>/`, override via `--root`) **must not already exist**; the collector never overwrites or appends to existing datasets.
- `--episodes` counts validated successes. Failed attempts increment the seed and are discarded (capped at `3 × --episodes` attempts by default, configurable via `--max-attempts`).
- Press **Ctrl+C** (or **ESC** in preview) to stop cleanly; completed episodes are retained while the pending attempt is discarded.

---

## Controller and Data Format

The optimizer searches collision-free Cartesian guide paths, initializes them with bounded approximate IK, and solves a **CasADi/IPOPT** nonlinear program to fit a $C^2$-continuous cubic joint spline. Descent and initial lift enforce vertical Cartesian constraints, and kinodynamic retiming enforces joint velocity, acceleration, and jerk bounds. MuJoCo validates collisions along the path (approximating the carried cube as rigidly attached during planning, while execution relies strictly on physical finger contact).

During reach, the gripper opens to a cube-sized aperture computed from jaw-tip geometry. Closure continues through a peak-speed handoff and transitions early to lift once bilateral jaw contact settles (`--full-grip-close` disables early handoff). Standard episodes are saved only after both vertical lift and final box placement are verified.

Each saved timestep (30 FPS) contains:
- `observation.state`: 5 arm joint angles (degrees) + gripper opening (`0–100`).
- `observation.images.front` & `.wrist`: `480 × 640` RGB frames (MP4).
- `action`: absolute joint targets in the same units as `observation.state`.

Each dataset also holds metadata (`meta/`), Parquet numeric streams, and `expert_report.json` logging controller settings, seeds, and failure stages.

---

## Train and Evaluate Policies

### Training data

| Dataset | Contents | Episodes | Used by |
| :--- | :--- | :---: | :--- |
| `newD_200` | Standard demonstrations | 200 | ACT, stage 1 |
| `error_training` | Recovery, under 30° yaw error | 50 | ACT, stage 2 |
| `error45deg` | Recovery, 30–44° yaw error | 20 | Via `recovery_final` |
| `recoveryD_250` | `newD_200` + 2 × `error_training` | 300 | ACT, stage 3 |
| `recovery_final` | `recoveryD_250` + 3 × `error45deg` | 360 | Diffusion Policy |

Recovery demonstrations are repeated to give them more weight. Merge datasets by listing a source once per copy:

```bash
lerobot-edit-dataset \
  --operation.type merge \
  --operation.repo_ids "['local/so101_expert', 'local/so101_recovery', 'local/so101_recovery']" \
  --operation.roots "['$PWD/datasets/so101_expert', '$PWD/datasets/so101_recovery', '$PWD/datasets/so101_recovery']" \
  --new_repo_id local/so101_merged \
  --new_root "$PWD/datasets/so101_merged"
```

The merged dataset has no `expert_report.json`; keep the source reports to know which seeds were used for training.

### Training

To train on the published datasets, skip collection and merging: pass `--dataset.repo_id=DRT506/recoveryD_250` (ACT) or `DRT506/final-dataset` (Diffusion Policy) and drop `--dataset.root` from the commands below. To train on your own data:

```bash
# ACT
lerobot-train \
  --dataset.repo_id=local/so101_merged --dataset.root="$PWD/datasets/so101_merged" \
  --policy.type=act --policy.chunk_size=75 --policy.n_action_steps=75 \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir="$PWD/outputs/act" \
  --steps=100000 --batch_size=8 --wandb.enable=false

# Diffusion Policy
lerobot-train \
  --dataset.repo_id=local/so101_merged --dataset.root="$PWD/datasets/so101_merged" \
  --policy.type=diffusion --policy.down_dims="[256,512,1024]" \
  --policy.n_action_steps=48 --policy.use_amp=true \
  --policy.device=cuda --policy.push_to_hub=false \
  --output_dir="$PWD/outputs/diffusion" \
  --steps=100000 --batch_size=8 --wandb.enable=false
```

The reported checkpoints were trained as follows:
- **ACT (140k steps):** 100k on `newD_200`, then fine-tuned for 20k on `error_training`, then 20k on `recoveryD_250`.
- **Diffusion Policy (100k steps):** trained once on `recovery_final`.

### Evaluation

`scripts/runit.py` evaluates a local checkpoint or a Hugging Face Hub model. It uses its own single-red-cube placement check, since the Hub environment's built-in metric requires all four cubes.

These commands draw the same 125 seeds per policy as the logs in `results/`. Individual rollouts can differ slightly between runs and machines.

```bash
# ACT (temporal ensembling)
python scripts/runit.py \
  --policy-path DRT506/recovery_act \
  --expert-report results/expert_reports/newD_200_eval.json \
  --max-steps 700

# Diffusion Policy (DDIM, 15 inference steps, selected automatically)
python scripts/runit.py \
  --policy-path DRT506/diffusion48 \
  --expert-report results/expert_reports/dataset_ep200.json \
  --max-steps 700
```

To evaluate your own checkpoint, pass its `pretrained_model` folder as `--policy-path` and your dataset's `expert_report.json` as `--expert-report`. Videos and `results.json` are written to `outputs/eval/<timestamp>/`.

---

## Tests

```bash
python -B -m unittest discover -s tests -v
```

---

## License

[Apache-2.0](LICENSE)
