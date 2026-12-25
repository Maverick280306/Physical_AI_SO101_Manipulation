# SO-101 Physical AI Manipulation (ACT & Diffusion Policy)

End-to-end simulation data collection, trajectory optimization, and imitation learning pipeline for an **SO-101 6-DoF robotic arm** picking up a **red cube and placing it in a green box** amidst three distractor/obstacle cubes in MuJoCo (`lerobot/so101-tabletop-mujoco`).

Both **Action Chunking with Transformers (ACT)** and **Diffusion Policy** are trained on optimizer-generated expert and recovery demonstrations and evaluated across 125-episode stratified rollouts.

## Evaluation Results

Policies are evaluated with `scripts/runit.py` (`max_steps=700`, 30 FPS) across three seed splits derived from `expert_report.json`: **Trained** (seeds seen during collection), **Expert Fail** (seeds where the privileged optimizer failed), and **Unseen** (held-out random seeds).

| Policy | Inference Config | Trained | Expert Fail | Unseen | Overall | Avg. Steps (Success) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ACT** (`recovery_trained`) | Temporal Ensembling (`coeff=0.01`) | **20 / 20** (100.0%) | —* | **82 / 105** (78.1%) | **102 / 125** (81.6%) | 499 |
| **Diffusion** (`diffusion_recovery_final`) | DDIM (`15 steps`) | **15 / 20** (75.0%) | **21 / 31** (67.7%) | **61 / 74** (82.4%) | **97 / 125** (77.6%) | 486 |

*\*ACT was evaluated against `datasets/newD_200/expert_report.json` (which contained no failed expert seeds), allocating all 105 remaining episodes to unseen seeds. Diffusion was evaluated against `DRT506/dataset_ep200`, notably solving **67.7% (21/31)** of configurations where the privileged trajectory optimizer failed.*

> **Full Audit Logs:** Raw per-episode metrics are stored in [`results/act_results.json`](results/act_results.json) and [`results/diffusion_results.json`](results/diffusion_results.json).

### Rollout Previews

<!-- Replace the placeholders below by dragging and dropping 2–4 MP4 clips directly into the GitHub web editor -->
| ACT — Unseen Seed (e.g., `unseen_seed12428.mp4`) | Diffusion — Expert-Fail Recovery (e.g., `expert_fail_seed3014.mp4`) |
| :---: | :---: |
| *(https://github.com/user-attachments/assets/6c894319-a861-4c4d-a62f-4412e934e373)* | *(https://github.com/user-attachments/assets/e8c11dbb-a16f-4f4a-be0c-79f33c09beae)* |

---

## Repository Structure

- `scripts/solve_path.py`: Privileged MuJoCo expert controller (Cartesian search + CasADi/IPOPT spline optimizer), recovery demo generator (`--error-demo`), live preview, and dataset collector.
- `scripts/teleop_collect.py`: Shared LeRobot dataset schema, observation/action mappers, and environment helpers imported by `solve_path.py` (retains legacy standalone keyboard teleop).
- `scripts/runit.py`: Stratified policy evaluation script supporting both ACT (temporal ensembling) and Diffusion Policy (DDIM), side-by-side MP4 recording, and incremental `results.json` logging.
- `tests/test_solve_path.py`: Unit tests covering coordinate transforms, IK, kinodynamic limits, dataset recording, and CLI flags.

---

## Environment and Dependencies

Requires Python 3.12, a compatible LeRobot installation, NumPy, MuJoCo, CasADi (with IPOPT), PyTorch, OpenCV, and `pygame` (for optional live preview).

```bash
conda activate lerobot
git clone https://github.com/Maverick280306/Physical_AI_SO101_Manipulation.git
cd Physical_AI_SO101_Manipulation

# Install LeRobot and simulation/optimization dependencies
python -m pip install -e /path/to/lerobot"[training,dataset]"
python -m pip install "mujoco>=3,<4" "casadi>=3.7,<4" pygame opencv-python
```

The collector loads `lerobot/so101-tabletop-mujoco` via LeRobot's Hub loader (`trust_remote_code=True`). MuJoCo defaults to offscreen EGL rendering (`MUJOCO_GL=egl`); live preview uses `pygame` to display front-camera frames without replacing EGL.

---

## Collect Demonstrations

`scripts/solve_path.py` uses the CasADi/IPOPT `optimizer` controller by default.

```bash
# Dry-run 1 episode without writing a dataset
python scripts/solve_path.py --no-record --episodes 1 --seed 1000

# Dry-run with live front-camera preview
python scripts/solve_path.py --no-record --episodes 1 --seed 1000 --preview

# Record 20 standard demonstrations
python scripts/solve_path.py --repo-id local/so101_expert --episodes 20 --seed 1050

# Record 50 recovery demonstrations starting from misaligned pre-grasp poses
python scripts/solve_path.py --repo-id local/so101_recovery --episodes 50 --error-demo true
```

*Note for Wayland desktops:* If SDL fails to initialize the preview window, force X11 software rendering:

```bash
SDL_VIDEODRIVER=x11 SDL_RENDER_DRIVER=software SDL_FRAMEBUFFER_ACCELERATION=0 \
python scripts/solve_path.py --no-record --episodes 1 --preview
```

**Collection Behavior:**
- Output directories (default: `datasets/<dataset_name>/`, override via `--root`) **must not already exist**; the collector never overwrites or appends to existing datasets.
- `--episodes` counts validated successes. Failed attempts increment the seed and are discarded (capped at `3 × --episodes` attempts by default, configurable via `--max-attempts`).
- Press **Ctrl+C** (or **ESC** in preview) to stop cleanly; completed episodes are retained while the pending attempt is discarded.
- Record smaller batches across disjoint seed ranges and merge them with LeRobot's dataset tools before training.

---

## Controller and Data Format

The optimizer searches collision-free Cartesian guide paths, initializes them with bounded approximate IK, and solves a **CasADi/IPOPT** nonlinear program to fit a $C^2$-continuous cubic joint spline. Descent and initial lift enforce vertical Cartesian constraints, and kinodynamic retiming enforces joint velocity, acceleration, and jerk bounds. MuJoCo validates collisions along the path (approximating the carried cube as rigidly attached during planning, while execution relies strictly on physical finger contact).

During reach, the gripper opens to a cube-sized aperture computed from jaw-tip geometry. Closure continues through a peak-speed handoff and transitions early to lift once bilateral jaw contact settles (`--full-grip-close` disables early handoff). Episodes are saved only after both vertical lift and final box placement are verified.

Each saved timestep (30 FPS) contains:
- `observation.state`: 5 arm joint angles (degrees) + gripper opening (`0–100`).
- `observation.images.front` & `.wrist`: `480 × 640` RGB frames (MP4).
- `action`: absolute joint targets in the same units as `observation.state`.
- Metadata (`meta/`), Parquet numeric streams, and `expert_report.json` logging controller settings, seeds, and failure stages.

---

## Train and Evaluate Policies

### Training

```bash
lerobot-train \
  --dataset.repo_id=local/so101_expert \
  --dataset.root="$PWD/datasets/so101_expert" \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --output_dir="$PWD/outputs/act_pick_place" \
  --steps=20000 --batch_size=8 --num_workers=0 --wandb.enable=false
```

*(Swap `--policy.type=diffusion` to train Diffusion Policy.)*

### Evaluation

`scripts/runit.py` evaluates local checkpoints or Hugging Face Hub models against the single-red-cube placement criterion (since the Hub environment's built-in metric requires all four cubes):

```bash
# Evaluate ACT with temporal ensembling
python scripts/runit.py \
  --policy-path output/train/recovery_trained/checkpoints/last/pretrained_model \
  --expert-report datasets/newD_200/expert_report.json \
  --num-seeds 125 --num-trained 20 --max-steps 700

# Evaluate Diffusion Policy (automatically uses DDIM, 15 inference steps)
python scripts/runit.py \
  --policy-path output/train/diffusion_recovery_final/checkpoints/last/pretrained_model \
  --dataset-repo DRT506/dataset_ep200 \
  --num-seeds 125 --num-trained 20 --max-steps 700
```

---

## Checks

Run unit tests in the project environment:

```bash
python -B -m unittest discover -s tests -v
```
