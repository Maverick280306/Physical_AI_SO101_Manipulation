"""Run scripts/runit_gpu.py on a Modal GPU container.

One-time setup:
    pip install modal
    modal setup
    modal secret create hf-token HF_TOKEN=<your Hugging Face token>

Run (from the repo root):
    modal run --detach scripts/modal_eval.py --policy-path <user>/act3

Fetch the results afterwards (the run prints the exact folder name):
    modal volume get act-eval <timestamp> outputs/eval/
"""

from __future__ import annotations

import time

import modal

# Pin LeRobot to the commit installed locally (/home/dhruv/lerobot), so the
# policy and processor loading APIs match what the policy was trained with.
LEROBOT_COMMIT = "1a1f51e33b64b86e69ce1820010d9ecb523ee2d8"
GPU = "L4"
VOLUME_NAME = "act-eval"
OUTPUT_ROOT = "/outputs"

image = (
    modal.Image.debian_slim(python_version="3.12")
    # git: pip install from GitHub. libegl/libgl/libglvnd: MuJoCo EGL rendering.
    # libosmesa6: software-rendering fallback. ffmpeg: video encoding.
    .apt_install("git", "libegl1", "libgl1", "libglvnd0", "libosmesa6", "ffmpeg")
    # Versions match the local environment.
    .pip_install(
        "torch==2.11.0",
        "torchvision==0.26.0",
        "torchcodec==0.11.1",
        "mujoco==3.17.0",
        "gymnasium==1.4.0",
        "numpy==2.2.6",
        "opencv-python-headless==4.13.0.92",
        # [dataset]: teleop_collect.py imports LeRobotDataset at module level.
        f"lerobot[dataset] @ git+https://github.com/huggingface/lerobot.git@{LEROBOT_COMMIT}",
    )
    .env({
        "MUJOCO_GL": "egl",
        # Expose the driver's graphics side (not only compute) so EGL finds the GPU.
        "NVIDIA_DRIVER_CAPABILITIES": "all",
    })
    # Last layer, so editing these scripts doesn't rebuild the layers above.
    .add_local_python_source("runit_gpu", "solve_path", "teleop_collect")
)

app = modal.App("act-eval", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    gpu=GPU,
    cpu=4.0,  # MuJoCo stepping, rendering and video encoding all run on CPU
    timeout=6 * 60 * 60,  # 40 episodes x up to 600 steps; raise if runs get cut off
    secrets=[modal.Secret.from_name("hf-token")],
    volumes={OUTPUT_ROOT: volume},
)
def evaluate(argv: list[str]) -> str:
    import runit_gpu

    run_name = time.strftime("%Y%m%d_%H%M%S")
    runit_gpu.main(argv + ["--out-dir", f"{OUTPUT_ROOT}/{run_name}"])
    volume.commit()  # make the videos and results.json visible to `modal volume get`
    return run_name


@app.local_entrypoint()
def main(
    policy_path: str,
    max_steps: int = 600,
    ensemble_coeff: float = 0.01,
    no_early_stop: bool = False,
):
    argv = ["--policy-path", policy_path, "--max-steps", str(max_steps),
            "--ensemble-coeff", str(ensemble_coeff), "--device", "cuda"]
    if no_early_stop:
        argv.append("--no-early-stop")
    run_name = evaluate.remote(argv)
    print(f"Done. Download with:\n  modal volume get {VOLUME_NAME} {run_name} outputs/eval/")
