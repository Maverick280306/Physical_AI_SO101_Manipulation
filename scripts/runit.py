#!/usr/bin/env python
"""Evaluate trained LeRobot policies (ACT / Diffusion) on SO-101 tabletop pick-and-place.

Rolls out a local checkpoint or Hugging Face Hub model across stratified seed splits
(`trained`, `expert_fail`, and `unseen`) derived from `expert_report.json`. Supports
ACT temporal ensembling and Diffusion DDIM sampling, records side-by-side front/wrist
MP4 rollouts, and incrementally writes per-episode metrics to `results.json`.

Usage:
    python scripts/runit.py --policy-path DRT506/act1 --dataset-repo DRT506/dataset_ep200
    python scripts/runit.py --policy-path outputs/train/act_so101 --num-seeds 74 --num-trained 0
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class
from lerobot.policies.factory import make_pre_post_processors

from solve_path import check_placement, create_environment, inspect_environment

REPO = Path(__file__).resolve().parents[1]
FPS = 30
GROUPS = ("trained", "expert_fail", "unseen")


def pick_seeds(report_path: Path, total: int, n_trained: int, sample_seed: int) -> list[tuple[int, str]]:
    """Return (seed, group) pairs read from the dataset's expert report.

    Groups: `n_trained` random seeds the expert solved (so they are in the
    training data), every seed the expert failed on ("expert_fail"), and random
    seeds the expert never attempted ("unseen") to bring the count to `total`.
    The draw is reproducible via `sample_seed`.
    """
    results = json.loads(report_path.read_text())["results"]
    attempted = {r["seed"] for r in results}
    solved = sorted(r["seed"] for r in results if r["success"])
    failed = sorted(r["seed"] for r in results if not r["success"])
    n_unseen = total - n_trained - len(failed)
    if n_trained > len(solved) or n_unseen < 0:
        raise ValueError(f"Cannot fit {n_trained} trained + {len(failed)} expert_fail seeds into {total}")
    rng = np.random.default_rng(sample_seed)
    trained = sorted(int(s) for s in rng.choice(solved, n_trained, replace=False))
    unseen: set[int] = set()
    while len(unseen) < n_unseen:
        s = int(rng.integers(0, 100_000))
        if s not in attempted:
            unseen.add(s)
    return ([(s, "trained") for s in trained] + [(s, "expert_fail") for s in failed]
            + [(s, "unseen") for s in sorted(unseen)])

def load_policy(path: str, coeff: float, device: str):
    """Load a trained ACT or Diffusion policy and its pre/postprocessors onto `device`.

    For ACT, enables temporal ensembling with weight `coeff`, which makes the
    policy predict a new action chunk every step. For Diffusion, switches to
    DDIM sampling with 15 inference steps. `path` is a local folder or a Hub
    repo id. Returns (policy, preprocessor, postprocessor).
    """
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    cfg.push_to_hub = False

    if cfg.type == 'act' and coeff is not None:
        cfg.temporal_ensemble_coeff = coeff
        cfg.n_action_steps = 1  # required by temporal ensembling: query every step
    elif cfg.type == "diffusion":
        cfg.noise_scheduler_type = "DDIM"
        cfg.num_inference_steps = 15
    
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(path, config=cfg)
    policy.to(device).eval()

    pre, post = make_pre_post_processors(
        cfg,
        pretrained_path=str(path),
        # The preprocessor moves observations onto `device`; the postprocessor
        # brings actions back to CPU so they can be converted to numpy for the env.
        preprocessor_overrides={"device_processor": {"device": device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    return policy, pre, post


def to_policy_obs(obs) -> dict:
    """Convert one environment observation into the policy's input format.

    Takes the joint state and the front and wrist images, drops the env's
    batch dimension (the preprocessor adds it back), and turns images from
    H x W x 3 uint8 into 3 x H x W floats in [0, 1].
    """
    def image(name):
        frame = np.asarray(obs["pixels"][name])[0]  # H, W, 3 uint8
        return torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
    return {
        "observation.state": torch.from_numpy(np.asarray(obs["agent_pos"])[0]).float(),
        "observation.images.front": image("front"),
        "observation.images.wrist": image("wrist"),
    }


def open_writer(path: Path, width: int, height: int):
    """Open an MP4 video writer at FPS, trying the avc1 codec before mp4v.

    Raises RuntimeError if neither codec is available.
    """
    for codec in ("avc1", "mp4v"):  # avc1 plays in browsers/VS Code; mp4v is the fallback
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), FPS, (width, height))
        if writer.isOpened():
            return writer
    raise RuntimeError("Could not open an MP4 video writer")


def write_frame(writer, obs, label: str):
    """Write the front and wrist images side by side as one frame, with `label` in the top-left corner."""
    front = np.asarray(obs["pixels"]["front"])[0]
    wrist = np.asarray(obs["pixels"]["wrist"])[0]
    frame = cv2.cvtColor(np.hstack((front, wrist)), cv2.COLOR_RGB2BGR)
    cv2.putText(frame, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    writer.write(frame)


def run_episode(h, policy, pre, post, seed, group, max_steps, stop_on_place, video_path):
    """Run one episode from reset seed `seed`, recording a video to `video_path`.

    Stops after `max_steps`, when the environment ends the episode, or (if
    `stop_on_place`) once the red cube has rested in the box for one second.
    `group` only labels the result. Returns a dict with the seed, steps
    taken, whether the red cube ended up placed, and the video filename.
    """
    obs, _ = h.venv.reset(seed=seed)
    policy.reset()
    pre.reset()
    post.reset()
    writer = open_writer(video_path, 1280, 480)
    held, steps, terminated = 0, 0, False
    try:
        while steps < max_steps:
            write_frame(writer, obs, f"seed {seed} ({group}) step {steps}")
            with torch.inference_mode():
                action = post(policy.select_action(pre(to_policy_obs(obs))))
            action = action.detach().cpu().numpy().reshape(1, -1).astype(np.float32)
            obs, _, term, trunc, _ = h.venv.step(action)
            steps += 1
            terminated = bool(np.asarray(term)[0]) or bool(np.asarray(trunc)[0])
            # Stop once the red cube has rested inside the box for ~1 s.
            held = held + 1 if check_placement(h) else 0
            if terminated or (stop_on_place and held >= FPS):
                break
        write_frame(writer, obs, f"seed {seed} ({group}) step {steps} END")
    finally:
        writer.release()
    return {"seed": seed, "group": group, "steps": steps, "placed": bool(check_placement(h)),
            "env_terminated": terminated, "video": video_path.name}


def main(argv: list[str] | None = None) -> Path:
    """Evaluate a policy on trained, expert_fail and unseen seeds and save a video per episode.

    Seeds come from the dataset's expert_report.json (see pick_seeds). Writes
    results.json after every episode, so an interrupted run keeps the finished
    ones, then prints success counts per group. `argv` defaults to the command
    line. Returns the output folder.
    """
    p = argparse.ArgumentParser(description="Evaluate a trained ACT or Diffusion policy and save a video of every episode.")
    p.add_argument("--policy-path", help="Local folder containing safetensors file or Hugging Face Hub repo id")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ensemble-coeff", type=float, default=0.01, help="Temporal ensembling coefficient")
    p.add_argument("--max-steps", type=int, default=600, help="Step limit per episode (expert demos take ~450)")
    p.add_argument("--no-early-stop", action="store_true", help="Keep running after the cube is placed")
    p.add_argument("--dataset-repo", default="DRT506/dataset_ep200",
                   help="Hub dataset whose expert_report.json lists the expert's seeds")
    p.add_argument("--expert-report", type=Path, help="Local expert_report.json (overrides --dataset-repo)")
    p.add_argument("--num-seeds", type=int, default=125, help="Total episodes to run")
    p.add_argument("--num-trained", type=int, default=20, help="Random seeds drawn from the training demos")
    p.add_argument("--sample-seed", type=int, default=0, help="RNG seed for choosing trained/unseen seeds")
    p.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "eval" / time.strftime("%Y%m%d_%H%M%S"))
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    report = args.expert_report or Path(hf_hub_download(args.dataset_repo, "expert_report.json",
                                                         repo_type="dataset"))
    seeds = pick_seeds(report, args.num_seeds, args.num_trained, args.sample_seed)
    counts = {g: sum(grp == g for _, grp in seeds) for g in GROUPS}
    policy, pre, post = load_policy(args.policy_path, args.ensemble_coeff, args.device)
    venv = create_environment()
    venv.reset(seed=seeds[0][0])
    h = inspect_environment(venv)
    print(f"[START] device={args.device}, " + ", ".join(f"{n} {g}" for g, n in counts.items()), flush=True)

    results = []
    try:
        for i, (seed, group) in enumerate(seeds, 1):
            start = time.time()
            result = run_episode(h, policy, pre, post, seed, group, args.max_steps,
                                 not args.no_early_stop, args.out_dir / f"{group}_seed{seed}.mp4")
            result["seconds"] = round(time.time() - start, 1)
            results.append(result)
            print(f"[{i}/{len(seeds)}] seed={seed} {group} steps={result['steps']} "
                  f"placed={result['placed']} ({result['seconds']}s)", flush=True)
            # Rewritten after every episode so an interrupted run keeps what it finished.
            summary = {"policy_path": args.policy_path, "device": args.device,
                       "ensemble_coeff": args.ensemble_coeff, "max_steps": args.max_steps,
                       "expert_report": str(args.expert_report or args.dataset_repo),
                       "sample_seed": args.sample_seed, "results": results}
            (args.out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    except KeyboardInterrupt:
        print("[STOP] Interrupted; finished episodes were saved", flush=True)
    finally:
        venv.close()

    for group in GROUPS:
        placed = [r["placed"] for r in results if r["group"] == group]
        if placed:
            print(f"[SUMMARY] {group}: placed {sum(placed)}/{len(placed)}")
    print(f"[DONE] videos and results.json in {args.out_dir}")
    return args.out_dir


if __name__ == "__main__":
    main()
