#!/usr/bin/env python
"""Run the trained ACT policy (GPU if available) with standard temporal ensembling.

Same as runit.py, plus --device. --policy-path accepts a local folder or a Hub
repo id (e.g. user/act3). Can be run directly or via scripts/modal_eval.py.

Manual evaluation: every episode is saved as an .mp4 (front | wrist cameras) so
the rollouts can be reviewed later. Nothing is shown live.

    python scripts/runit.py --num-seeds 10

Seeds: 9:1 split of unseen vs. trained. Trained seeds are drawn from the
successful demos in act_training_data/expert_report.json; unseen seeds are
random and never in the range the expert attempted. The choice is reproducible
via --sample-seed.

Outputs (default outputs/eval/<timestamp>/): one video per episode and
results.json. The `placed` flag uses the red-cube check from solve_path.py
(not the environment's all-four-cubes success) and is only a hint for review.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import random
import cv2
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from solve_path import check_placement, create_environment, inspect_environment

REPO = Path(__file__).resolve().parents[1]
FPS = 30


def pick_seeds(report_path: Path, num: int, sample_seed: int) -> list[tuple[int, bool]]:
    """Return (seed, is_trained) pairs with roughly 9 unseen : 1 trained."""
    report = json.loads(report_path.read_text())
    attempted = {r["seed"] for r in report["results"]}
    trained_pool = sorted(r["seed"] for r in report["results"] if r["success"])
    rng = np.random.default_rng(sample_seed)

    n_trained = min(num, len(trained_pool), max(1, round(num / 10)))
    trained = [int(s) for s in rng.choice(trained_pool, n_trained, replace=False)]

    unseen: list[int] = []
    while len(unseen) < num - n_trained:
        s = int(rng.integers(0, 100_000))
        if s not in attempted and s not in unseen:
            unseen.append(s)
    return [(s, True) for s in trained] + [(s, False) for s in unseen]


def load_policy(path: str, coeff: float, device: str):
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    cfg.temporal_ensemble_coeff = coeff
    cfg.n_action_steps = 1  # required by temporal ensembling: query every step
    cfg.push_to_hub = False
    policy = ACTPolicy.from_pretrained(path, config=cfg)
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
    """Env obs (batch of 1) -> unbatched tensors; the preprocessor adds the batch dim."""
    def image(name):
        frame = np.asarray(obs["pixels"][name])[0]  # H, W, 3 uint8
        return torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
    return {
        "observation.state": torch.from_numpy(np.asarray(obs["agent_pos"])[0]).float(),
        "observation.images.front": image("front"),
        "observation.images.wrist": image("wrist"),
    }


def open_writer(path: Path, width: int, height: int):
    for codec in ("avc1", "mp4v"):  # avc1 plays in browsers/VS Code; mp4v is the fallback
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), FPS, (width, height))
        if writer.isOpened():
            return writer
    raise RuntimeError("Could not open an MP4 video writer")


def write_frame(writer, obs, label: str):
    front = np.asarray(obs["pixels"]["front"])[0]
    wrist = np.asarray(obs["pixels"]["wrist"])[0]
    frame = cv2.cvtColor(np.hstack((front, wrist)), cv2.COLOR_RGB2BGR)
    cv2.putText(frame, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    writer.write(frame)


def run_episode(h, policy, pre, post, seed, trained, max_steps, stop_on_place, video_path):
    obs, _ = h.venv.reset(seed=seed)
    policy.reset()
    pre.reset()
    post.reset()
    writer = open_writer(video_path, 1280, 480)
    tag = "trained" if trained else "unseen"
    held, steps, terminated = 0, 0, False
    try:
        while steps < max_steps:
            write_frame(writer, obs, f"seed {seed} ({tag}) step {steps}")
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
        write_frame(writer, obs, f"seed {seed} ({tag}) step {steps} END")
    finally:
        writer.release()
    return {"seed": seed, "trained": trained, "steps": steps, "placed": bool(check_placement(h)),
            "env_terminated": terminated, "video": video_path.name}


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # p.add_argument("--num-seeds", type=int, required=True, help="Total episodes to run")
    p.add_argument("--policy-path", type=str, default=str(REPO / "act3"),
                   help="Local policy folder or Hugging Face Hub repo id")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="Torch device for the policy (default: cuda if available)")
    p.add_argument("--report", type=Path, default=REPO / "act_training_data" / "expert_report.json",
                   help="Expert report listing the trained seeds")
    p.add_argument("--ensemble-coeff", type=float, default=0.01, help="Temporal ensembling coefficient")
    p.add_argument("--max-steps", type=int, default=600, help="Step limit per episode (expert demos take ~450)")
    p.add_argument("--no-early-stop", action="store_true",
                   help="Run to --max-steps even after the cube is placed")
    p.add_argument("--sample-seed", type=int, default=0, help="RNG seed for choosing episode seeds")
    p.add_argument("--out-dir", type=Path, help="Default: outputs/eval/<timestamp>")
    args = p.parse_args(argv)
    # if args.num_seeds < 1 or args.max_steps < 1:
    #     p.error("--num-seeds and --max-steps must be positive")

    out_dir = args.out_dir or REPO / "outputs" / "eval" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    # seeds = pick_seeds(args.report, args.num_seeds, args.sample_seed)
    seeds = [(elem, True) for elem in [3000, 3001, 3002, 3006, 3007, 3008]] # + [(5050 + 2*i, False) for i in range(35)]
    random.shuffle(seeds)
    print(f"[SEEDS] {sum(t for _, t in seeds)} trained, {sum(not t for _, t in seeds)} unseen: "
          f"{[s for s, _ in seeds]}", flush=True)

    print(f"[DEVICE] {args.device}"
          + (f" ({torch.cuda.get_device_name()})" if args.device.startswith("cuda") else ""), flush=True)
    policy, pre, post = load_policy(args.policy_path, args.ensemble_coeff, args.device)
    venv = create_environment()
    venv.reset(seed=seeds[0][0])
    h = inspect_environment(venv)

    results = []
    try:
        for i, (seed, trained) in enumerate(seeds, 1):
            name = f"{'trained' if trained else 'unseen'}_seed{seed}.mp4"
            start = time.time()
            result = run_episode(h, policy, pre, post, seed, trained, args.max_steps,
                                 not args.no_early_stop, out_dir / name)
            result["seconds"] = round(time.time() - start, 1)
            results.append(result)
            print(f"[{i}/{len(seeds)}] seed={seed} {'trained' if trained else 'unseen'} "
                  f"steps={result['steps']} placed={result['placed']} ({result['seconds']}s)", flush=True)
            (out_dir / "results.json").write_text(json.dumps(
                {"policy_path": args.policy_path, "device": args.device,
                 "ensemble_coeff": args.ensemble_coeff, "max_steps": args.max_steps,
                 "results": results}, indent=2) + "\n")
    except KeyboardInterrupt:
        print("[STOP] Interrupted; finished episodes were saved", flush=True)
    finally:
        venv.close()

    for group, label in ((True, "trained"), (False, "unseen")):
        rows = [r for r in results if r["trained"] is group]
        if rows:
            print(f"[SUMMARY] {label}: placed {sum(r['placed'] for r in rows)}/{len(rows)}")
    print(f"[DONE] videos and results.json in {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
