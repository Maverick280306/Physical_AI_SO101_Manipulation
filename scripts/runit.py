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

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

from solve_path import check_placement, create_environment, inspect_environment

REPO = Path(__file__).resolve().parents[1]
FPS = 30

def load_policy(path: str, coeff: float, device: str):
    """Load a trained ACT policy and its pre/postprocessors onto `device`.

    Enables temporal ensembling with weight `coeff`, which makes the policy
    predict a new action chunk every step. `path` is a local folder or a Hub
    repo id. Returns (policy, preprocessor, postprocessor).
    """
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


def run_episode(h, policy, pre, post, seed, trained, max_steps, stop_on_place, video_path):
    """Run one episode from reset seed `seed`, recording a video to `video_path`.

    Stops after `max_steps`, when the environment ends the episode, or (if
    `stop_on_place`) once the red cube has rested in the box for one second.
    `trained` only labels the result. Returns a dict with the seed, steps
    taken, whether the red cube ended up placed, and the video filename.
    """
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


def main(argv: list[str] | None = None) -> Path:
    """Evaluate a policy on the seed lists below and save a video per episode.

    Writes results.json after every episode, so an interrupted run keeps the
    finished ones, then prints success counts for trained and unseen seeds.
    `argv` defaults to the command line. Returns the output folder.
    """
    # Edit by hand: seeds the policy was trained on, and seeds it has never seen.
    trained_seeds = [2000, 2003, 2006, 2009, 2012]
    unseen_seeds = list(range(5050, 5120, 2))

    p = argparse.ArgumentParser(description="Evaluate a trained ACT policy and save a video of every episode.")
    p.add_argument("--policy-path", help="Local folder containing safetensors file or Hugging Face Hub repo id")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ensemble-coeff", type=float, default=0.01, help="Temporal ensembling coefficient")
    p.add_argument("--max-steps", type=int, default=600, help="Step limit per episode (expert demos take ~450)")
    p.add_argument("--no-early-stop", action="store_true", help="Keep running after the cube is placed")
    p.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "eval" / time.strftime("%Y%m%d_%H%M%S"))
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [(s, True) for s in trained_seeds] + [(s, False) for s in unseen_seeds]
    policy, pre, post = load_policy(args.policy_path, args.ensemble_coeff, args.device)
    venv = create_environment()
    venv.reset(seed=seeds[0][0])
    h = inspect_environment(venv)
    print(f"[START] device={args.device}, {len(trained_seeds)} trained + {len(unseen_seeds)} unseen seeds",
          flush=True)

    results = []
    try:
        for i, (seed, trained) in enumerate(seeds, 1):
            tag = "trained" if trained else "unseen"
            start = time.time()
            result = run_episode(h, policy, pre, post, seed, trained, args.max_steps,
                                 not args.no_early_stop, args.out_dir / f"{tag}_seed{seed}.mp4")
            result["seconds"] = round(time.time() - start, 1)
            results.append(result)
            print(f"[{i}/{len(seeds)}] seed={seed} {tag} steps={result['steps']} "
                  f"placed={result['placed']} ({result['seconds']}s)", flush=True)
            # Rewritten after every episode so an interrupted run keeps what it finished.
            summary = {"policy_path": args.policy_path, "device": args.device,
                       "ensemble_coeff": args.ensemble_coeff, "max_steps": args.max_steps, "results": results}
            (args.out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    except KeyboardInterrupt:
        print("[STOP] Interrupted; finished episodes were saved", flush=True)
    finally:
        venv.close()

    for trained, tag in ((True, "trained"), (False, "unseen")):
        placed = [r["placed"] for r in results if r["trained"] is trained]
        if placed:
            print(f"[SUMMARY] {tag}: placed {sum(placed)}/{len(placed)}")
    print(f"[DONE] videos and results.json in {args.out_dir}")
    return args.out_dir


if __name__ == "__main__":
    main()
