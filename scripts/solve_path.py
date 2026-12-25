#!/usr/bin/env python
"""Generate physically executed masking-tape pick/place demos using a forward-angled rim approach.

    python solve_tape_path.py --xml SO101/so101_tape.xml --no-record --episodes 1 --seed 1000
    python solve_tape_path.py --xml SO101/so101_tape.xml --no-record --episodes 1 --preview
    python solve_tape_path.py --xml SO101/so101_tape.xml --repo-id local/so101_tape_expert --episodes 20
    python solve_tape_path.py --xml SO101/so101_tape.xml --repo-id local/so101_tape_recovery --episodes 50 --error-demo true
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from teleop_collect import (
    ACTION, FPS, JOINTS, OBS_STR, action_to_values, build_dataset, build_dataset_frame,
    make_local_env, obs_to_values,
)

TASK_DESCRIPTION = "Pick up the masking tape roll and place it in the cardboard tray."
BASE_XY = np.array([0.0388, 0.0])  # shoulder_pan axis XY in world frame
TAPE_RIM_RADIUS = 0.043  # mean radius of the upright masking tape ring (m)
CUSTOM_SEEDS = [1061, 2002, 2008, 3004, 3057, 3072, 3081, 3136, 3069, 5856]


@dataclass(frozen=True)
class ExpertConfig:
    position_tolerance: float = 0.002
    orientation_tolerance: float = 0.08
    max_velocity: float = 0.8  # rad/s, including the gripper hinge
    max_acceleration: float = 1.6  # rad/s²
    approach_back: float = 0.095  # pull-back distance behind rim for initial approach (m)
    approach_up: float = 0.030  # height above rim for initial approach (m)
    pregrasp_back: float = 0.055  # straight-line insertion distance along -finger_axis (m)
    transfer_height: float = 0.145  # world Z during transfer over tray (m)
    release_height: float = 0.105  # world Z when opening jaws over tray (m)
    grasp_offset_z: float = -0.003  # site Z offset relative to top rim center (m)
    open_gripper: float = 65.0
    closed_gripper: float = 0.0
    optimizer_iterations: int = 160
    max_jerk: float = 8.0  # rad/s³, optimized trajectories only
    contact_grasp: bool = True  # optimizer: stop closure once the grasp settles


@dataclass
class EnvironmentHandles:
    venv: object
    world: object
    model: mujoco.MjModel
    data: mujoco.MjData
    planning_data: mujoco.MjData
    qadr: np.ndarray
    dof: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    site: int
    tape: int
    tray: int
    robot_bodies: set[int]
    finger_bodies: set[int]
    preview: object = None


class LivePreview:
    """Display existing camera observations; no additional MuJoCo render calls."""

    def __init__(self):
        import pygame

        self.pygame = pygame
        try:
            pygame.display.init()
            self.screen = pygame.display.set_mode((640, 480), pygame.SWSURFACE)
        except pygame.error as exc:
            detail = str(exc) or pygame.get_error() or "SDL returned no error description"
            display = os.environ.get("DISPLAY", "unset")
            driver = os.environ.get("SDL_VIDEODRIVER", "auto")
            pygame.display.quit()
            raise RuntimeError(
                f"Cannot open preview: {detail} (DISPLAY={display}, SDL_VIDEODRIVER={driver}). "
                "Run from a local desktop terminal with an accessible display, "
                "or omit --preview for headless execution."
            ) from exc
        self.clock = pygame.time.Clock()

    def poll(self):
        for event in self.pygame.event.get():
            if (event.type == self.pygame.QUIT
                    or (event.type == self.pygame.KEYDOWN and event.key == self.pygame.K_ESCAPE)):
                raise KeyboardInterrupt

    def show(self, obs, stage):
        self.poll()
        frame = np.asarray(obs["pixels"]["front"])[0]
        surface = self.pygame.surfarray.make_surface(frame.transpose(1, 0, 2))
        self.screen.blit(surface, (0, 0))
        self.pygame.display.set_caption(f"SO-101 tape expert | {stage} | ESC to stop")
        self.pygame.display.flip()
        self.clock.tick(FPS)

    def close(self):
        self.pygame.display.quit()


def create_environment(xml_path: str | Path):
    return make_local_env(xml_path)


def inspect_environment(venv) -> EnvironmentHandles:
    if venv.num_envs != 1 or not hasattr(venv, "envs"):
        raise ValueError("The expert requires one synchronous environment")
    env = venv.envs[0].unwrapped
    world = getattr(env, "_world", None)
    if world is None:
        raise ValueError("Reset the environment before inspecting it")
    m = world.model
    joints = [m.joint(name).id for name in JOINTS]
    actuators = [m.actuator(name).id for name in JOINTS]
    if not np.array_equal(m.actuator_trnid[actuators, 0], joints):
        raise ValueError("Expected direct joint-position actuators")
    lower = np.maximum(m.jnt_range[joints, 0], m.actuator_ctrlrange[actuators, 0])
    upper = np.minimum(m.jnt_range[joints, 1], m.actuator_ctrlrange[actuators, 1])
    base = m.body("base").id
    robot = set()
    for body in range(m.nbody):
        ancestor = body
        while ancestor and ancestor != base:
            ancestor = int(m.body_parentid[ancestor])
        if ancestor == base:
            robot.add(body)
    return EnvironmentHandles(
        venv, world, m, world.data, mujoco.MjData(m),
        m.jnt_qposadr[joints].copy(), m.jnt_dofadr[joints].copy(), lower, upper,
        m.site("gripperframe").id, m.body("tape_roll").id, m.body("cardboard_tray").id,
        robot, {m.body("gripper").id, m.body("moving_jaw_so101_v1").id},
    )


def read_scene_state(h: EnvironmentHandles) -> dict:
    return {
        "joints": h.data.qpos[h.qadr].copy(),
        "gripper_pos": h.data.site_xpos[h.site].copy(),
        "gripper_rotation": h.data.site_xmat[h.site].reshape(3, 3).copy(),
        "tape_pos": h.data.xpos[h.tape].copy(),
        "tape_rotation": h.data.xmat[h.tape].reshape(3, 3).copy(),
        "tray_pos": h.data.xpos[h.tray].copy(),
        "tray_rotation": h.data.xmat[h.tray].reshape(3, 3).copy(),
    }


def env_action_to_model_joints(action: np.ndarray, h: EnvironmentHandles) -> np.ndarray:
    action = np.asarray(action, dtype=float)
    if action.shape != (6,) or not np.all(np.isfinite(action)):
        raise ValueError("Action must contain six finite values")
    q = np.deg2rad(action)
    q[5] = h.world.lo[5] + action[5] / 100 * (h.world.hi[5] - h.world.lo[5])
    return q


def model_joints_to_env_action(q: np.ndarray, h: EnvironmentHandles) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    if q.shape != (6,) or not np.all(np.isfinite(q)):
        raise ValueError("Joint configuration must contain six finite values")
    action = np.rad2deg(q)
    action[5] = 100 * (q[5] - h.world.lo[5]) / (h.world.hi[5] - h.world.lo[5])
    return action.astype(np.float32)


class PlanningError(RuntimeError):
    """A target cannot be reached safely; discard this attempt."""


def _pose_error(target_pos, target_rotation, data, site):
    position = target_pos - data.site_xpos[site]
    current = data.site_xmat[site].reshape(3, 3)
    delta = np.empty(4)
    mujoco.mju_mat2Quat(delta, (target_rotation @ current.T).ravel())
    angular = np.empty(3)
    mujoco.mju_quat2Vel(angular, delta, 1.0)
    return position, angular


def solve_ik(target_pos, target_rotation, q_seed, h: EnvironmentHandles,
             config: ExpertConfig, *, seed_limits=None) -> np.ndarray:
    """Damped least-squares site IK, keeping the gripper hinge fixed."""
    target_pos = np.asarray(target_pos, dtype=float)
    target_rotation = np.asarray(target_rotation, dtype=float)
    if (target_pos.shape != (3,) or target_rotation.shape != (3, 3)
            or not np.all(np.isfinite(target_pos))
            or not np.all(np.isfinite(target_rotation))):
        raise ValueError("Expected a finite position and 3x3 rotation")
    q = np.clip(np.asarray(q_seed, dtype=float).copy(), h.lower, h.upper)
    d, m = h.planning_data, h.model
    d.qpos[:] = h.data.qpos
    d.qvel[:] = 0
    jac_pos, jac_rot = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    orientation_weight = 0.05
    for _ in range(250):
        d.qpos[h.qadr] = q
        mujoco.mj_forward(m, d)
        pos_error, rot_error = _pose_error(target_pos, target_rotation, d, h.site)
        if (np.linalg.norm(pos_error) <= config.position_tolerance
                and np.linalg.norm(rot_error) <= config.orientation_tolerance):
            return q
        error = np.r_[pos_error, orientation_weight * rot_error]
        mujoco.mj_jacSite(m, d, jac_pos, jac_rot, h.site)
        jac = np.vstack((jac_pos[:, h.dof[:5]], orientation_weight * jac_rot[:, h.dof[:5]]))
        change = np.linalg.solve(jac.T @ jac + 1e-5 * np.eye(5), jac.T @ error)
        change *= min(1.0, 0.15 / max(np.max(np.abs(change)), 1e-12))
        improved = False
        for scale in (1, 0.5, 0.25, 0.1):
            trial = q.copy()
            trial[:5] = np.clip(q[:5] + scale * change, h.lower[:5], h.upper[:5])
            d.qpos[h.qadr] = trial
            mujoco.mj_forward(m, d)
            pe, re = _pose_error(target_pos, target_rotation, d, h.site)
            if np.linalg.norm(np.r_[pe, orientation_weight * re]) < np.linalg.norm(error):
                q, improved = trial, True
                break
        if not improved:
            break
    d.qpos[h.qadr] = q
    mujoco.mj_forward(m, d)
    pos_error, rot_error = _pose_error(target_pos, target_rotation, d, h.site)
    if seed_limits is not None:
        position_limit, orientation_limit = seed_limits
        if (np.linalg.norm(pos_error) <= position_limit
                and np.linalg.norm(rot_error) <= orientation_limit):
            return q
    raise PlanningError(
        f"IK failed: position error={np.linalg.norm(pos_error):.6f} m, "
        f"orientation error={np.linalg.norm(rot_error):.4f} rad"
    )


def _radial_dir(position: np.ndarray) -> np.ndarray:
    """Horizontal unit vector from the robot shoulder axis toward position."""
    delta = np.array([position[0] - BASE_XY[0], position[1] - BASE_XY[1], 0.0], dtype=float)
    norm = np.linalg.norm(delta)
    if norm < 1e-6:
        return np.array([1.0, 0.0, 0.0])
    return delta / norm


def radial_approach_rotation(position: np.ndarray, pitch: float = 0.45, roll: float = 0.0) -> np.ndarray:
    """Forward-angled gripper pose in the arm's natural radial plane.

    Site +X points forward along the radial line pitched down by `pitch` rad.
    Site +Z (jaw opening axis) lies in the vertical radial plane at `roll = 0`,
    so one jaw passes over the top rim and the other enters the hollow core.
    """
    r = _radial_dir(position)
    u = np.array([0.0, 0.0, 1.0])
    t = np.cross(u, r)
    x = np.cos(pitch) * r - np.sin(pitch) * u
    z_vert = np.sin(pitch) * r + np.cos(pitch) * u
    y = np.cos(roll) * t + np.sin(roll) * z_vert
    z = -np.sin(roll) * t + np.cos(roll) * z_vert
    return np.column_stack((x, y, z))


def _line_frame(p0: np.ndarray, p1: np.ndarray):
    """Unit direction and two orthogonal normals for a straight-line segment."""
    diff = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
    length = float(np.linalg.norm(diff))
    if length < 1e-9:
        d_hat = np.array([0.0, 0.0, -1.0])
    else:
        d_hat = diff / length
    ref = np.array([0.0, 0.0, 1.0]) if abs(d_hat[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n1 = np.cross(d_hat, ref)
    n1 /= np.linalg.norm(n1)
    n2 = np.cross(d_hat, n1)
    return d_hat, n1, n2


def generate_joint_trajectory(q_start, q_goal, config: ExpertConfig,
                              min_duration: float = 0.5) -> np.ndarray:
    start, goal = np.asarray(q_start, dtype=float), np.asarray(q_goal, dtype=float)
    if start.shape != (6,) or goal.shape != (6,) or not np.all(np.isfinite([start, goal])):
        raise ValueError("Expected two finite six-joint configurations")
    if config.max_velocity <= 0 or config.max_acceleration <= 0 or min_duration <= 0:
        raise ValueError("Motion limits and duration must be positive")
    distance = float(np.max(np.abs(goal - start)))
    duration = max(min_duration, 1.875 * distance / config.max_velocity,
                   np.sqrt(5.774 * distance / config.max_acceleration))
    intervals = max(2, int(np.ceil(duration * FPS)))
    t = np.linspace(0., 1., intervals + 1)
    blend = 10 * t**3 - 15 * t**4 + 6 * t**5
    return start + blend[:, None] * (goal - start)


def _unintended_contacts(h: EnvironmentHandles, data, allow_tape: bool) -> list[str]:
    collisions = []
    for contact in data.contact:
        if contact.dist > -0.001:
            continue
        a, b = (int(h.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
        if a not in h.robot_bodies and b not in h.robot_bodies:
            continue
        if allow_tape and ((a == h.tape and b in h.finger_bodies)
                           or (b == h.tape and a in h.finger_bodies)):
            continue
        collisions.append(f"{h.model.body(a).name or 'world'}/{h.model.body(b).name or 'world'}")
    return collisions


def validate_joint_trajectory(trajectory, h: EnvironmentHandles, allow_tape=False):
    if (trajectory.ndim != 2 or trajectory.shape[1] != 6
            or not np.all(np.isfinite(trajectory))):
        raise PlanningError("Invalid trajectory")
    if np.any(trajectory < h.lower - 1e-7) or np.any(trajectory > h.upper + 1e-7):
        raise PlanningError("Trajectory exceeds joint limits")
    d = h.planning_data
    d.qpos[:] = h.data.qpos
    d.qvel[:] = 0
    for q in trajectory:
        d.qpos[h.qadr] = q
        mujoco.mj_forward(h.model, d)
        collisions = _unintended_contacts(h, d, allow_tape)
        if collisions:
            raise PlanningError(f"Predicted collision: {collisions[0]}")


@dataclass
class EpisodeContext:
    handles: EnvironmentHandles
    config: ExpertConfig
    obs: dict
    command: np.ndarray
    dataset: object = None
    max_steps: int = 1800
    steps: int = 0
    stage: str = "reset"


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    seed: int
    steps: int
    stage: str
    reason: str = ""
    yaw_error_deg: float = 0.0
    x_error_m: float = 0.0
    y_error_m: float = 0.0
    error_demo: bool = False
    error_type: str = ""


def step_and_record(q: np.ndarray, context: EpisodeContext, allow_tape=False):
    h = context.handles
    if h.preview is not None:
        h.preview.poll()
    if context.steps >= context.max_steps:
        raise PlanningError("Expert step limit reached")
    if np.any(q < h.lower - 1e-6) or np.any(q > h.upper + 1e-6):
        raise PlanningError("Command exceeds joint limits")
    action = model_joints_to_env_action(q, h)
    frame = None
    if context.dataset is not None:
        features = context.dataset.features
        frame = {
            **build_dataset_frame(features, obs_to_values(context.obs), prefix=OBS_STR),
            **build_dataset_frame(features, action_to_values(action), prefix=ACTION),
            "task": TASK_DESCRIPTION,
        }
    obs, _, terminated, truncated, _ = h.venv.step(action[None, :])
    context.obs = obs
    context.steps += 1
    context.command = np.asarray(q).copy()
    if h.preview is not None:
        h.preview.show(obs, context.stage)
    if frame is not None:
        context.dataset.add_frame(frame)
    if bool(np.asarray(terminated)[0]) or bool(np.asarray(truncated)[0]):
        raise PlanningError("Environment terminated or truncated before expert validation")
    if not np.all(np.isfinite(h.data.qpos)):
        raise PlanningError("Non-finite simulator state")
    if np.max(np.abs(h.data.qpos[h.qadr[:5]] - q[:5])) > 0.45:
        raise PlanningError("Arm tracking error exceeds 0.45 rad")
    contacts = _unintended_contacts(h, h.data, allow_tape)
    if contacts:
        raise PlanningError(f"Execution collision: {contacts[0]}")


def execute_trajectory(trajectory, context: EpisodeContext, allow_tape=False):
    h = context.handles
    validate_joint_trajectory(trajectory, h, allow_tape)
    for q in trajectory[1:]:
        step_and_record(q, context, allow_tape)
    for _ in range(round(0.3 * FPS)):
        step_and_record(trajectory[-1], context, allow_tape)
    if np.max(np.abs(h.data.qpos[h.qadr[:5]] - trajectory[-1, :5])) > 0.12:
        raise PlanningError("Arm did not settle within 0.12 rad")


def discard_episode(dataset):
    if dataset is not None:
        if dataset.writer.image_writer is not None:
            dataset.writer.image_writer.wait_until_done()
        dataset.clear_episode_buffer()


def _rim_pos(scene: dict, config: ExpertConfig) -> np.ndarray:
    """Top rim center of the upright masking tape roll."""
    pos = scene["tape_pos"].copy()
    pos[2] += TAPE_RIM_RADIUS + config.grasp_offset_z
    return pos


def _approach_pose(scene: dict, config: ExpertConfig, pitch: float = 0.45, roll: float = 0.0):
    """Staging pose behind and slightly above the top rim along the radial line."""
    rim = _rim_pos(scene, config)
    r = _radial_dir(rim)
    pos = rim - config.approach_back * r + np.array([0.0, 0.0, config.approach_up])
    rot = radial_approach_rotation(rim, pitch=pitch, roll=roll)
    return pos, rot


def _tray_pose(stage: str, scene: dict, config: ExpertConfig, roll: float = 0.0):
    pos = scene["tray_pos"].copy()
    if stage == "lower":
        pos[2] += config.release_height
        pitch = 0.55
    else:
        pos[2] += config.transfer_height
        pitch = 0.45
    return pos, radial_approach_rotation(pos, pitch=pitch, roll=roll)


def _move_to(pos, rotation, context: EpisodeContext, allow_tape=False):
    q = solve_ik(pos, rotation, context.command, context.handles, context.config)
    trajectory = generate_joint_trajectory(context.command, q, context.config)
    execute_trajectory(trajectory, context, allow_tape)


def choose_grasp(scene: dict, context: EpisodeContext):
    """Select a reachable, collision-free forward-angled rim grasp (pregrasp, grasp, rot, pitch, roll)."""
    h, config = context.handles, context.config
    base_rim = _rim_pos(scene, config)
    candidates = []
    reasons = Counter()
    for pitch in (0.45, 0.35, 0.58):
        for roll in (0.0, np.pi):
            for dz in (0.0, 0.003, -0.003):
                grasp_pos = base_rim + np.array([0.0, 0.0, dz])
                rotation = radial_approach_rotation(grasp_pos, pitch=pitch, roll=roll)
                finger_dir = rotation[:, 0]
                pre_pos = grasp_pos - config.pregrasp_back * finger_dir
                try:
                    pre_q = solve_ik(pre_pos, rotation, context.command, h, config)
                    grasp_q = solve_ik(grasp_pos, rotation, pre_q, h, config)
                    closed_q = grasp_q.copy()
                    closed_q[5] = env_action_to_model_joints(
                        np.array([0, 0, 0, 0, 0, config.closed_gripper]), h)[5]
                    for start, goal, allow_tape in (
                        (context.command, pre_q, False),
                        (pre_q, grasp_q, True),
                        (grasp_q, closed_q, True),
                    ):
                        validate_joint_trajectory(
                            generate_joint_trajectory(start, goal, config), h, allow_tape
                        )
                    cost = float(np.linalg.norm(pre_q - context.command)) + 0.2 * abs(pitch - 0.45) + 5.0 * abs(dz)
                    candidates.append((cost, pre_pos, grasp_pos, rotation, pitch, roll))
                except PlanningError as exc:
                    reasons[str(exc)] += 1
                    continue
    if not candidates:
        summary = "; ".join(f"{k} (x{v})" for k, v in reasons.most_common(3))
        raise PlanningError(f"No grasp found: {summary}")
    _, pre_pos, grasp_pos, rotation, pitch, roll = min(candidates, key=lambda item: item[0])
    return pre_pos, grasp_pos, rotation, pitch, roll


def check_grasp(before: dict, after: dict) -> bool:
    rise = after["tape_pos"][2] - before["tape_pos"][2]
    relative_before = before["tape_pos"] - before["gripper_pos"]
    relative_after = after["tape_pos"] - after["gripper_pos"]
    return bool(rise > 0.02 and np.linalg.norm(relative_after - relative_before) < 0.035)


def check_placement(h: EnvironmentHandles) -> bool:
    rotation = h.data.xmat[h.tray].reshape(3, 3)
    local = rotation.T @ (h.data.xpos[h.tape] - h.data.xpos[h.tray])
    tape_joint = h.model.body_jntadr[h.tape]
    dof = h.model.jnt_dofadr[tape_joint]
    return bool(
        abs(local[0]) < 0.095
        and abs(local[1]) < 0.068
        and 0.008 < local[2] < 0.065
        and np.linalg.norm(h.data.qvel[dof:dof + 3]) < 0.03
    )


def sample_pregrasp_errors(seed: int):
    """Small seeded pregrasp perturbations (roll deg, lateral/vertical offset m)."""
    rng = np.random.default_rng([seed, 1])
    if rng.random() < 0.02:
        roll_err = rng.uniform(-15.0, 15.0)
    else:
        roll_err = np.clip(rng.normal(0.0, 2.5), -15.0, 15.0)
    x, y = rng.uniform(-0.010, 0.010, 2)
    return float(roll_err), float(x), float(y)


def sample_45_errors(seed: int):
    rng = np.random.default_rng([seed, 2])
    kind = ("yaw", "both")[rng.integers(2)]
    roll_err = rng.choice((-1.0, 1.0)) * rng.triangular(12.0, 25.0, 25.0)
    distance = rng.triangular(0.01, 0.022, 0.022) if kind != "yaw" else rng.uniform(0.0, 0.015)
    angle = rng.uniform(0.0, 2 * np.pi)
    return kind, float(roll_err), float(distance * np.cos(angle)), float(distance * np.sin(angle))


def _move_to_error_pose(position, rotation, jaw_opening, scene, context, pitch, roll):
    h = context.handles
    approach_pos, approach_rotation = _approach_pose(scene, context.config, pitch=pitch, roll=roll)
    q = solve_ik(approach_pos, approach_rotation, context.command, h, context.config)
    q[5] = jaw_opening
    execute_trajectory(generate_joint_trajectory(context.command, q, context.config), context)
    _move_to(position, rotation, context)
    if np.linalg.norm(h.data.xpos[h.tape] - scene["tape_pos"]) > 0.005:
        raise PlanningError("Tape roll moved while setting up the starting error")


def _commanded_pose(context):
    h = context.handles
    d = h.planning_data
    d.qpos[:] = h.data.qpos
    d.qpos[h.qadr] = context.command
    mujoco.mj_forward(h.model, d)
    return d.site_xpos[h.site].copy(), d.site_xmat[h.site].reshape(3, 3).copy()


def _path_timing(clock, knot=None):
    if knot is None:
        return 10 * clock**3 - 15 * clock**4 + 6 * clock**5
    slow = 0.1875
    result = np.empty_like(clock)
    for mask, start, end, v0, v1 in (
        (clock <= knot, 0.0, knot, 0.0, slow),
        (clock > knot, knot, 1.0, slow, 0.0),
    ):
        span = end - start
        u = (clock[mask] - start) / span
        a, b = v0 * span, v1 * span
        r, d = span - a, b - a
        result[mask] = (start + a * u + (10 * r - 4 * d) * u**3
                        + (-15 * r + 7 * d) * u**4 + (6 * r - 3 * d) * u**5)
    return result


def _planning_collisions(trajectory, h, carrying=False):
    d = h.planning_data
    d.qpos[:] = h.data.qpos
    d.qvel[:] = 0
    site_rotation = h.data.site_xmat[h.site].reshape(3, 3)
    offset = site_rotation.T @ (h.data.xpos[h.tape] - h.data.site_xpos[h.site])
    relative_rotation = site_rotation.T @ h.data.xmat[h.tape].reshape(3, 3)
    tape_qadr = h.model.jnt_qposadr[h.model.body_jntadr[h.tape]]
    violations = 0
    for q in trajectory:
        d.qpos[h.qadr] = q
        mujoco.mj_forward(h.model, d)
        if carrying:
            rotation = d.site_xmat[h.site].reshape(3, 3)
            d.qpos[tape_qadr:tape_qadr + 3] = d.site_xpos[h.site] + rotation @ offset
            quaternion = np.empty(4)
            mujoco.mju_mat2Quat(quaternion, (rotation @ relative_rotation).ravel())
            d.qpos[tape_qadr + 3:tape_qadr + 7] = quaternion
            mujoco.mj_forward(h.model, d)
        violations += len(_unintended_contacts(h, d, allow_tape=carrying))
        if carrying:
            for contact in d.contact:
                if contact.dist >= -0.001:
                    continue
                a, b = (int(h.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
                if h.tape in (a, b):
                    other = b if a == h.tape else a
                    if other not in h.finger_bodies:
                        violations += 1
    return violations


@dataclass
class OptimizerPlan:
    trajectory: np.ndarray
    linear_end: int
    closure_tail: np.ndarray | None = None
    closing_speed: float = 0.0
    linear_start: int = 0
    line_origin: np.ndarray | None = None
    line_n1: np.ndarray | None = None
    line_n2: np.ndarray | None = None
    parameter: np.ndarray | None = None


def _jaw_openings(grasp_pos, rotation, context):
    """Find collision-free open and handoff angles directly from MuJoCo contacts."""
    h = context.handles
    d = h.planning_data
    grasp_q = solve_ik(grasp_pos, rotation, context.command, h, context.config)
    d.qpos[:] = h.data.qpos
    d.qpos[h.qadr] = grasp_q
    closed = env_action_to_model_joints(
        np.array([0, 0, 0, 0, 0, context.config.closed_gripper]), h)[5]

    min_clear = None
    for angle in np.linspace(max(closed, h.lower[5]), h.upper[5], 201):
        d.qpos[h.qadr[5]] = angle
        mujoco.mj_forward(h.model, d)
        clear = True
        for contact in d.contact:
            bodies = [int(h.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
            if h.tape in bodies and any(b in h.robot_bodies for b in bodies) and contact.dist < -0.0002:
                clear = False
                break
        if clear:
            min_clear = float(angle)
            break

    if min_clear is None:
        raise PlanningError("Tape rim does not fit inside the jaw opening with clearance")

    handoff = min(h.upper[5] - 0.05, min_clear + 0.06)
    opened = min(h.upper[5], min_clear + 0.24)
    if not (closed < handoff < opened):
        raise PlanningError("Insufficient jaw travel for a continuous closing handoff")
    return opened, handoff, closed


def _cartesian_curve(points, rotations, linear_segment, parameters, tangent_scale):
    """Quintic Hermite segments where linear_segment moves strictly along its chord."""
    lengths = np.maximum(np.linalg.norm(np.diff(points, axis=0), axis=1), 0.025)
    boundaries = np.r_[0., np.cumsum(lengths)] / lengths.sum()
    velocities = np.zeros_like(points)
    for i in range(1, len(points) - 1):
        velocities[i] = (points[i + 1] - points[i - 1]) / (boundaries[i + 1] - boundaries[i - 1])
    d_hat, _, _ = _line_frame(points[linear_segment], points[linear_segment + 1])
    for i in (linear_segment, linear_segment + 1):
        if i not in (0, len(points) - 1):
            velocities[i] = d_hat * (lengths.sum() * tangent_scale)
    positions, orientations = [], []
    for parameter in parameters:
        i = min(np.searchsorted(boundaries, parameter, side="right") - 1, len(points) - 2)
        i = max(i, 0)
        span = boundaries[i + 1] - boundaries[i]
        u = np.clip((parameter - boundaries[i]) / span, 0, 1)
        v0, v1 = velocities[i] * span, velocities[i + 1] * span
        remainder = points[i + 1] - points[i] - v0
        change = v1 - v0
        p = (points[i] + v0 * u + (10 * remainder - 4 * change) * u**3
             + (-15 * remainder + 7 * change) * u**4 + (6 * remainder - 3 * change) * u**5)
        delta = np.empty(4)
        mujoco.mju_mat2Quat(delta, (rotations[i + 1] @ rotations[i].T).ravel())
        axis_angle = np.empty(3)
        mujoco.mju_quat2Vel(axis_angle, delta, 1.)
        angle = np.linalg.norm(axis_angle)
        blend = 10 * u**3 - 15 * u**4 + 6 * u**5
        quaternion = np.array([1., 0., 0., 0.])
        if angle > 1e-10:
            mujoco.mju_axisAngle2Quat(quaternion, axis_angle / angle, angle * blend)
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quaternion)
        positions.append(p)
        orientations.append(matrix.reshape(3, 3) @ rotations[i])
    return np.asarray(positions), orientations, boundaries


def _optimizer_ik(points, rotations, linear_segment, tangent, context, samples):
    h = context.handles
    parameters = np.linspace(0, 1, samples)
    positions, matrices, boundaries = _cartesian_curve(
        points, rotations, linear_segment, parameters, tangent)
    q = context.command.copy()
    trajectory = [q.copy()]
    ik_config = replace(context.config, position_tolerance=0.0005, orientation_tolerance=0.1)
    for index, (position, rotation) in enumerate(zip(positions[1:], matrices[1:]), 1):
        if h.preview is not None:
            h.preview.poll()
        try:
            q = solve_ik(position, rotation, q, h, ik_config, seed_limits=(0.006, 0.25))
        except PlanningError as exc:
            raise PlanningError(
                f"IK seed sample {index}/{samples-1} (u={parameters[index]:.4f}) "
                f"exceeds initialization bounds: {exc}"
            ) from exc
        trajectory.append(q.copy())
    return np.asarray(trajectory), boundaries


def _closing_profile(opened, handoff, closed, config):
    distance = min(opened - handoff, handoff - closed)
    peak = min(config.max_velocity,
               np.sqrt(4 * distance * config.max_acceleration / np.pi),
               np.cbrt(8 * distance**2 * config.max_jerk / np.pi**2))
    before, after = 2 * (opened - handoff) / peak, 2 * (handoff - closed) / peak
    return peak, before, after


def _joint_spline_basis(count, parameters):
    spacing = 1. / (count - 1)
    identity = np.eye(count)
    system = np.diag(np.full(count, 4.)) + np.diag(np.ones(count - 1), 1) + np.diag(np.ones(count - 1), -1)
    system[0, 0] = system[-1, -1] = 2
    rhs = np.zeros_like(identity)
    rhs[1:-1] = 6 * np.diff(identity, n=2, axis=0) / spacing**2
    rhs[0] = 6 * (identity[1] - identity[0]) / spacing**2
    rhs[-1] = -6 * (identity[-1] - identity[-2]) / spacing**2
    second = np.linalg.solve(system, rhs)
    parameters = np.clip(np.asarray(parameters), 0, 1)
    index = np.minimum((parameters / spacing).astype(int), count - 2)
    b = ((parameters - index * spacing) / spacing)[:, None]
    a = 1 - b
    left, right = identity[index], identity[index + 1]
    ml, mr = second[index], second[index + 1]
    return (
        a*left + b*right + ((a**3-a)*ml + (b**3-b)*mr)*spacing**2/6,
        (right-left)/spacing + ((1-3*a**2)*ml + (3*b**2-1)*mr)*spacing/6,
        a*ml + b*mr, (mr-ml)/spacing,
    )


@dataclass
class SmoothJointPath:
    knots: np.ndarray

    def evaluate(self, parameters):
        return _joint_spline_basis(len(self.knots), parameters)[0] @ self.knots

    def minimum_duration(self, config):
        clock = np.linspace(0, 1, 4097)
        u = 10*clock**3 - 15*clock**4 + 6*clock**5
        du = (30*clock**2 - 60*clock**3 + 30*clock**4)[:, None]
        ddu = (60*clock - 180*clock**2 + 120*clock**3)[:, None]
        dddu = (60 - 360*clock + 360*clock**2)[:, None]
        _, first, second, third = [basis @ self.knots for basis in _joint_spline_basis(len(self.knots), u)]
        velocity = first * du
        acceleration = second * du**2 + first * ddu
        jerk = third * du**3 + 3*second*du*ddu + first*dddu
        return 1.05 * max(1., np.max(abs(velocity))/config.max_velocity,
                         np.sqrt(np.max(abs(acceleration))/config.max_acceleration),
                         np.cbrt(np.max(abs(jerk))/config.max_jerk))


def _casadi_site_kinematics(h, ca):
    m = h.model
    chain = []
    body = int(m.site_bodyid[h.site])
    while body:
        chain.append(body)
        body = int(m.body_parentid[body])
    q = ca.MX.sym("arm", 5)
    rotation, position = ca.DM.eye(3), ca.DM.zeros(3)
    dof_to_index = {int(address): i for i, address in enumerate(h.qadr[:5])}

    def constant_rotation(quaternion):
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quaternion)
        return ca.DM(matrix.reshape(3, 3))

    for body in reversed(chain):
        position = position + rotation @ ca.DM(m.body_pos[body])
        rotation = rotation @ constant_rotation(m.body_quat[body])
        for joint in range(m.body_jntadr[body], m.body_jntadr[body] + m.body_jntnum[body]):
            if m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise PlanningError("CasADi FK requires a hinge-only arm chain")
            address = int(m.jnt_qposadr[joint])
            if address not in dof_to_index:
                raise PlanningError("Unmapped joint in CasADi arm chain")
            angle = q[dof_to_index[address]] - m.qpos0[address]
            x, y, z = m.jnt_axis[joint]
            skew = ca.DM([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            turn = ca.DM.eye(3) + ca.sin(angle)*skew + (1-ca.cos(angle))*(skew @ skew)
            anchor = ca.DM(m.jnt_pos[joint])
            position = position + rotation @ (anchor - turn @ anchor)
            rotation = rotation @ turn
    position = position + rotation @ ca.DM(m.site_pos[h.site])
    rotation = rotation @ constant_rotation(m.site_quat[h.site])
    fk = ca.Function("so101_site_fk", [q], [position, rotation])
    check = h.planning_data
    check.qpos[:] = h.data.qpos
    mujoco.mj_forward(m, check)
    actual_pos, actual_rot = fk(h.data.qpos[h.qadr[:5]])
    if (np.linalg.norm(np.asarray(actual_pos).ravel() - check.site_xpos[h.site]) > 1e-7
            or np.linalg.norm(np.asarray(actual_rot) - check.site_xmat[h.site].reshape(3, 3)) > 1e-7):
        raise PlanningError("Symbolic FK disagrees with MuJoCo; refusing optimization")
    return fk


def _smooth_optimizer_path(seed, points, rotations, linear_segment, tangent, context):
    try:
        import casadi as ca
    except ImportError as exc:
        raise PlanningError("optimizer requires CasADi in the active LeRobot environment") from exc
    h = context.handles
    fk = _casadi_site_kinematics(h, ca)
    count = 33
    grid = np.linspace(0, 1, len(seed))
    initial = np.column_stack([np.interp(np.linspace(0, 1, count), grid, seed[:, j]) for j in range(5)])
    _, _, boundaries = _cartesian_curve(points, rotations, linear_segment, [0., 1.], tangent)
    parameters = np.unique(np.r_[np.linspace(0, 1, 129), boundaries])
    targets, target_rotations, _ = _cartesian_curve(points, rotations, linear_segment, parameters, tangent)
    p0 = points[linear_segment]
    _, n1, n2 = _line_frame(points[linear_segment], points[linear_segment + 1])
    basis, first, second, third = _joint_spline_basis(count, parameters)
    opt = ca.Opti()
    knots = opt.variable(count, 5)
    curve = ca.DM(basis) @ knots
    opt.subject_to(knots[0, :].T == seed[0, :5])
    final_position, final_rotation = fk(knots[-1, :].T)
    opt.subject_to(opt.bounded(-0.0008, final_position - ca.DM(points[-1]), 0.0008))
    opt.subject_to(ca.sumsqr(final_rotation - ca.DM(rotations[-1])) <= 0.03)
    cost = (ca.sumsqr(ca.DM(first) @ knots) + 0.005*ca.sumsqr(ca.DM(second) @ knots)
            + 0.00001*ca.sumsqr(ca.DM(third) @ knots)
            + 0.1*ca.sumsqr(knots - ca.DM(initial))) / len(parameters)
    for i, u in enumerate(parameters):
        arm = curve[i, :].T
        opt.subject_to(opt.bounded(ca.DM(h.lower[:5]), arm, ca.DM(h.upper[:5])))
        position, rotation = fk(arm)
        error = position - ca.DM(targets[i])
        opt.subject_to(opt.bounded(-0.002, error, 0.002))
        cost += 0.05*ca.sumsqr(rotation - ca.DM(target_rotations[i])) / len(parameters)
        if boundaries[linear_segment] <= u <= boundaries[linear_segment + 1]:
            rel = position - ca.DM(p0)
            opt.subject_to(opt.bounded(-0.0012, ca.dot(ca.DM(n1), rel), 0.0012))
            opt.subject_to(opt.bounded(-0.0012, ca.dot(ca.DM(n2), rel), 0.0012))
            opt.subject_to(ca.sumsqr(rotation - ca.DM(target_rotations[i])) <= 0.03)
    opt.minimize(cost)
    opt.set_initial(knots, initial)
    opt.solver("ipopt", {"expand": True, "print_time": False},
               {"max_iter": 300, "tol": 1e-6, "print_level": 0, "sb": "yes"})
    if h.preview is not None:
        h.preview.poll()
    try:
        solution = opt.solve()
    except RuntimeError as exc:
        status = opt.stats().get("return_status", "unknown")
        raise PlanningError(f"CasADi spline fit failed ({status})") from exc
    arm_knots = np.asarray(solution.value(knots))
    all_knots = np.column_stack((arm_knots, np.full(count, seed[0, 5])))
    return SmoothJointPath(all_knots)


def _optimizer_timed_path(path, context, boundaries, linear_segment, jaw=None, offset_index=None):
    config = context.config
    duration = path.minimum_duration(config)
    if jaw is not None:
        opened, handoff, closed = jaw
        peak, closing_before, closing_after = _closing_profile(*jaw, config)
        duration = max(duration, closing_before + 1.0)
    for _ in range(12):
        count = int(np.ceil(duration * FPS))
        duration = count / FPS
        clock = np.linspace(0, 1, count + 1)
        knot = None if offset_index is None else boundaries[offset_index]
        parameter = _path_timing(clock, knot)
        trajectory = path.evaluate(parameter)
        tail = None
        if jaw is not None:
            time = clock * duration
            close_start = duration - closing_before
            linear_start_t = np.interp(boundaries[linear_segment], parameter, time)
            opening_duration = min(close_start, linear_start_t) * 0.8
            if opening_duration < 0.15:
                duration *= 1.5
                continue
            u = np.clip(time / opening_duration, 0, 1)
            trajectory[:, 5] = path.knots[0, 5] + (opened - path.knots[0, 5]) * (10*u**3 - 15*u**4 + 6*u**5)
            elapsed = np.clip(time - close_start, 0, closing_before)
            closing = opened - peak * (elapsed / 2 - closing_before * np.sin(np.pi * elapsed / closing_before) / (2*np.pi))
            trajectory[time >= close_start, 5] = closing[time >= close_start]
            trajectory[-1, 5] = handoff
            elapsed = np.minimum(np.arange(1, int(np.ceil(closing_after * FPS)) + 1) / FPS, closing_after)
            tail = np.repeat(trajectory[-1][None, :], len(elapsed), axis=0)
            tail[:, 5] = handoff - peak * (elapsed / 2 + closing_after * np.sin(np.pi * elapsed / closing_after) / (2*np.pi))
            tail[-1, 5] = closed
        combined = trajectory if tail is None else np.vstack((trajectory, tail))
        padded = np.vstack((np.repeat(combined[:1], 3, axis=0), combined,
                            np.repeat(combined[-1:], 3, axis=0)))
        velocity = np.diff(padded, axis=0) * FPS
        acceleration = np.diff(velocity, axis=0) * FPS
        jerk = np.diff(acceleration, axis=0) * FPS
        ratio = max(np.max(abs(velocity)) / config.max_velocity,
                    np.sqrt(np.max(abs(acceleration)) / config.max_acceleration),
                    np.cbrt(np.max(abs(jerk)) / config.max_jerk))
        if ratio <= 1.001:
            if context.steps + len(combined) > context.max_steps:
                raise PlanningError(
                    f"optimizer needs {len(combined)} steps ({len(combined)/FPS:.1f}s); "
                    f"only {context.max_steps-context.steps} remain"
                )
            linear_end = int(np.searchsorted(parameter, boundaries[linear_segment + 1]))
            return OptimizerPlan(trajectory, linear_end, tail, peak if jaw is not None else 0., parameter=parameter)
        duration *= max(1.1, 1.05 * ratio)
        if jaw is not None:
            peak /= max(1.1, 1.05 * ratio)
            closing_before = 2 * (opened - handoff) / peak
            closing_after = 2 * (handoff - closed) / peak
            duration = max(duration, closing_before + 1.)
    raise PlanningError("optimizer could not satisfy sampled motion limits")


def optimizer(points, rotations, linear_segment, context, carrying=False, jaw=None, offset_index=None):
    h, config = context.handles, context.config
    print(f"[PLAN] optimizer {'transfer' if carrying else 'reach'}: searching Cartesian path", flush=True)
    reference = np.asarray(points, dtype=float)
    best, tangent = reference.copy(), 0.45
    fixed = {0, len(points) - 1, linear_segment, linear_segment + 1}
    if offset_index is not None:
        fixed.add(offset_index)
    free = [i for i in range(len(points)) if i not in fixed]
    rng = np.random.default_rng(0)
    seed_failures = []

    def objective(candidate, slope):
        try:
            q, _ = _optimizer_ik(candidate, rotations, linear_segment, slope, context, 33)
            if jaw is not None:
                q[1:, 5] = jaw[0]
            collision = _planning_collisions(q, h, carrying)
            difference = np.diff(q[:, :5], axis=0)
            return (np.sum(difference**2) + 5 * np.sum(np.diff(difference, axis=0)**2)
                    + 20 * np.sum((candidate - reference)**2) + 1e4 * collision)
        except PlanningError as exc:
            if not seed_failures:
                seed_failures.append(str(exc))
            return float("inf")

    score = objective(best, tangent)
    for _ in range(config.optimizer_iterations):
        candidate = best.copy()
        slope = np.clip(tangent + rng.normal(0, 0.08), 0.15, 0.7)
        if free:
            index = int(rng.choice(free))
            candidate[index] += rng.normal(0, 0.006, 3)
            candidate[index] = np.clip(candidate[index], reference[index] - 0.025, reference[index] + 0.025)
        value = objective(candidate, slope)
        if value < score:
            best, tangent, score = candidate, slope, value
    if not np.isfinite(score):
        detail = seed_failures[0] if seed_failures else "no finite initialization objective"
        raise PlanningError(f"optimizer found no usable IK initialization; first rejection: {detail}")
    path, boundaries = _optimizer_ik(best, rotations, linear_segment, tangent, context, 257)
    smooth_path = _smooth_optimizer_path(path, best, rotations, linear_segment, tangent, context)
    plan = _optimizer_timed_path(smooth_path, context, boundaries, linear_segment, jaw, offset_index)
    if np.any(plan.trajectory < h.lower - 1e-7) or np.any(plan.trajectory > h.upper + 1e-7):
        raise PlanningError("optimizer trajectory exceeds joint limits")
    if _planning_collisions(plan.trajectory, h, carrying):
        raise PlanningError("optimizer timed path failed collision validation")
    parameter = plan.parameter
    plan.linear_start = int(np.searchsorted(parameter, boundaries[linear_segment]))
    plan.line_origin = best[linear_segment].copy()
    _, plan.line_n1, plan.line_n2 = _line_frame(best[linear_segment], best[linear_segment + 1])
    expected, _, _ = _cartesian_curve(best, rotations, linear_segment, parameter, tangent)
    for q, target, u in zip(plan.trajectory, expected, parameter):
        d = h.planning_data
        d.qpos[:] = h.data.qpos
        d.qpos[h.qadr] = q
        mujoco.mj_forward(h.model, d)
        actual = d.site_xpos[h.site]
        if np.linalg.norm(actual - target) > 0.004:
            raise PlanningError("optimizer Cartesian path error exceeds 4 mm")
        if boundaries[linear_segment] <= u <= boundaries[linear_segment + 1]:
            rel = actual - plan.line_origin
            if np.hypot(np.dot(plan.line_n1, rel), np.dot(plan.line_n2, rel)) > 0.0025:
                raise PlanningError("optimizer linear segment deviates laterally by over 2.5 mm")
    print(f"[PLAN] optimizer frames={len(plan.trajectory)} "
          f"closing_peak={plan.closing_speed:.3f} rad/s", flush=True)
    return plan


def _settled_tape_grasp(context):
    h = context.handles
    forces = {body: 0.0 for body in h.finger_bodies}
    wrench = np.zeros(6)
    for index, contact in enumerate(h.data.contact):
        a, b = (int(h.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
        if a == h.tape and b in forces:
            finger = b
        elif b == h.tape and a in forces:
            finger = a
        else:
            continue
        mujoco.mj_contactForce(h.model, h.data, index, wrench)
        forces[finger] += max(0., float(wrench[0]))
    actual = h.data.qpos[h.qadr[5]]
    closing_preload = actual - context.command[5]
    finger_speed = abs(h.data.qvel[h.dof[5]])
    return (all(force > 0.05 for force in forces.values())
            and finger_speed < 0.08 and closing_preload > 0.015)


def grip_in_motion(plan, context):
    if plan.closure_tail is None:
        raise ValueError("A reach plan with a closing tail is required")
    h = context.handles
    d = h.planning_data
    d.qpos[:] = h.data.qpos
    d.qpos[h.qadr] = plan.trajectory[-1]
    mujoco.mj_forward(h.model, d)
    if np.linalg.norm(h.data.site_xpos[h.site] - d.site_xpos[h.site]) > 0.005:
        raise PlanningError("Arm has not reached the grasp pose at closing handoff")
    validate_joint_trajectory(np.vstack((context.command, plan.closure_tail)), h, allow_tape=True)
    stable_steps = 0
    for q in plan.closure_tail:
        step_and_record(q, context, allow_tape=True)
        if context.config.contact_grasp:
            stable_steps = stable_steps + 1 if _settled_tape_grasp(context) else 0
            if stable_steps >= 4:
                print("[GRASP] Stable jaw contact; starting transfer with closing pressure held", flush=True)
                return
    for _ in range(round(0.2 * FPS)):
        step_and_record(context.command, context, allow_tape=True)


def _optimizer_step(q, index, plan, context, carrying=False):
    step_and_record(q, context, allow_tape=carrying)
    if plan.linear_start <= index <= plan.linear_end:
        rel = context.handles.data.site_xpos[context.handles.site] - plan.line_origin
        if np.hypot(np.dot(plan.line_n1, rel), np.dot(plan.line_n2, rel)) > 0.005:
            raise PlanningError("Physical linear tracking drift exceeds 5 mm")


def run_optimizer_episode(h, config, seed, dataset=None, max_steps=1800, error_demo=False):
    discard_episode(dataset)
    obs, _ = h.venv.reset(seed=seed)
    context = EpisodeContext(h, config, obs, h.data.qpos[h.qadr].copy(),
                             None if error_demo else dataset, max_steps)
    if error_demo:
        error_type, roll_error, x_error, y_error = sample_45_errors(seed)
    else:
        error_type = ""
        roll_error, x_error, y_error = sample_pregrasp_errors(seed)
    errors = {"yaw_error_deg": roll_error, "x_error_m": x_error, "y_error_m": y_error,
              "error_demo": error_demo, "error_type": error_type}
    try:
        for _ in range(10):
            step_and_record(context.command, context)
        scene = read_scene_state(h)
        context.stage = "optimizer_reach"

        # Open jaws in planning context before screening forward-angled rim grasps
        approach_pos, approach_rotation = _approach_pose(scene, config, pitch=0.45, roll=0.0)
        approach_q = solve_ik(approach_pos, approach_rotation, context.command, h, config)
        selection = EpisodeContext(h, config, context.obs, approach_q.copy())
        action = model_joints_to_env_action(selection.command, h)
        action[5] = config.open_gripper
        selection.command = env_action_to_model_joints(action, h)

        pre, grasp, rotation, pitch, roll = choose_grasp(scene, selection)
        approach_pos, approach_rotation = _approach_pose(scene, config, pitch=pitch, roll=roll)
        jaw = _jaw_openings(grasp, rotation, context)

        # Misaligned waypoint sits behind pregrasp (never directly on top of the roll)
        wrong_pos = pre - 0.015 * rotation[:, 0] + np.array([x_error, y_error, 0.010])
        wrong_rotation = radial_approach_rotation(
            grasp, pitch=pitch, roll=roll + np.deg2rad(roll_error)
        )

        if error_demo:
            context.stage = "error_setup"
            _move_to_error_pose(wrong_pos, wrong_rotation, jaw[0], scene, context, pitch, roll)
            context.dataset, context.steps = dataset, 0
            context.stage = "optimizer_reach"
            start_pos, start_rotation = _commanded_pose(context)
            points = np.array([start_pos, pre, grasp])
            rotations = [start_rotation, rotation, rotation]
            plan = optimizer(points, rotations, 1, context, jaw=jaw)
        else:
            points = np.array([scene["gripper_pos"], approach_pos, wrong_pos, pre, grasp])
            rotations = [scene["gripper_rotation"], approach_rotation, wrong_rotation,
                         rotation, rotation]
            plan = optimizer(points, rotations, 3, context, jaw=jaw, offset_index=2)

        for index, q in enumerate(plan.trajectory[1:], 1):
            _optimizer_step(q, index, plan, context)
            if np.linalg.norm(h.data.xpos[h.tape] - scene["tape_pos"]) > 0.008:
                raise PlanningError("Tape roll moved before optimizer closing handoff")

        context.stage = "optimizer_grip"
        grip_in_motion(plan, context)
        before = read_scene_state(h)

        context.stage = "optimizer_transfer"
        start = before["gripper_pos"].copy()
        lifted = start + np.array([0.0, 0.0, 0.045])
        high = start.copy()
        high[2] = config.transfer_height
        over, over_rotation = _tray_pose("transfer", before, config, roll=roll)
        lower, lower_rotation = _tray_pose("lower", before, config, roll=roll)
        points = np.array([start, lifted, high, over, lower])
        rotations = [
            before["gripper_rotation"],
            before["gripper_rotation"],
            radial_approach_rotation(high, pitch=0.40, roll=roll),
            over_rotation,
            lower_rotation,
        ]
        plan = optimizer(points, rotations, 0, context, carrying=True)
        checked = False
        for index, q in enumerate(plan.trajectory[1:], 1):
            _optimizer_step(q, index, plan, context, carrying=True)
            if not checked and index >= plan.linear_end:
                if not check_grasp(before, read_scene_state(h)):
                    raise PlanningError("Tape roll failed optimizer vertical test lift")
                checked = True
                if error_demo:
                    context.stage = "lifted"
                    return EpisodeResult(True, seed, context.steps, context.stage, **errors)
            if checked and h.data.xpos[h.tape, 2] < 0.055:
                raise PlanningError("Tape roll dropped during optimizer transfer")

        context.stage = "release"
        release = context.command.copy()
        release[5] = jaw[0]
        execute_trajectory(generate_joint_trajectory(context.command, release, config), context, allow_tape=True)

        context.stage = "retreat"
        _move_to(*_tray_pose("retreat", read_scene_state(h), config, roll=roll), context, allow_tape=True)

        context.stage = "validate"
        for _ in range(25):
            step_and_record(context.command, context)
        if not check_placement(h):
            raise PlanningError("Tape roll is not resting inside the cardboard tray")
        return EpisodeResult(True, seed, context.steps, context.stage, **errors)
    except PlanningError as exc:
        discard_episode(dataset)
        return EpisodeResult(False, seed, context.steps, context.stage, str(exc), **errors)
    except BaseException:
        discard_episode(dataset)
        raise


def save_successful_episode(dataset, result: EpisodeResult):
    if not result.success:
        raise ValueError("Refusing to save an unsuccessful episode")
    if dataset is not None:
        dataset.save_episode(parallel_encoding=False)


def collect_demonstrations(h, config, args, dataset=None) -> list[EpisodeResult]:
    results = []
    successes = 0
    try:
        for attempt in range(args.max_attempts):
            result = run_optimizer_episode(h, config, args.seed + attempt, dataset, args.max_steps,
                                           error_demo=args.error_demo)
            if result.success:
                save_successful_episode(dataset, result)
                successes += 1
            results.append(result)
            status = "PASS" if result.success else "REJECT"
            print(f"[{status}] seed={result.seed} steps={result.steps} "
                  f"stage={result.stage} successes={successes}/{args.episodes}"
                  + (f" reason={result.reason}" if result.reason else ""), flush=True)
            if successes >= args.episodes:
                break
    finally:
        if args.report is not None:
            report = {
                "task": TASK_DESCRIPTION,
                "config": asdict(config),
                "mujoco_version": mujoco.__version__,
                "seed_start": args.seed,
                "requested_episodes": args.episodes,
                "recording": dataset is not None,
                "error_demo": args.error_demo,
                "successes": successes,
                "attempts": len(results),
                "failures_by_stage": dict(Counter(r.stage for r in results if not r.success)),
                "results": [asdict(r) for r in results],
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
    rate = successes / len(results) if results else 0.0
    print(f"[SUMMARY] successes={successes} attempts={len(results)} rate={rate:.1%}", flush=True)
    return results


def collect_custom_seeds(h, config, args, dataset=None) -> list[EpisodeResult]:
    results = []
    successes = 0
    try:
        for idx, seed in enumerate(CUSTOM_SEEDS, 1):
            result = run_optimizer_episode(
                h, config, seed, dataset, args.max_steps, error_demo=args.error_demo
            )
            if result.success:
                save_successful_episode(dataset, result)
                successes += 1
            results.append(result)
            status = "PASS" if result.success else "REJECT"
            print(
                f"[{status}] ({idx}/{len(CUSTOM_SEEDS)}) seed={result.seed} steps={result.steps} "
                f"stage={result.stage} successes={successes}/{len(CUSTOM_SEEDS)}"
                + (f" reason={result.reason}" if result.reason else ""),
                flush=True,
            )
    finally:
        if args.report is not None:
            report = {
                "task": TASK_DESCRIPTION,
                "config": asdict(config),
                "mujoco_version": mujoco.__version__,
                "seeds": CUSTOM_SEEDS,
                "recording": dataset is not None,
                "error_demo": args.error_demo,
                "successes": successes,
                "attempts": len(results),
                "failures_by_stage": dict(Counter(r.stage for r in results if not r.success)),
                "results": [asdict(r) for r in results],
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
    rate = successes / len(results) if results else 0.0
    print(f"[SUMMARY] successes={successes} attempts={len(results)} rate={rate:.1%}", flush=True)
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--xml", default="SO101/so101_tape.xml", help="Path to local MuJoCo scene XML")
    parser.add_argument("--optimizer-iterations", type=int, default=160)
    parser.add_argument("--max-jerk", type=float, default=8.0, help="Optimized motion limit, rad/s³")
    parser.add_argument("--full-grip-close", action="store_true")
    parser.add_argument("--repo-id", default="local/so101_tape_expert")
    parser.add_argument("--root", type=Path, help="New dataset directory; must not exist")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--max-steps", type=int, default=1800)
    parser.add_argument("--error-demo", choices=("true", "false"), default="false")
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--max-velocity", type=float, default=0.8)
    parser.add_argument("--max-acceleration", type=float, default=1.6)
    parser.add_argument("--custom", choices=("true", "false"), default="false")
    args = parser.parse_args(argv)
    args.error_demo = args.error_demo == "true"
    args.custom = args.custom == "true"
    if args.custom and not CUSTOM_SEEDS:
        parser.error("CUSTOM_SEEDS is empty")
    args.max_attempts = args.max_attempts if args.max_attempts is not None else 3 * args.episodes
    if not args.no_record:
        default_root = Path(__file__).resolve().parents[1] / "datasets" / args.repo_id.split("/")[-1]
        args.root = (args.root or default_root).expanduser().resolve()
        if args.root.exists():
            parser.error(f"Dataset directory already exists: {args.root}; choose a new --root")
        args.report = args.report or args.root / "expert_report.json"
    if args.report is not None:
        args.report = args.report.expanduser().resolve()
        if args.report.exists():
            parser.error(f"Report already exists: {args.report}; choose a new --report")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    config = ExpertConfig(max_velocity=args.max_velocity, max_acceleration=args.max_acceleration,
                          optimizer_iterations=args.optimizer_iterations, max_jerk=args.max_jerk,
                          contact_grasp=not args.full_grip_close)
    venv, dataset, preview = None, None, None
    try:
        if args.preview:
            preview = LivePreview()
        venv = create_environment(args.xml)
        obs, _ = venv.reset(seed=args.seed)
        h = inspect_environment(venv)
        if preview is not None:
            h.preview = preview
            preview.show(obs, "ready")
        if not args.no_record:
            args.root.parent.mkdir(parents=True, exist_ok=True)
            dataset = build_dataset(args.repo_id, args.root)
        print(f"[START] task=tape_roll fps={FPS} recording={dataset is not None}", flush=True)
        if args.custom:
            results = collect_custom_seeds(h, config, args, dataset)
            return 0 if all(r.success for r in results) else 2
        results = collect_demonstrations(h, config, args, dataset)
        return 0 if sum(r.success for r in results) >= args.episodes else 2
    except KeyboardInterrupt:
        print("[STOP] Interrupted; pending attempt discarded", flush=True)
        return 130
    finally:
        try:
            if dataset is not None:
                try:
                    discard_episode(dataset)
                finally:
                    dataset.finalize()
        finally:
            try:
                if venv is not None:
                    venv.close()
            finally:
                if preview is not None:
                    preview.close()


if __name__ == "__main__":
    raise SystemExit(main())