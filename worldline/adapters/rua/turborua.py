"""TurboRUA LIBERO execution behind the wide Worldline pose contract."""

import hashlib
import importlib.util
from pathlib import Path

from .libero import GRIPPER, ROTATION, TRANSLATION, control_feedback, parse_pose, pose_state

REVISION = "742b00148a5af9113363fac0a7cffbd7c36c4d7a"
CONTROLLER_SHA256 = "afe823584c456c903a81ec934dfbc7f778ce4069804ee26ea2648cd7cf24011a"
PROTOCOL = "worldline.libero-pose-turborua-controller/1"
WARMUP_TICKS = 10
TARGET_TICKS = 100
SPATIAL_TICKS = 220


def base_origin(env):
    body = env.sim.model.body_name2id("robot0_base")
    return env.sim.data.body_xpos[body].copy()


def base_origin_state(obs, origin):
    """Report world-axis coordinates relative to the Panda base origin."""
    return pose_state({**obs, "robot0_eef_pos": obs["robot0_eef_pos"] - origin})


def base_origin_feedback(feedback, state, origin):
    aligned = {**feedback, "actual_pose": state}
    if "goal_position_cm" in feedback:
        aligned["goal_position_cm"] = {
            axis: round(feedback["goal_position_cm"][axis] - 100 * float(offset), 3)
            for axis, offset in zip("xyz", origin, strict=True)
        }
    return aligned


class TurboRUAController:
    """Use the pinned controller with Worldline's seven-field pose action."""

    def __init__(self, source: Path):
        if hashlib.sha256(source.read_bytes()).hexdigest() != CONTROLLER_SHA256:
            raise ValueError(f"controller.py must match TurboRUA revision {REVISION}")
        spec = importlib.util.spec_from_file_location("_worldline_turborua_controller", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.motion = module.MotionController

    def warmup(self, env):
        for _ in range(WARMUP_TICKS):
            obs, *_ = env.step([0, 0, 0, 0, 0, 0, -1])
        return obs

    def state(self, env, obs):
        base, _ = self.motion._base(env)
        return base_origin_state(obs, base)

    def execute(self, env, obs, action, budget):
        import numpy as np
        from robosuite.utils import transform_utils as transform

        gripper = action["gripper"]
        position, quat, _ = self.motion._tool(obs)
        _, basis = self.motion._base(env)
        world_delta = np.array([action[key] for key in TRANSLATION]) / 100
        rotation = transform.quat2mat(transform.axisangle2quat(np.array([action[key] for key in ROTATION])))
        goal_rotation = rotation @ transform.quat2mat(quat)
        rotation_delta = self.motion._matrix_to_rpy(basis.T @ goal_rotation) - self.motion._matrix_to_rpy(
            basis.T @ transform.quat2mat(quat)
        )
        raw = {
            "arm": dict(
                zip(("x", "y", "z", "roll", "pitch", "yaw"), [*(100 * (basis.T @ world_delta)), *rotation_delta])
            ),
            "gripper": {"width": -GRIPPER[gripper]},
        }
        move = self.motion(env, obs, raw)
        goal = move.pos_target.copy()
        goal_quat = move.quat_target.copy()
        before_width = self.state(env, obs)["gripper_width_cm"]
        obs, actions, _, done, reason = move.move(budget)
        state = self.state(env, obs)
        after, after_quat, _ = self.motion._tool(obs)
        return (
            obs,
            done,
            {
                **control_feedback(position, after, len(actions)),
                "actual_pose": state,
                "position_error_cm": round(100 * float(np.linalg.norm(goal - after)), 3),
                "rotation_error_rad": round(float(np.linalg.norm(self.motion._rotation(goal_quat, after_quat))), 5),
                "gripper": {
                    "command": gripper,
                    "width_cm": state["gripper_width_cm"],
                    "width_change_cm": round(state["gripper_width_cm"] - before_width, 3),
                },
                "reason": reason,
            },
        )


def parse_wide_pose(content, *, final_block=False):
    return parse_pose(content, final_block=final_block, translation_limit=60, rotation_limit=3.2)
