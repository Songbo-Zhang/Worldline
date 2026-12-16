"""Policy-facing protocol for LIBERO OSC control."""

import json
import math
import re

from worldline.errors import InvalidAction

PROTOCOL = "worldline.libero-feedback/0.1"
CONTROL_INSTRUCTIONS = (
    "Use the camera directions in the observation to align horizontally before descending. "
    "Translation commands are normalized: 1.0 requests 5 cm along that world axis per control tick. "
    "Actual motion depends on the controller and contact. Inspect the measured displacement after each command. "
    "If descent stops making progress, reassess alignment and choose a different action. "
    "For tasks that do not involve grasping, follow the task instruction."
)


def _decode(content):
    text = content.strip() if isinstance(content, str) else ""
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[8:-4].strip()
    try:
        return json.loads(text)
    except ValueError as error:
        raise InvalidAction("return one JSON action") from error


def parse_control(content):
    """Accept a single bounded OSC vector as bare JSON or a complete JSON block."""
    action = _decode(content)
    if (
        not isinstance(action, list)
        or len(action) != 7
        or any(type(value) not in {int, float} or not -1 <= value <= 1 for value in action)
    ):
        raise InvalidAction("return seven finite numbers between -1 and 1")
    return action


def control_feedback(before, after, steps):
    return {
        "translation_cm": [round(100 * (end - start), 2) for start, end in zip(before, after, strict=True)],
        "control_steps": steps,
    }


def camera_axes(camera_position, camera_rotation, position, *, wrist=False):
    """Project local world-axis motion into the delivered LIBERO image.

    The script flips both raw array axes. Horizontal image motion is therefore
    opposite the camera right vector, and vertical motion follows camera up.
    The wrist camera uses a point along its optical axis if the tool is behind it.
    """
    right, up, back = zip(*camera_rotation, strict=True)
    relative = [value - origin for value, origin in zip(position, camera_position, strict=True)]
    depth = -sum(value * axis for value, axis in zip(relative, back, strict=True))
    if depth <= 0.001 or wrist:
        horizontal = vertical = 0
    else:
        horizontal = sum(value * axis for value, axis in zip(relative, right, strict=True)) / depth
        vertical = sum(value * axis for value, axis in zip(relative, up, strict=True)) / depth
    result = {}
    for axis, name in enumerate(("x", "y")):
        dx = -(right[axis] + horizontal * back[axis])
        dy = up[axis] + vertical * back[axis]
        if abs(dx) + abs(dy) < 1e-6:
            result[name] = "along the viewing direction"
        elif abs(dx) >= abs(dy):
            result[name] = "right" if dx > 0 else "left"
        else:
            result[name] = "up" if dy > 0 else "down"
    return result


POSE_PROTOCOL = "worldline.libero-pose/0.3"
TRANSLATION = ("dx_cm", "dy_cm", "dz_cm")
ROTATION = ("rx_rad", "ry_rad", "rz_rad")
GRIPPER = {"hold": 0, "open": -1, "close": 1}
POSE_MAX_STEPS = 24
POSE_INSTRUCTIONS = (
    "Control a Franka Panda from the two camera images and robot state. "
    "Return one JSON object with dx_cm, dy_cm, dz_cm, rx_rad, ry_rad, rz_rad and gripper. "
    "State position and gripper width are in centimeters. State orientation is an axis-angle vector in radians. "
    "Translation is relative to the current end effector along world axes, with +z up. "
    "Each translation component must be between -20 and 20 centimeters. "
    "The rotation vector uses world axes, with each component between -0.5 and 0.5 radians. "
    'Gripper must be "hold", "open" or "close". '
    "Use the image-axis hints to align with the target and the execution feedback to adjust the next action. "
    "Remaining translation and rotation in the feedback are signed world-axis corrections from actual to target. "
    "Gripper width is measured from the fingers. Width change does not confirm a grasp. "
    "A command seeks one fixed target and returns after settling, stalling, or exhausting its control budget."
)


def xyz_cm(values):
    return dict(zip("xyz", (round(100 * float(value), 3) for value in values), strict=True))


def pose_state(observation):
    from robosuite.utils import transform_utils as transform

    return {
        "position_cm": xyz_cm(observation["robot0_eef_pos"]),
        "orientation_axis_angle_rad": dict(
            zip(
                "xyz",
                (round(float(v), 4) for v in transform.quat2axisangle(observation["robot0_eef_quat"])),
                strict=True,
            )
        ),
        "gripper_width_cm": round(
            100 * abs(float(observation["robot0_gripper_qpos"][0] - observation["robot0_gripper_qpos"][1])), 3
        ),
    }


def pose_request_options(reasoning, action_format):
    options = {"chat_template_kwargs": {"enable_thinking": reasoning}}
    if action_format == "json-object":
        options["response_format"] = {"type": "json_object"}
    return options


def parse_pose(content, *, final_block=False):
    """Read a bounded Cartesian target offset with an explicit gripper command."""
    if final_block:
        text = content.strip() if isinstance(content, str) else ""
        match = re.search(r"(?:^|\n)```json\r?\n([^`]+)\r?\n```$", text)
        if not match or "```" in text[: match.start()]:
            raise InvalidAction("end the response with exactly one complete JSON action block")
        content = match[1]
    action = _decode(content)
    fields = (*TRANSLATION, *ROTATION)
    if not isinstance(action, dict) or action.keys() != {*fields, "gripper"}:
        raise InvalidAction("return the seven named pose fields")
    for key, limit in zip(fields, (20, 20, 20, 0.5, 0.5, 0.5), strict=True):
        value = action[key]
        if type(value) not in {int, float} or not -limit <= value <= limit:
            raise InvalidAction(f"{key} must be between {-limit} and {limit}")
    if not isinstance(action["gripper"], str) or action["gripper"] not in GRIPPER:
        raise InvalidAction("gripper must be hold, open or close")
    return action


class PoseProgress:
    def __init__(self, budget):
        self.budget = budget
        self.steps = 0
        self.settled = 0
        self.recent_errors = []

    def update(self, position_error, rotation_error, stationary):
        self.steps += 1
        if position_error <= 0.005 and rotation_error <= 0.05 and stationary:
            self.settled += 1
            if self.settled >= 2:
                return "reached"
        else:
            self.settled = 0
        error = math.hypot(position_error, 0.1 * rotation_error)
        self.recent_errors = [*self.recent_errors[-5:], error]
        if (
            self.steps >= 6
            and self.settled == 0
            and stationary
            and max(self.recent_errors) - min(self.recent_errors) < 0.001
        ):
            return "stalled"
        return "budget" if self.steps >= self.budget else None


def execute_pose(env, obs, action, budget):
    """Track a fixed target over bounded LIBERO OSC ticks."""
    import numpy as np
    from robosuite.utils import transform_utils as transform

    if budget < 1:
        raise ValueError("pose execution needs a positive control budget")
    controller = env.robots[0].controller
    scale = np.asarray(controller.output_max)
    if (
        not controller.use_delta
        or controller.impedance_mode != "fixed"
        or scale.shape != (6,)
        or not np.all(scale > 0)
        or not np.allclose(controller.output_min, -scale)
        or not np.allclose(controller.input_max, 1)
        or not np.allclose(controller.input_min, -1)
    ):
        raise ValueError("pose execution requires symmetric six-axis delta OSC")
    position_key, orientation_key = "robot0_eef_pos", "robot0_eef_quat"
    gripper_key = "robot0_gripper_qpos"
    before = obs[position_key].copy()
    initial_width_cm = pose_state(obs)["gripper_width_cm"]
    goal_position = before + np.array([action[key] for key in TRANSLATION]) / 100
    goal_rotation = transform.quat2mat(
        transform.axisangle2quat(np.array([action[key] for key in ROTATION]))
    ) @ transform.quat2mat(obs[orientation_key])

    def errors(observation):
        rotation = goal_rotation @ transform.quat2mat(observation[orientation_key]).T
        return goal_position - observation[position_key], transform.quat2axisangle(transform.mat2quat(rotation))

    progress = PoseProgress(min(budget, POSE_MAX_STEPS))
    position_error, rotation_error = errors(obs)
    while True:
        previous_position = obs[position_key].copy()
        previous_orientation = obs[orientation_key].copy()
        previous_gripper = obs[gripper_key].copy()
        osc = np.clip(np.concatenate((position_error, rotation_error)) / scale, -1, 1)
        obs, _, done, _ = env.step([*osc, GRIPPER[action["gripper"]]])
        position_error, rotation_error = errors(obs)
        orientation_change = 2 * math.acos(min(1.0, abs(float(previous_orientation @ obs[orientation_key]))))
        stationary = (
            math.dist(previous_position, obs[position_key]) <= 0.001
            and orientation_change <= 0.02
            and math.dist(previous_gripper, obs[gripper_key]) <= 0.001
        )
        reason = progress.update(
            float(np.linalg.norm(position_error)), float(np.linalg.norm(rotation_error)), stationary
        )
        success = bool(env.check_success())
        if success or done or reason:
            state = pose_state(obs)
            return (
                obs,
                done,
                {
                    **control_feedback(before, obs[position_key], progress.steps),
                    "actual_pose": state,
                    "remaining_translation_cm": xyz_cm(position_error),
                    "remaining_rotation_rad": dict(
                        zip("xyz", (round(float(v), 4) for v in rotation_error), strict=True)
                    ),
                    "position_error_cm": round(100 * float(np.linalg.norm(position_error)), 2),
                    "rotation_error_rad": round(float(np.linalg.norm(rotation_error)), 4),
                    "pose_within_tolerance": float(np.linalg.norm(position_error)) <= 0.005
                    and float(np.linalg.norm(rotation_error)) <= 0.05,
                    "gripper": {
                        "command": action["gripper"],
                        "qpos": obs[gripper_key].tolist(),
                        "width_cm": state["gripper_width_cm"],
                        "width_change_cm": round(state["gripper_width_cm"] - initial_width_cm, 3),
                        "stationary": math.dist(previous_gripper, obs[gripper_key]) <= 0.001,
                    },
                    "reason": "task_success" if success else "environment_done" if done else reason,
                },
            )
