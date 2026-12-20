"""Policy-facing protocol for LIBERO OSC control."""

import hashlib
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
POSE_REMAINDER_INSTRUCTION = (
    "Remaining translation and rotation in the feedback are signed world-axis corrections from actual to target. "
)

POSE_INSTRUCTIONS = (
    "Control a Franka Panda from the two camera images and robot state. "
    "Return one JSON object with dx_cm, dy_cm, dz_cm, rx_rad, ry_rad, rz_rad and gripper. "
    "State position and gripper width are in centimeters. State orientation is an axis-angle vector in radians. "
    "Translation is relative to the current end effector along world axes, with +z up. "
    "Each translation component must be between -20 and 20 centimeters. "
    "The rotation vector uses world axes, with each component between -0.5 and 0.5 radians. "
    'Gripper must be "hold", "open" or "close". '
    "Use the image-axis hints to align with the target and the execution feedback to adjust the next action. "
    f"{POSE_REMAINDER_INSTRUCTION}"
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


def parse_pose(content, *, final_block=False, translation_limit=20, rotation_limit=0.5):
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
    for key, limit in zip(fields, (translation_limit,) * 3 + (rotation_limit,) * 3, strict=True):
        value = action[key]
        if type(value) not in {int, float} or not -limit <= value <= limit:
            raise InvalidAction(f"{key} must be between {-limit} and {limit}")
    if not isinstance(action["gripper"], str) or action["gripper"] not in GRIPPER:
        raise InvalidAction("gripper must be hold, open or close")
    return action


STABLE_POSE_PROTOCOL = "worldline.libero-pose-stable/0.3"
STABLE_POSE_TARGET_STEPS = 50
STABLE_POSE_STALL_STEPS = 6
STABLE_POSE_INSTRUCTIONS = POSE_INSTRUCTIONS.replace(
    POSE_REMAINDER_INSTRUCTION,
    "Feedback reports actual motion and the magnitude of the remaining pose errors. ",
)


def execution_profile_id(plan):
    """Identify the settings that determine an episode's execution behavior."""
    fields = (
        "protocol",
        "controller_sha256",
        "native_source_sha256",
        "libero_git",
        "packages",
        "control_repeat",
        "policy_step_limit",
        "pose_step_limit",
        "warmup_ticks",
        "warmup_gripper",
        "render_on_demand",
        "osc_full_inertia",
        "settle_on_stall",
        "compact_feedback",
        "wide_base_origin",
        "motion_stall_steps",
    )
    payload = json.dumps({field: plan.get(field) for field in fields}, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def compact_pose_feedback(feedback):
    """Project native diagnostics onto the feedback expected by a TurboRUA-trained policy."""
    reasons = {"task_success": "done", "stalled": "stopped", "gripper_blocked": "stopped"}
    return {
        "translation_cm": feedback["translation_cm"],
        "control_steps": feedback["control_steps"],
        "actual_pose": feedback["actual_pose"],
        "position_error_cm": feedback["position_error_cm"],
        "rotation_error_rad": feedback["rotation_error_rad"],
        "gripper": {key: feedback["gripper"][key] for key in ("command", "width_cm", "width_change_cm")},
        "reason": reasons.get(feedback["reason"], feedback["reason"]),
    }


def use_full_osc_inertia(controller):
    """Use robosuite's native task-space inertia coupling behavior."""
    if not hasattr(controller, "uncoupling"):
        raise ValueError("OSC inertia coupling switch is unavailable")
    controller.uncoupling = False


def panda_gripper_state(command, actuator_opening, width_m, width_delta_m):
    """Distinguish an obstructed opening from a closure on an object."""
    fingers_still = abs(width_delta_m) <= 0.0005
    if command == "hold":
        return "complete" if fingers_still else "moving"
    if abs(actuator_opening + GRIPPER[command]) >= 0.125:
        return "moving"
    if command == "open":
        if abs(width_m - 0.08) <= 0.005:
            return "complete"
        return "blocked" if fingers_still else "moving"
    return "complete" if fingers_still or width_m <= 0.005 else "moving"


def control_contacts(sim):
    """Record simulator contacts for diagnostics, outside the policy observation."""
    rows = []
    for index in range(sim.data.ncon):
        contact = sim.data.contact[index]
        first, second = int(contact.geom1), int(contact.geom2)
        rows.append(
            {
                "geom1": sim.model.geom_id2name(first),
                "geom2": sim.model.geom_id2name(second),
                "geom1_id": first,
                "geom2_id": second,
                "distance_m": round(float(contact.dist), 6),
            }
        )
    return rows


def native_pose_limits(*, target_steps=None):
    """Resolve and validate native execution limits before opening a simulator."""
    if target_steps is not None and (type(target_steps) is not int or target_steps < 1):
        raise ValueError("target_steps must be a positive integer")
    return target_steps or STABLE_POSE_TARGET_STEPS, STABLE_POSE_STALL_STEPS


def pose_control_budget(remaining_steps, target_steps):
    """Return the steps available to one target under the episode budget."""
    if type(remaining_steps) is not int or type(target_steps) is not int:
        raise ValueError("control budgets must be integers")
    if remaining_steps < 1 or target_steps < 1:
        raise ValueError("control budgets must be positive")
    return min(remaining_steps, target_steps)


class SettlingPoseProgress:
    """Track position and rotation separately and settle before returning after a stall."""

    def __init__(self, budget):
        self.budget = budget
        self.steps = self.no_progress = self.slow_no_progress = 0
        self.best_position = self.best_rotation = math.inf
        self.braking = False

    def update(self, position_error, rotation_error, slow, *, gripper_complete):
        self.steps += 1
        reached = position_error <= 0.003 and rotation_error <= 0.02
        if slow and gripper_complete and (reached or self.braking):
            return "stalled" if self.braking else "reached"
        if self.steps >= self.budget:
            return "budget"
        if self.braking:
            return None
        if reached or position_error < self.best_position - 0.001 or rotation_error < self.best_rotation - 0.005:
            self.best_position = min(self.best_position, position_error)
            self.best_rotation = min(self.best_rotation, rotation_error)
            self.no_progress = self.slow_no_progress = 0
        else:
            self.no_progress += 1
            self.slow_no_progress = self.slow_no_progress + 1 if slow else 0
        if self.no_progress >= STABLE_POSE_STALL_STEPS or self.slow_no_progress >= 2:
            self.braking = True
            return "stalled" if slow and gripper_complete else "brake"
        return None


def execute_pose(
    env,
    obs,
    action,
    budget,
    *,
    target_steps=None,
    on_tick=None,
):
    """Track a fixed target over bounded LIBERO OSC ticks."""
    import numpy as np
    from robosuite.utils import transform_utils as transform

    target_steps, _ = native_pose_limits(target_steps=target_steps)
    available = pose_control_budget(budget, target_steps)
    robot = env.robots[0]
    controller = robot.controller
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

    def errors(observation, target_position, target_rotation):
        rotation = target_rotation @ transform.quat2mat(observation[orientation_key]).T
        return target_position - observation[position_key], transform.quat2axisangle(transform.mat2quat(rotation))

    tracking_position, tracking_rotation = goal_position, goal_rotation
    position_tolerance, rotation_tolerance = 0.003, 0.02
    progress = SettlingPoseProgress(available)
    site = controller.eef_name
    span = np.array([0.015] * 3 + [0.15] * 3)
    gripper = env.robots[0].gripper

    def velocity():
        return np.concatenate((env.sim.data.get_site_xvelp(site), env.sim.data.get_site_xvelr(site)))

    def width(observation):
        return abs(float(np.diff(observation[gripper_key])[0]))

    position_error, rotation_error = errors(obs, tracking_position, tracking_rotation)
    while True:
        previous_gripper = obs[gripper_key].copy()
        error = np.concatenate((position_error, rotation_error))
        grip = GRIPPER[action["gripper"]]
        command = (error - 0.04 * velocity()) / span
        if abs(float(gripper.current_action[0]) + grip) < 0.125:
            grip = 0
        osc = np.clip(command, -1, 1)
        previous_width = width(obs)
        native_action = [*map(float, osc), grip]
        obs, _, done, _ = env.step(native_action)
        position_error, rotation_error = errors(obs, tracking_position, tracking_rotation)
        position_norm = float(np.linalg.norm(position_error))
        rotation_norm = float(np.linalg.norm(rotation_error))
        speed = velocity()
        gripper_status = panda_gripper_state(
            action["gripper"], float(gripper.current_action[0]), width(obs), width(obs) - previous_width
        )
        slow = np.linalg.norm(speed[:3]) < 0.03 and np.linalg.norm(speed[3:]) < 0.15
        reason = progress.update(
            position_norm,
            rotation_norm,
            slow,
            gripper_complete=gripper_status != "moving" or action["gripper"] == "hold",
        )
        if reason == "brake":
            tracking_position = obs[position_key].copy()
            tracking_rotation = transform.quat2mat(obs[orientation_key])
            position_error, rotation_error = errors(obs, tracking_position, tracking_rotation)
            reason = None
        if reason == "reached" and gripper_status == "blocked":
            reason = "gripper_blocked"
        success = bool(env.check_success())
        if on_tick is not None:
            requested_position_error, requested_rotation_error = errors(obs, goal_position, goal_rotation)
            on_tick(
                {
                    "step": progress.steps,
                    "action": native_action,
                    "actual_pose": pose_state(obs),
                    "goal_position_cm": xyz_cm(goal_position),
                    "contacts": control_contacts(env.sim),
                    "error_cm": xyz_cm(requested_position_error),
                    "error_rad": requested_rotation_error.tolist(),
                    "braking": progress.braking,
                    "done": bool(done),
                    "success": success,
                    "reason": reason,
                }
            )
        if success or done or reason:
            position_error, rotation_error = errors(obs, goal_position, goal_rotation)
            state = pose_state(obs)
            return (
                obs,
                done,
                {
                    **control_feedback(before, obs[position_key], progress.steps),
                    "actual_pose": state,
                    "goal_position_cm": xyz_cm(goal_position),
                    "goal_orientation_xyzw": transform.mat2quat(goal_rotation).tolist(),
                    "gripper_command_complete": gripper_status == "complete",
                    "gripper_status": gripper_status,
                    "remaining_translation_cm": xyz_cm(position_error),
                    "remaining_rotation_rad": dict(
                        zip("xyz", (round(float(v), 4) for v in rotation_error), strict=True)
                    ),
                    "position_error_cm": round(100 * float(np.linalg.norm(position_error)), 2),
                    "rotation_error_rad": round(float(np.linalg.norm(rotation_error)), 4),
                    "pose_within_tolerance": float(np.linalg.norm(position_error)) <= position_tolerance
                    and float(np.linalg.norm(rotation_error)) <= rotation_tolerance,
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


def parse_wide_pose(content, *, final_block=False):
    return parse_pose(content, final_block=final_block, translation_limit=60, rotation_limit=3.2)
