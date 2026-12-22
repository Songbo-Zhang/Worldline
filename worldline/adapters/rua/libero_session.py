"""Persistent Worldline-owned LIBERO scenes and pose execution."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
from contextlib import redirect_stdout
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

from worldline.adapters.rua.libero import TRANSLATION, ROTATION, compact_pose_feedback, execute_pose, pose_state
from worldline.adapters.rua.model import validate_canonical_pose_action
from worldline.errors import InvalidAction
from worldline.storage import file_sha256

_SUITE_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 520,
}
_ACTION_CONTRACT = "worldline.rua.pose-action/1"
os.environ.setdefault("__GL_SHADER_DISK_CACHE_PATH", f"/tmp/nvidia-glcache-{os.getuid()}")
_CAMERA_MAP = (("agentview", "agentview_image"), ("wrist", "robot0_eye_in_hand_image"))
_ENVIRONMENT_DESCRIPTION = "\n".join(
    (
        "- agentview: a fixed camera. The robot base is at the top of its image, +x points toward the image bottom, and +y toward its left.",
        "- wrist: a camera on the gripper. With the gripper pointing down at yaw 0, +x points toward the image top and +y toward its right.",
        "- observations are captured after ten open-gripper settling steps and after each completed pose command.",
        "- LIBERO success is checked by the trusted environment after the policy stops.",
    )
)


def _suite(suite):
    from libero.libero import benchmark

    try:
        return benchmark.get_benchmark_dict()[suite]()
    except KeyError as error:
        raise ValueError(f"unknown LIBERO suite: {suite}") from error


@lru_cache(maxsize=32)
def _task_states(suite, task):
    import torch
    from libero.libero import get_libero_path

    definition = _suite(suite)
    if type(task) is not int or not 0 <= task < definition.n_tasks:
        raise ValueError(f"LIBERO task index is out of range: {(suite, task)}")
    entry = definition.get_task(task)
    path = Path(get_libero_path("init_states")) / entry.problem_folder / entry.init_states_file
    return torch.load(path, map_location="cpu", weights_only=False)


def case_hash(case):
    import numpy as np

    suite, task, initial = case
    states = _task_states(suite, task)
    if type(initial) is not int or not 0 <= initial < len(states):
        raise ValueError(f"LIBERO initial state index is out of range: {case}")
    return hashlib.sha256(np.asarray(states[initial]).tobytes()).hexdigest()


def task_identity(suite, task, *, expected=None):
    import numpy as np
    from libero.libero import get_libero_path

    definition = _suite(suite)
    if type(task) is not int or not 0 <= task < definition.n_tasks:
        raise ValueError(f"LIBERO task index is out of range: {(suite, task)}")
    entry = definition.get_task(task)
    bddl = Path(definition.get_task_bddl_file_path(task))
    init_states = Path(get_libero_path("init_states")) / entry.problem_folder / entry.init_states_file
    states = _task_states(suite, task)
    hashes = {
        "bddl_sha256": file_sha256(bddl),
        "initial_state_asset_sha256": file_sha256(init_states),
        "initial_state_count": len(states),
        "sample_state_sha256": hashlib.sha256(np.asarray(states[0]).tobytes()).hexdigest(),
        "native_step_limit": _SUITE_STEPS[suite],
    }
    if expected is not None and any(expected.get(key) != value for key, value in hashes.items()):
        raise ValueError("LIBERO task assets or initial-state metadata do not match the inventory")
    language = str(entry.language)
    instruction = re.sub(
        r"\b(left|right)\b", lambda match: {"left": "right", "right": "left"}[match.group(1)], language
    )
    return {"instruction": instruction, **hashes}


def backend_identity():
    from libero.libero import benchmark

    adapter = Path(__file__).with_name("libero.py")
    scene = Path(__file__)
    revision = subprocess.check_output(
        ["git", "-C", str(Path(benchmark.__file__).parent), "rev-parse", "HEAD"], text=True
    ).strip()
    return {
        "libero_revision": revision,
        "mujoco": version("mujoco"),
        "robosuite": version("robosuite"),
        "renderer": {
            "backend": os.environ.get("MUJOCO_GL", ""),
            "software": os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1",
        },
        "worldline_files": {"pose_controller": file_sha256(adapter), "scene_adapter": file_sha256(scene)},
    }


def _qwen_state(env, observation):
    from robosuite.utils import transform_utils

    body = env.sim.model.body_name2id("robot0_base")
    base_position = env.sim.data.body_xpos[body]
    base_rotation = env.sim.data.body_xmat[body].reshape(3, 3)
    arm_position = base_rotation.T @ (observation["robot0_eef_pos"] - base_position) * 100
    eef_rotation = transform_utils.quat2mat(observation["robot0_eef_quat"])
    local_rotation = base_rotation.T @ eef_rotation
    sine_pitch = max(-1.0, min(1.0, -float(local_rotation[2, 0])))
    if abs(sine_pitch) < 1.0 - 1e-9:
        rpy = (
            math.atan2(local_rotation[2, 1], local_rotation[2, 2]),
            math.asin(sine_pitch),
            math.atan2(local_rotation[1, 0], local_rotation[0, 0]),
        )
    else:
        rpy = (0.0, math.asin(sine_pitch), math.atan2(-local_rotation[0, 1], local_rotation[1, 1]))
    state = pose_state(observation)
    return {
        "arm": {
            "x": round(float(arm_position[0]), 1),
            "y": round(float(arm_position[1]), 1),
            "z": round(float(arm_position[2]), 1),
            "roll": round(float(rpy[0]), 2),
            "pitch": round(float(rpy[1]), 2),
            "yaw": round(float(rpy[2]), 2),
        },
        "gripper": {"width": round(state["gripper_width_cm"], 1)},
    }, {"eef_rpy_base_rad": [float(value) for value in rpy]}


class LiberoScene:
    """One indexed LIBERO scene, reused for each action and trusted verification."""

    def __init__(self, case, *, source=None):
        from libero.libero.envs import OffScreenRenderEnv
        from PIL import Image

        suite, task, initial = case
        if suite not in _SUITE_STEPS:
            raise ValueError(f"unsupported LIBERO suite: {suite}")
        if type(initial) is not int or not 0 <= initial < len(_task_states(suite, task)):
            raise ValueError(f"LIBERO initial state index is out of range: {case}")
        self.suite, self.task, self.initial = suite, task, initial
        self.definition = _suite(suite)
        self.instruction = task_identity(suite, task)["instruction"]
        if source is not None and (
            backend_identity() != source["backend"]
            or task_identity(suite, task, expected=source["definition"]) != source["definition"]
            or case_hash(case) != source["initial_state_sha256"]
            or source["sim_seed"] != 7
            or source.get("action_contract") != _ACTION_CONTRACT
        ):
            raise ValueError("LIBERO source lineage does not match installed assets or Worldline controller")
        bddl = Path(self.definition.get_task_bddl_file_path(task))
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl),
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_heights=512,
            camera_widths=512,
            use_camera_obs=True,
            hard_reset=False,
            horizon=_SUITE_STEPS[suite] + 10,
        )
        self.image_class = Image
        self.control_steps = 0
        self.feedback = None
        self.done = False
        self.closed = False
        try:
            self.env.seed(7)
            self.env.reset()
            self.raw_observation = self.env.set_init_state(_task_states(suite, task)[initial])
            for _ in range(10):
                self.raw_observation, *_ = self.env.step([0, 0, 0, 0, 0, 0, -1])
            if self.env.check_success():
                raise RuntimeError("initial state already satisfies the task")
            self.system_environment = {"description": _ENVIRONMENT_DESCRIPTION}
        except BaseException:
            self.close()
            raise

    def observation(self):
        frames = []
        for name, key in _CAMERA_MAP:
            output = io.BytesIO()
            self.image_class.fromarray(self.raw_observation[key][::-1, ::-1]).save(output, format="PNG")
            frames.append(
                {"name": name, "mime_type": "image/png", "data": base64.b64encode(output.getvalue()).decode("ascii")}
            )
        qwen_state, context = _qwen_state(self.env, self.raw_observation)
        base_rotation = (
            self.env.sim.data.body_xmat[self.env.sim.model.body_name2id("robot0_base")].reshape(3, 3).tolist()
        )
        state_context = {"base_rotation": base_rotation, "qwen_state": qwen_state, **context}
        return {
            "state": pose_state(self.raw_observation),
            "images": frames,
            "feedback": self.feedback,
            "done": self.done,
            "native_steps": self.control_steps,
            "adapter_context": state_context,
        }

    def step(self, action):
        action = validate_canonical_pose_action(action)
        if self.done:
            raise InvalidAction("LIBERO episode is already done")
        remaining = _SUITE_STEPS[self.suite] - self.control_steps
        if remaining <= 0:
            self.done = True
            return self.observation()
        pose_action = {
            **dict(zip(TRANSLATION, action["translation_world_cm"], strict=True)),
            **dict(zip(ROTATION, action["rotation_world_axis_angle_rad"], strict=True)),
            "gripper": action["gripper"],
        }
        self.raw_observation, env_done, feedback = execute_pose(
            self.env, self.raw_observation, pose_action, remaining, target_steps=50
        )
        self.control_steps += feedback["control_steps"]
        self.feedback = compact_pose_feedback(feedback)
        self.done = bool(env_done or self.env.check_success() or self.control_steps >= _SUITE_STEPS[self.suite])
        return self.observation()

    def verify(self):
        return bool(self.env.check_success())

    def close(self):
        if not self.closed:
            self.closed = True
            self.env.close()


def main():
    episode = None
    try:
        for line in sys.stdin:
            request = json.loads(line)
            try:
                with redirect_stdout(sys.stderr):
                    method = request["method"]
                    if method == "start" and episode is None:
                        episode = LiberoScene(request["case"], source=request["source"])
                        reply = {
                            "instruction": episode.instruction,
                            "environment": episode.system_environment,
                            "observation": episode.observation(),
                        }
                    elif method == "step" and episode is not None:
                        reply = episode.step(request["action"])
                    elif method == "verify" and episode is not None:
                        reply = {"success": episode.verify()}
                    else:
                        raise ValueError(f"unsupported simulator operation: {method}")
                response = {"result": reply}
            except Exception as error:
                response = {"error": f"{type(error).__name__}: {error}"}
            print(json.dumps(response, allow_nan=False, separators=(",", ":")), flush=True)
    finally:
        if episode:
            episode.close()


if __name__ == "__main__":
    main()
