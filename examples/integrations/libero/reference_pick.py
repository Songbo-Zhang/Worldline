"""Trusted scripted grasp-and-place fixture for LIBERO Spatial."""

import argparse
import json

import numpy as np
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from libero.libero.envs.env_wrapper import ControlEnv

from worldline.adapters.rua.libero import (
    POSE_MAX_STEPS,
    STABLE_POSE_TARGET_STEPS,
    TRANSLATION,
    execute_pose,
    parse_pose,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stable-pose", action="store_true", help="Use stable native pose execution (default)")
    mode.add_argument("--legacy-pose", action="store_true", help="Use the original native pose controller")
    parser.add_argument("--case", nargs=2, type=int, default=(2, 9), metavar=("TASK", "INIT"))
    parser.add_argument("--headless", action="store_true", help="Disable camera rendering for the reference policy")
    args = parser.parse_args()
    stable = not args.legacy_pose
    task, initial = args.case
    if min(task, initial) < 0:
        parser.error("--case indices must be nonnegative")
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    if task >= suite.n_tasks or initial >= len(suite.get_task_init_states(task)):
        parser.error("--case indices are outside LIBERO Spatial")
    bddl = suite.get_task_bddl_file_path(task)
    if args.headless:
        env = ControlEnv(bddl_file_name=bddl, use_camera_obs=False, has_renderer=False, has_offscreen_renderer=False)
    else:
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
    try:
        env.seed(7)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(task)[initial])
        warmup_steps, warmup_grip = (10, -1) if stable else (5, 0)
        for _ in range(warmup_steps):
            obs, *_ = env.step([0] * 6 + [warmup_grip])
        if env.check_success():
            raise RuntimeError("reference initial state already satisfies the task")
        bodies = env.env.obj_body_id
        bowl = env.sim.data.body_xpos[bodies["akita_black_bowl_1"]].copy()
        plate = env.sim.data.body_xpos[bodies["plate_1"]].copy()

        def finish(reason):
            success = bool(env.check_success())
            print(json.dumps({"success": success, "reference_stop": reason}), flush=True)
            return int(not success)

        remaining = 220

        def move(target, grip):
            nonlocal obs, remaining
            delta = (target - obs["robot0_eef_pos"]) * 100
            action = dict(zip(TRANSLATION, np.clip(delta, -20, 20).tolist(), strict=True))
            action.update(rx_rad=0, ry_rad=0, rz_rad=0, gripper=grip)
            obs, _, feedback = execute_pose(
                env,
                obs,
                parse_pose(json.dumps(action)),
                remaining,
                stable=stable,
                target_steps=STABLE_POSE_TARGET_STEPS if stable else POSE_MAX_STEPS,
            )
            remaining -= feedback["control_steps"]
            print(json.dumps({"action": action, "feedback": feedback}), flush=True)

        # Approach this bowl at the rim, where the fingers can pinch it.
        grasp = bowl + [0, 0.04, 0.035]
        move(grasp + [0, 0, 0.12], "open")
        move(grasp, "open")
        move(grasp, "open")
        move(obs["robot0_eef_pos"].copy(), "close")
        move(grasp + [0, 0, 0.13], "hold")
        lifted = float(env.sim.data.body_xpos[bodies["akita_black_bowl_1"]][2] - bowl[2])
        print(json.dumps({"lift_m": lifted}), flush=True)
        if lifted < 0.05:
            return finish("insufficient_lift")
        move(plate + [0, 0.04, 0.16], "hold")
        move(plate + [0, 0.04, 0.16], "hold")
        move(plate + [0, 0.04, 0.10], "hold")
        closed_width = float(np.ptp(obs["robot0_gripper_qpos"]))
        move(obs["robot0_eef_pos"].copy(), "open")
        if float(np.ptp(obs["robot0_gripper_qpos"])) <= closed_width + 0.002:
            return finish("gripper_did_not_release")
        return finish("placement")
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
