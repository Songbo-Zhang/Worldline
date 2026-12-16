"""Trusted acceptance fixture for LIBERO-Spatial task 2, initial state 9."""

import json

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
import numpy as np

from worldline.adapters.rua.libero import TRANSLATION, execute_pose, parse_pose


def main():
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(2), camera_heights=128, camera_widths=128)
    try:
        env.seed(7)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(2)[9])
        for _ in range(5):
            obs, *_ = env.step([0] * 7)
        assert not env.check_success()
        bodies = env.env.obj_body_id
        bowl = env.sim.data.body_xpos[bodies["akita_black_bowl_1"]].copy()
        plate = env.sim.data.body_xpos[bodies["plate_1"]].copy()

        def move(target, grip):
            nonlocal obs
            delta = (target - obs["robot0_eef_pos"]) * 100
            action = dict(zip(TRANSLATION, np.clip(delta, -20, 20).tolist(), strict=True))
            action.update(rx_rad=0, ry_rad=0, rz_rad=0, gripper=grip)
            obs, _, feedback = execute_pose(env, obs, parse_pose(json.dumps(action)), 24)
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
            raise RuntimeError("reference did not lift the bowl")
        move(plate + [0, 0.04, 0.16], "hold")
        move(plate + [0, 0.04, 0.16], "hold")
        move(plate + [0, 0.04, 0.10], "hold")
        closed_width = float(np.ptp(obs["robot0_gripper_qpos"]))
        move(obs["robot0_eef_pos"].copy(), "open")
        if float(np.ptp(obs["robot0_gripper_qpos"])) <= closed_width + 0.002:
            raise RuntimeError("reference gripper did not open at placement")
        success = bool(env.check_success())
        print(json.dumps({"success": success}), flush=True)
        return int(not success)
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
