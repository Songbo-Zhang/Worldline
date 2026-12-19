"""Check native LIBERO reach, grasp commands, a blocked descent and a retreat."""

import argparse
import json

from worldline.adapters.rua.libero import (
    POSE_MAX_STEPS,
    ROTATION,
    STABLE_POSE_TARGET_STEPS,
    TRANSLATION,
    execute_pose,
    parse_pose,
)

FREE_MOTION = (
    (12, 8, 3, 0, 0, 0, "open"),
    (0, 0, 0, 0, 0, 0.25, "hold"),
    (-12, -8, -3, 0, 0, -0.25, "hold"),
    (0, 0, 0, 0, 0, 0, "close"),
    (0, 0, 0, 0, 0, 0, "open"),
)
BLOCKED_DESCENT = (
    (0, 0, -20, 0, 0, 0, "hold"),
    (0, 0, -20, 0, 0, 0, "hold"),
    (0, 0, 10, 0, 0, 0, "hold"),
)
BLOCKED_TASKS = {0, 4, 9}


def check_case(suite, task, sequence, *, stable):
    from libero.libero.envs.env_wrapper import ControlEnv

    env = ControlEnv(
        bddl_file_name=suite.get_task_bddl_file_path(task),
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=False,
    )
    rows = []
    try:
        env.seed(7)
        env.reset()
        obs = env.set_init_state(suite.get_task_init_states(task)[0])
        for _ in range(10):
            obs, *_ = env.step([0] * 6 + [-1])
        remaining = 220
        for values in sequence:
            action = parse_pose(json.dumps(dict(zip((*TRANSLATION, *ROTATION, "gripper"), values, strict=True))))
            obs, done, feedback = execute_pose(
                env,
                obs,
                action,
                remaining,
                stable=stable,
                target_steps=STABLE_POSE_TARGET_STEPS if stable else POSE_MAX_STEPS,
            )
            remaining -= feedback["control_steps"]
            rows.append(feedback)
            if done or remaining == 0:
                break
    finally:
        env.close()
    return rows


def main():
    from libero.libero import benchmark

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-pose", action="store_true")
    args = parser.parse_args()
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    passed = True
    for task in range(suite.n_tasks):
        scenarios = [("free_motion", FREE_MOTION, ["reached"] * 5)]
        if task in BLOCKED_TASKS:
            scenarios.append(("blocked_descent", BLOCKED_DESCENT, ["reached", "stalled", "reached"]))
        for name, sequence, expected in scenarios:
            rows = check_case(suite, task, sequence, stable=not args.legacy_pose)
            reasons = [row["reason"] for row in rows]
            matched = reasons == expected
            passed &= matched
            print(
                json.dumps(
                    {
                        "task": task,
                        "initial_state": 0,
                        "scenario": name,
                        "matched": matched,
                        "reasons": reasons,
                        "steps": [row["control_steps"] for row in rows],
                        "position_error_cm": [row["position_error_cm"] for row in rows],
                    }
                ),
                flush=True,
            )
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
