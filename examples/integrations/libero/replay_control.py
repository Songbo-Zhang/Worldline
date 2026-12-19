"""Verify a Worldline native LIBERO control trace in a fresh simulator."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import subprocess
from pathlib import Path

from worldline.adapters.rua.libero import (
    GRIPPER,
    POSE_PROTOCOL,
    STABLE_POSE_PROTOCOL,
    control_contacts,
    pose_state,
    use_full_osc_inertia,
)


def recorded_ticks(path, result, plan):
    """Validate trace shape and step accounting before touching the simulator."""
    replayable = {
        POSE_PROTOCOL,
        STABLE_POSE_PROTOCOL,
        "worldline.libero-pose-stable/0.1",
        "worldline.libero-pose-stable/0.2",
    }
    if plan["protocol"] not in replayable or not plan.get("trace_control"):
        raise ValueError("recording must use native pose mode with --trace-control")
    ticks = []
    with path.open() as stream:
        for line in stream:
            turn = json.loads(line)
            rows = turn.get("control_trace", [])
            expected = turn.get("feedback", {}).get("control_steps", 0)
            if len(rows) != expected or expected > plan["pose_step_limit"]:
                raise ValueError(f"turn {turn['turn']} has inconsistent control-step accounting")
            for step, row in enumerate(rows, 1):
                action = row["action"]
                if (
                    row["step"] != step
                    or len(action) != 7
                    or any(
                        type(value) not in {float, int} or not math.isfinite(value) or abs(value) > 1
                        for value in action
                    )
                ):
                    raise ValueError(f"invalid recorded action at turn {turn['turn']}, step {step}")
                ticks.append((turn["turn"], row))
    if not ticks or len(ticks) != result["policy_steps"] or len(ticks) > plan["policy_step_limit"]:
        raise ValueError("recording has missing steps or exceeds the episode budget")
    return ticks


def replay(episode):
    import numpy as np
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv

    plan = json.loads((episode.parents[2] / "plan.json").read_text())
    result = json.loads((episode / "result.json").read_text())
    if result["outcome"] not in {"success", "failure"}:
        raise ValueError("episode has no task verdict")
    ticks = recorded_ticks(episode / "trace.jsonl", result, plan)
    case = [result["suite"], result["task_id"], result["init_index"]]
    if case not in plan["cases"] or result["seed"] != plan["seed"]:
        raise ValueError("episode identity differs from the run plan")
    for name, version in plan["packages"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError(f"package version differs for {name}")
    source = Path(benchmark.__file__).resolve().parent
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != plan["libero_git"]:
        raise ValueError("LIBERO revision differs from the recording")
    suite = benchmark.get_benchmark_dict()[result["suite"]]()
    bddl = Path(suite.get_task_bddl_file_path(result["task_id"]))
    initial = suite.get_task_init_states(result["task_id"])[result["init_index"]]
    if hashlib.sha256(bddl.read_bytes()).hexdigest() != result["bddl_sha256"]:
        raise ValueError("BDDL differs from the recording")
    if hashlib.sha256(np.asarray(initial).tobytes()).hexdigest() != result["init_sha256"]:
        raise ValueError("initial state differs from the recording")

    env = ControlEnv(bddl_file_name=str(bddl), use_camera_obs=False, has_renderer=False, has_offscreen_renderer=False)
    try:
        env.seed(plan["seed"])
        env.reset()
        observation = env.set_init_state(initial)
        for _ in range(plan["warmup_ticks"]):
            observation, *_ = env.step([0] * 6 + [GRIPPER[plan["warmup_gripper"]]])
        if plan.get("osc_full_inertia"):
            use_full_osc_inertia(env.robots[0].controller)
        if "initial_pose_after_warmup" in result and pose_state(observation) != result["initial_pose_after_warmup"]:
            raise ValueError("pose differs before the first control step")
        if env.check_success():
            raise ValueError("task is already complete after warmup")
        for index, (turn, row) in enumerate(ticks, 1):
            observation, _, done, _ = env.step(row["action"])
            actual = pose_state(observation)
            success = bool(env.check_success())
            if "contacts" in row and control_contacts(env.sim) != row["contacts"]:
                raise ValueError(f"contact divergence at turn {turn}, step {row['step']}")
            if actual != row["actual_pose"]:
                raise ValueError(
                    f"pose divergence at turn {turn}, step {row['step']}: expected {row['actual_pose']}, got {actual}"
                )
            if success != row["success"] or bool(done) != row["done"]:
                raise ValueError(
                    f"verdict divergence at turn {turn}, step {row['step']}: "
                    f"expected success={row['success']}, done={row['done']}; got success={success}, done={bool(done)}"
                )
            if (done or success) and index != len(ticks):
                raise ValueError("trace continues after simulator termination")
        if success != result["success"] or success != (result["outcome"] == "success"):
            raise ValueError("replayed verifier verdict differs from the recorded verdict")
    finally:
        env.close()
    return {"case": case, "control_steps_verified": len(ticks), "success": success}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(replay(args.episode.resolve())))
    except (OSError, ValueError) as error:
        parser.exit(1, f"control replay: {error}\n")


if __name__ == "__main__":
    main()
