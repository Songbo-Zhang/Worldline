"""Run matched LIBERO cases with direct control or camera and motion feedback."""

import base64
import hashlib
import importlib.metadata as metadata
import io
import json
import argparse
from pathlib import Path
import subprocess
import time
import urllib.request
from uuid import uuid4
from dataclasses import asdict

import numpy as np
from PIL import Image
from robosuite import macros

from worldline.adapters.rua.libero import (
    CONTROL_INSTRUCTIONS,
    PROTOCOL,
    POSE_PROTOCOL,
    POSE_INSTRUCTIONS,
    STABLE_POSE_INSTRUCTIONS,
    STABLE_POSE_PROTOCOL,
    camera_axes,
    control_feedback,
    compact_pose_feedback,
    execute_pose,
    execution_profile_id,
    native_pose_limits,
    parse_control,
    parse_pose,
    pose_request_options,
    pose_state,
    use_full_osc_inertia,
)
from worldline.adapters.rua import libero as native_libero
from worldline.adapters.rua import turborua
from worldline.errors import BudgetExceeded, InvalidAction
from worldline.harnesses.pose_budget import check_pose_split, fit_pose_context, reported_tokens
from worldline.results import ArtifactRef, NormalizedResult
from worldline.media import MARKER, MediaStore, MessageHistory, hydrate_media
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
model = "Qwen3.5-9B"
seed = 7
repeat = 4
system = (
    "You control a Franka Panda in simulation. Use both labeled camera views and robot proprioception. "
    "Return exactly one JSON array of seven numbers and nothing else: [dx,dy,dz,rx,ry,rz,grip]. "
    "Values must be between -1 and 1. The first three are normalized world-frame translation deltas "
    "(positive z moves up), the next three are incremental rotations, and grip=-1 opens, +1 closes. "
    "One command repeats for four control ticks. Use small movements near objects. "
    "Move above the target object, lower and grasp it, lift, move over the receptacle and release when appropriate."
)


def write(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def image_url(array):
    out = io.BytesIO()
    Image.fromarray(array[::-1, ::-1].copy()).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def run_episode(
    root,
    endpoint,
    mode,
    turn_limit,
    suite_name,
    task_id,
    init_index,
    *,
    reasoning=False,
    context_images=2,
    output_tokens=160,
    action_format="json-object",
    control_steps=None,
    context_tokens=None,
    episode_tokens=None,
    thinking_tokens=None,
    trim_context=False,
    split="evaluation",
    split_manifest=None,
    provenance=None,
    turbo=None,
    pose_prompt=None,
    model_name=None,
    target_steps=None,
    stable_pose=True,
    trace_control=False,
    osc_full_inertia=False,
    wide_base_origin=False,
    render_on_demand=False,
):
    if split not in {"train", "evaluation"}:
        raise ValueError("invalid episode split")
    if split == "train" or split_manifest is not None:
        check_pose_split(split_manifest, split, [(suite_name, task_id, init_index)])
    if split == "train" and mode != "pose":
        raise ValueError("training collection requires pose mode")
    model_name = model_name or model
    stable_pose = mode == "pose" and not turbo and stable_pose
    if mode == "pose" and not turbo:
        target_steps, _ = native_pose_limits(stable=stable_pose, target_steps=target_steps)
    default_pose_prompt = STABLE_POSE_INSTRUCTIONS if stable_pose else POSE_INSTRUCTIONS
    protocol = PROTOCOL
    if mode == "pose":
        protocol = turborua.PROTOCOL if turbo else STABLE_POSE_PROTOCOL if stable_pose else POSE_PROTOCOL
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl = Path(suite.get_task_bddl_file_path(task_id))
    state = suite.get_task_init_states(task_id)[init_index]
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl),
        camera_heights=256,
        camera_widths=256,
        camera_names=["agentview", "robot0_eye_in_hand"],
        use_camera_obs=not render_on_demand,
    )
    episode = root / "episodes" / suite_name / f"task-{task_id:03d}-init-{init_index:03d}"
    episode.mkdir(parents=True, exist_ok=True)
    result = dict(
        suite=suite_name,
        split=split,
        seed=seed,
        task_id=task_id,
        init_index=init_index,
        task=task.language,
        bddl_sha256=hashlib.sha256(bddl.read_bytes()).hexdigest(),
        init_sha256=hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
        turns=0,
        invalid_actions=0,
        policy_steps=0,
        success=False,
        outcome="failure",
        termination="turn_limit",
        total_tokens=0,
        unknown_usage_requests=0,
        first_valid_action=None,
    )
    pose = mode == "pose"
    step_limit = turn_limit * repeat if control_steps is None else control_steps
    messages = MessageHistory(MediaStore(episode))
    start = time.monotonic()
    try:
        env.seed(seed)
        env.reset()
        obs = env.set_init_state(state)
        if turbo:
            obs = turbo.warmup(env)
        elif stable_pose:
            for _ in range(10):
                obs, *_ = env.step([0] * 6 + [-1])
        else:
            for _ in range(5):
                obs, *_ = env.step([0, 0, 0, 0, 0, 0, 0])
        if osc_full_inertia:
            use_full_osc_inertia(env.robots[0].controller)
        if env.check_success():
            raise RuntimeError("initial state already satisfies the task")
        origin = turborua.base_origin(env) if wide_base_origin else None
        if trace_control:
            result["initial_pose_after_warmup"] = pose_state(obs)
        history = []
        feedback = None
        with (episode / "trace.jsonl").open("w") as journal:
            for turn in range(turn_limit):
                if render_on_demand:
                    view = image_url(env.sim.render(width=256, height=256, camera_name="agentview"))
                    wrist = image_url(env.sim.render(width=256, height=256, camera_name="robot0_eye_in_hand"))
                else:
                    view = image_url(obs["agentview_image"])
                    wrist = image_url(obs["robot0_eye_in_hand_image"])
                state_text = {
                    k: np.round(obs[k], 4).tolist()
                    for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
                }
                if pose:
                    if turbo or wide_base_origin:
                        state_text = turbo.state(env, obs) if turbo else turborua.base_origin_state(obs, origin)
                    else:
                        state_text = pose_state(obs)
                guidance = ""
                if mode in {"feedback", "pose"}:
                    axes = {}
                    for name in ("agentview", "robot0_eye_in_hand"):
                        cam = env.sim.model.camera_name2id(name)
                        axes[name] = camera_axes(
                            env.sim.data.cam_xpos[cam],
                            env.sim.data.cam_xmat[cam].reshape(3, 3),
                            obs["robot0_eef_pos"],
                            wrist=name == "robot0_eye_in_hand",
                        )
                    guidance = f"\nApproximate image directions for positive world-axis motion: {axes}."
                    if feedback is not None:
                        visible_feedback = (
                            compact_pose_feedback(feedback) if stable_pose and "actual_pose" in feedback else feedback
                        )
                        guidance += f"\nMeasured response to previous action: {visible_feedback}."
                prompt = system + (" " + CONTROL_INSTRUCTIONS if mode == "feedback" else "")
                if pose:
                    prompt = pose_prompt or default_pose_prompt
                    if action_format == "final-block":
                        prompt += " End your reply with exactly one fenced json action block."
                    if not messages:
                        messages.append({"role": "system", "content": prompt})
                request = dict(
                    model=model_name,
                    temperature=0,
                    seed=seed,
                    max_tokens=output_tokens if pose else 96,
                    messages=[
                        {"role": "system", "content": prompt},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Task: {task.language}\nRobot state: {state_text}\nRecent commands: {history[-5:] if not pose else []}{guidance}\nExternal camera:",
                                },
                                {"type": "image_url", "image_url": {"url": view}},
                                {"type": "text", "text": "Wrist camera:"},
                                {"type": "image_url", "image_url": {"url": wrist}},
                            ],
                        },
                    ],
                )
                if pose:
                    messages.append(request["messages"][-1])
                    selected = messages.model_context(
                        max_images=context_images, max_bytes=2 * 1024 * 1024, hydrate=False
                    )
                    request.update(pose_request_options(reasoning, action_format))
                prompt_tokens = None
                if context_tokens is not None or episode_tokens is not None:

                    def tokenize(candidate):
                        body = {
                            "model": request["model"],
                            "messages": hydrate_media(candidate, episode),
                            "chat_template_kwargs": request["chat_template_kwargs"],
                        }
                        with http.open(
                            urllib.request.Request(
                                endpoint + "/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"}
                            ),
                            timeout=60,
                        ) as response:
                            counts = json.load(response)
                        return counts.get("count"), counts.get("max_model_len")

                    selected, prompt_tokens, request["max_tokens"] = fit_pose_context(
                        selected,
                        tokenize,
                        output_tokens,
                        context_tokens,
                        episode_tokens - result["total_tokens"] if episode_tokens is not None else None,
                        trim=trim_context,
                    )
                if pose:
                    request["messages"] = hydrate_media(selected, episode)
                if thinking_tokens is not None:
                    request["thinking_token_budget"] = min(thinking_tokens, max(0, request["max_tokens"] - 160))
                requested_at = time.monotonic()
                req = urllib.request.Request(
                    endpoint + "/v1/chat/completions",
                    json.dumps(request).encode(),
                    {"Content-Type": "application/json"},
                )
                with http.open(req, timeout=60) as response:
                    reply = json.load(response)
                choice = reply["choices"][0]
                message = choice["message"]
                raw = message.get("content")
                if pose:
                    messages.append({"role": "assistant", "content": raw or ""})
                result["turns"] += 1
                used = reported_tokens(reply.get("usage"))
                if used is None:
                    result["unknown_usage_requests"] += 1
                    if episode_tokens is not None:
                        raise ValueError("token-budgeted endpoint must report prompt and completion usage")
                else:
                    result["total_tokens"] += used
                action = None
                action_error = None
                try:
                    if pose and choice.get("finish_reason") == "length":
                        raise InvalidAction("response reached the output token limit")
                    action = (
                        (turborua.parse_wide_pose if turbo or wide_base_origin else parse_pose)(raw, final_block=action_format == "final-block")
                        if pose
                        else parse_control(raw)
                        if mode != "baseline"
                        else json.loads(raw)
                    )
                    if not pose and (
                        not isinstance(action, list)
                        or len(action) != 7
                        or any(type(v) not in {float, int} or not -1 <= v <= 1 for v in action)
                    ):
                        action = None
                except (TypeError, ValueError) as error:
                    action_error = str(error)
                event = dict(turn=turn, proprioception=state_text, raw=raw, action=action, usage=reply.get("usage"))
                event["action_status"] = (
                    "valid"
                    if action is not None
                    else "truncated"
                    if choice.get("finish_reason") == "length"
                    else "invalid"
                )
                event["action_error"] = action_error
                event["request_duration_s"] = time.monotonic() - requested_at
                event["prompt_token_preflight"] = prompt_tokens
                event["output_token_limit"] = request["max_tokens"]
                event["thinking_token_limit"] = request.get("thinking_token_budget")
                if action is not None and result["first_valid_action"] is None:
                    result["first_valid_action"] = dict(
                        turn=turn + 1,
                        elapsed_s=time.monotonic() - start,
                        total_tokens=None if result["unknown_usage_requests"] else result["total_tokens"],
                    )
                if action is None:
                    result["invalid_actions"] += 1
                    history.append(
                        "invalid; return the named pose fields"
                        if pose
                        else "invalid; reply with one JSON array of seven numbers"
                    )
                elif pose:
                    remaining = step_limit - result["policy_steps"]
                    if turbo:
                        obs, done, feedback = turbo.execute(env, obs, action, remaining)
                    else:
                        control_trace = [] if trace_control else None
                        obs, done, feedback = execute_pose(
                            env, obs, action, remaining,
                            target_steps=target_steps,
                            stable=stable_pose,
                            on_tick=control_trace.append if trace_control else None,
                        )
                        if wide_base_origin:
                            feedback = turborua.base_origin_feedback(
                                feedback, turborua.base_origin_state(obs, origin), origin
                            )
                        if trace_control:
                            event["control_trace"] = control_trace
                    result["policy_steps"] += feedback["control_steps"]
                    history.append({"action": action, "execution": feedback})
                    event["feedback"] = feedback
                else:
                    history.append(action)
                    before = obs["robot0_eef_pos"].copy()
                    steps_before = result["policy_steps"]
                    for _ in range(repeat):
                        obs, _, done, _ = env.step(action)
                        result["policy_steps"] += 1
                        if env.check_success() or done:
                            break
                    feedback = control_feedback(
                        before.tolist(), obs["robot0_eef_pos"].tolist(), result["policy_steps"] - steps_before
                    )
                    event["feedback"] = feedback
                if pose:
                    event["observation"] = messages[-2]
                    event["request_images"] = [
                        {"message_index": index, **part["image_url"]["url"][MARKER]}
                        for index, item in enumerate(selected)
                        if isinstance(item["content"], list)
                        for part in item["content"]
                        if part["type"] == "image_url"
                    ]
                    event["request_message_count"] = len(request["messages"])
                    event["dropped_messages"] = len(messages) - 1 - len(selected)
                    event["finish_reason"] = choice.get("finish_reason")
                    event["reasoning"] = message.get("reasoning") or message.get("reasoning_content")
                    if action is None:
                        feedback = {"error": "The previous reply did not contain a valid complete pose action."}
                if mode in {"feedback", "pose"}:
                    event["guidance"] = guidance
                result["success"] = bool(env.check_success())
                event["success"] = result["success"]
                journal.write(json.dumps(event) + "\n")
                journal.flush()
                if turn == 0:
                    for name, frame in [("external", view), ("wrist", wrist)]:
                        (episode / f"{name}.png").write_bytes(base64.b64decode(frame.split(",", 1)[1]))
                if result["success"]:
                    result["outcome"] = "success"
                    result["termination"] = "task_success"
                    break
                if action is not None and (done or result["policy_steps"] >= step_limit):
                    result["termination"] = "environment_done" if done else "control_steps"
                    break
                if episode_tokens is not None and result["total_tokens"] >= episode_tokens:
                    result["termination"] = "episode_tokens"
                    break
    except BudgetExceeded as error:
        result["termination"] = str(error)
    except Exception as error:
        result.update(
            outcome="infra_error", termination="infrastructure_error", error=f"{type(error).__name__}: {error}"
        )
    finally:
        env.close()
    result["duration_s"] = time.monotonic() - start
    if pose:
        trajectory = episode / "trajectory.json"
        write(
            trajectory,
            {
                "schema_version": "worldline.messages/0.2",
                "protocol": protocol,
                "split": split,
                "messages": list(messages),
            },
        )
    result["reward"] = None if result["outcome"] == "infra_error" else float(result["success"])
    write(episode / "result.json", result)
    if pose:
        task_id = f"libero/{suite_name}/{task_id}/{init_index}"
        version = hashlib.sha256((result["bddl_sha256"] + result["init_sha256"]).encode()).hexdigest()
        write(
            episode / "result.normalized.json",
            asdict(
                NormalizedResult(
                    "worldline.result/0.1",
                    protocol,
                    uuid4().hex,
                    task_id,
                    result["outcome"],
                    result["reward"],
                    metrics={
                        "n_turns": result["turns"],
                        "sim_steps": result["policy_steps"],
                        "invalid_actions": result["invalid_actions"],
                    },
                    usage={"total_tokens": result["total_tokens"]},
                    artifacts=(ArtifactRef("agent_trace", trajectory.name, trajectory.stat().st_size),),
                    source=str(episode.resolve()),
                    error=result.get("error"),
                    task_version=version,
                    comparison_key=(
                        f"{task_id}@{version}:{execution_profile_id(provenance)}" if provenance else None
                    ),
                    model=model_name,
                    agent=protocol,
                    task_metadata={
                        "seed": seed,
                        "split": split,
                        "split_group": task_id,
                        "source": {
                            "revision": (provenance or {}).get("libero_git"),
                            "bddl_sha256": result["bddl_sha256"],
                            "init_sha256": result["init_sha256"],
                        },
                        "evaluation": provenance or {},
                    },
                )
            ),
        )
    print(json.dumps(result), flush=True)
    return result


def run_case(root, endpoint, mode, turns, case, **options):
    suite_name, task_id, init_index = case
    try:
        return run_episode(root, endpoint, mode, turns, *case, **options)
    except Exception as error:
        return dict(
            suite=suite_name,
            task_id=task_id,
            init_index=init_index,
            outcome="infra_error",
            error=f"{type(error).__name__}: {error}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("baseline", "format", "feedback", "pose"), required=True)
    parser.add_argument("--model", default=model)
    parser.add_argument("--turborua-controller", type=Path, help="Pinned TurboRUA LIBERO controller.py")
    parser.add_argument("--pose-prompt", type=Path, help="Override the pose system prompt")
    parser.add_argument("--turns", type=int, default=150)
    parser.add_argument("--case", nargs=3, action="append", required=True, metavar=("SUITE", "TASK", "INITIAL_STATE"))
    parser.add_argument("--reasoning", action="store_true", help="Enable Qwen thinking")
    parser.add_argument("--context-images", type=int, choices=(2, 4), default=2)
    parser.add_argument("--output-tokens", type=int)
    parser.add_argument("--action-format", choices=("json-object", "final-block"))
    parser.add_argument("--control-steps", type=int, help="Independent pose control-step budget")
    parser.add_argument("--render-on-demand", action="store_true", help="Render only when requesting a policy action")
    parser.add_argument("--trace-control", action="store_true", help="Record native pose control steps in the trace")
    native_mode = parser.add_mutually_exclusive_group()
    native_mode.add_argument("--stable-pose", action="store_true", help="Use stable native pose execution (default)")
    native_mode.add_argument("--legacy-pose", action="store_true", help="Use the original native pose controller")
    parser.add_argument("--wide-base-origin", action="store_true", help="Use wide pose actions and base-origin observations")
    parser.add_argument("--osc-full-inertia", action="store_true", help="Use full task-space inertia for stable pose")
    parser.add_argument("--target-steps", type=int, help="Per-target pose control-step budget for native mode")
    parser.add_argument("--context-tokens", type=int, help="Prompt plus completion budget per request")
    parser.add_argument("--episode-tokens", type=int, help="Cumulative prompt plus completion budget")
    parser.add_argument("--thinking-tokens", type=int, help="vLLM thinking-token budget, reserving 160 output tokens")
    parser.add_argument("--context-overflow", choices=("stop", "trim"), default="stop")
    parser.add_argument("--split", choices=("train", "evaluation"), default="evaluation")
    parser.add_argument("--split-manifest", type=Path)
    args = parser.parse_args()
    if (args.turborua_controller or args.pose_prompt) and args.mode != "pose":
        parser.error("controller and pose prompt options require pose mode")
    native_pose = args.mode == "pose" and not args.turborua_controller
    if (args.stable_pose or args.legacy_pose or args.trace_control) and not native_pose:
        parser.error("--stable-pose, --legacy-pose and --trace-control require native pose mode")
    args.stable_pose = native_pose and not args.legacy_pose
    if args.osc_full_inertia and not args.stable_pose:
        parser.error("--osc-full-inertia requires stable pose")
    if args.wide_base_origin and (not native_pose or args.pose_prompt is None):
        parser.error("--wide-base-origin requires native pose mode and a matching --pose-prompt")
    if args.target_steps is not None:
        if args.mode != "pose" or args.turborua_controller:
            parser.error("--target-steps requires native pose mode")
        if not 1 <= args.target_steps <= 600:
            parser.error("--target-steps must be between 1 and 600")
    target_steps = None
    effective_stall_steps = None
    if args.mode == "pose":
        if args.turborua_controller:
            target_steps = turborua.TARGET_TICKS
        else:
            try:
                target_steps, effective_stall_steps = native_pose_limits(
                    stable=args.stable_pose,
                    target_steps=args.target_steps,
                )
            except ValueError as error:
                parser.error(str(error))
    if args.turborua_controller and args.control_steps is None:
        parser.error("TurboRUA controller requires an explicit --control-steps budget")
    turbo = turborua.TurboRUAController(args.turborua_controller) if args.turborua_controller else None
    prompt = args.pose_prompt.read_text().strip() if args.pose_prompt else None
    default_pose_prompt = STABLE_POSE_INSTRUCTIONS if args.stable_pose else POSE_INSTRUCTIONS
    if args.context_overflow == "trim" and (args.mode != "pose" or args.context_tokens is None):
        parser.error("context trimming requires pose mode and --context-tokens")
    if args.split == "train" and (args.mode != "pose" or args.split_manifest is None):
        parser.error("training collection requires pose mode and --split-manifest")

    token_options = (args.context_tokens, args.episode_tokens, args.thinking_tokens)
    if any(value is not None and value < 1 for value in token_options):
        parser.error("token budgets must be positive")
    if args.thinking_tokens is not None and not args.reasoning:
        parser.error("--thinking-tokens requires --reasoning")
    if args.mode != "pose" and (
        args.reasoning
        or args.context_images != 2
        or args.output_tokens is not None
        or args.action_format is not None
        or args.control_steps is not None
        or any(value is not None for value in token_options)
    ):
        parser.error("reasoning and context options require pose mode")
    if args.output_tokens is not None and not 1 <= args.output_tokens <= 4096:
        parser.error("--output-tokens must be between 1 and 4096")
    if args.control_steps is not None and not 1 <= args.control_steps <= 600:
        parser.error("--control-steps must be between 1 and 600")
    action_format = args.action_format or ("final-block" if args.reasoning else "json-object")
    output_tokens = args.output_tokens or (1024 if args.reasoning else 160)
    if not 1 <= args.turns <= 150:
        parser.error("--turns must be between 1 and 150")
    if macros.IMAGE_CONVENTION != "opengl":
        parser.error("the camera projection requires robosuite's opengl image convention")
    cases = [(suite, int(task), int(index)) for suite, task, index in args.case]
    if any(task < 0 or index < 0 for _, task, index in cases):
        parser.error("case indices must be nonnegative")
    manifest_bytes = None
    split_manifest = None
    if args.split_manifest is not None:
        manifest_bytes = args.split_manifest.read_bytes()
        try:
            split_manifest = json.loads(manifest_bytes)
            check_pose_split(split_manifest, args.split, cases)
        except ValueError as error:
            parser.error(str(error))
    if len(set(cases)) != len(cases):
        parser.error("duplicate case")
    with http.open(args.endpoint.rstrip("/") + "/v1/models", timeout=5) as response:
        if args.model not in [item["id"] for item in json.load(response)["data"]]:
            parser.error(f"endpoint must serve {args.model}")
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(benchmark.__file__).resolve().parent
    write(
        args.output / "plan.json",
        dict(
            model=args.model,
            mode=args.mode,
            protocol=turborua.PROTOCOL if turbo else STABLE_POSE_PROTOCOL if args.stable_pose else POSE_PROTOCOL if args.mode == "pose" else PROTOCOL,
            controller_revision=turborua.REVISION if turbo else None,
            controller_sha256=turborua.CONTROLLER_SHA256 if turbo else None,
            native_source_sha256=hashlib.sha256(Path(native_libero.__file__).read_bytes()).hexdigest(),
            cases=cases,
            seed=seed,
            split=args.split,
            split_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest() if manifest_bytes is not None else None,
            context_overflow=args.context_overflow,
            turn_limit=args.turns,
            control_repeat=None if args.mode == "pose" else repeat,
            policy_step_limit=args.control_steps or args.turns * repeat,
            pose_step_limit=target_steps,
            trace_control=args.trace_control,
            render_on_demand=args.render_on_demand,
            osc_full_inertia=args.osc_full_inertia,
            settle_on_stall=args.stable_pose,
            compact_feedback=args.stable_pose,
            wide_base_origin=args.wide_base_origin,
            motion_stall_steps=effective_stall_steps,
            warmup_ticks=turborua.WARMUP_TICKS if turbo else 10 if args.stable_pose else 5,
            warmup_gripper="open" if turbo or args.stable_pose else "hold",
            max_output_tokens=output_tokens if args.mode == "pose" else 96,
            reasoning=args.reasoning,
            context_tokens=args.context_tokens,
            episode_tokens=args.episode_tokens,
            thinking_tokens=args.thinking_tokens,
            context_images=args.context_images,
            context_bytes=2 * 1024 * 1024 if args.mode == "pose" else None,
            action_format=action_format if args.mode == "pose" else None,
            image_size=[256, 256],
            temperature=0,
            prompt=(prompt or default_pose_prompt) if args.mode == "pose" else system,
            feedback_prompt=CONTROL_INSTRUCTIONS if args.mode == "feedback" else None,
            libero_git=subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
            packages={name: metadata.version(name) for name in ("mujoco", "robosuite", "torch")},
        ),
    )
    provenance = json.loads((args.output / "plan.json").read_text())
    results = []
    for case in cases:
        results.append(
            run_case(
                args.output,
                args.endpoint.rstrip("/"),
                args.mode,
                args.turns,
                case,
                reasoning=args.reasoning,
                context_images=args.context_images,
                output_tokens=output_tokens,
                action_format=action_format,
                control_steps=args.control_steps,
                context_tokens=args.context_tokens,
                episode_tokens=args.episode_tokens,
                thinking_tokens=args.thinking_tokens,
                trim_context=args.context_overflow == "trim",
                split=args.split,
                split_manifest=split_manifest,
                provenance=provenance,
                turbo=turbo,
                pose_prompt=prompt,
                model_name=args.model,
                target_steps=target_steps,
                stable_pose=args.stable_pose,
                trace_control=args.trace_control,
                render_on_demand=args.render_on_demand,
                osc_full_inertia=args.osc_full_inertia,
                wide_base_origin=args.wide_base_origin,
            )
        )
        write(args.output / "report.json", results)
    return int(any(row["outcome"] == "infra_error" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
