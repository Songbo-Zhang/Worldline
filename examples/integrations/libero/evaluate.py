"""Run LIBERO episodes with the native Worldline pose controller."""

import argparse
import base64
import hashlib
import io
import json
import subprocess
import time
import urllib.request
from dataclasses import asdict
from importlib import metadata
from pathlib import Path
from uuid import uuid4

import numpy as np
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image
from robosuite import macros

from worldline.adapters.rua import libero as native_libero
from worldline.adapters.rua.libero import (
    STABLE_POSE_INSTRUCTIONS,
    STABLE_POSE_PROTOCOL,
    base_origin,
    base_origin_feedback,
    base_origin_state,
    camera_axes,
    compact_pose_feedback,
    execute_pose,
    execution_profile_id,
    native_pose_limits,
    parse_pose,
    parse_wide_pose,
    pose_request_options,
    pose_state,
)
from worldline.errors import BudgetExceeded, InvalidAction
from worldline.harnesses.pose_budget import check_pose_split, fit_pose_context, reported_tokens
from worldline.media import MARKER, MediaStore, MessageHistory, hydrate_media
from worldline.results import ArtifactRef, NormalizedResult

http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
model = "Qwen3.5-9B"
seed = 7
repeat = 4


def write(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def image_url(array):
    out = io.BytesIO()
    Image.fromarray(array[::-1, ::-1].copy()).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def observe(env, obs, task, state, feedback, render_on_demand):
    frames = []
    axes = {}
    for name in ("agentview", "robot0_eye_in_hand"):
        frame = env.sim.render(width=256, height=256, camera_name=name) if render_on_demand else obs[f"{name}_image"]
        frames.append(image_url(frame))
        cam = env.sim.model.camera_name2id(name)
        axes[name] = camera_axes(
            env.sim.data.cam_xpos[cam],
            env.sim.data.cam_xmat[cam].reshape(3, 3),
            obs["robot0_eef_pos"],
            wrist=name == "robot0_eye_in_hand",
        )
    view, wrist = frames
    guidance = f"\nApproximate image directions for positive world-axis motion: {axes}."
    if feedback is not None:
        visible = compact_pose_feedback(feedback) if "actual_pose" in feedback else feedback
        guidance += f"\nMeasured response to previous action: {visible}."
    observation = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": f"Task: {task}\nRobot state: {state}\nRecent commands: []{guidance}\nExternal camera:",
            },
            {"type": "image_url", "image_url": {"url": view}},
            {"type": "text", "text": "Wrist camera:"},
            {"type": "image_url", "image_url": {"url": wrist}},
        ],
    }
    return observation, guidance, view, wrist


def pose_request(
    endpoint,
    model_name,
    messages,
    episode,
    *,
    reasoning,
    action_format,
    context_images,
    output_tokens,
    context_tokens,
    thinking_tokens,
    remaining_tokens,
    trim_context,
):
    selected = messages.model_context(max_images=context_images, max_bytes=2 * 1024 * 1024, hydrate=False)
    request = dict(
        model=model_name,
        temperature=0,
        seed=seed,
        max_tokens=output_tokens,
        **pose_request_options(reasoning, action_format),
    )
    prompt_tokens = None
    if context_tokens is not None or remaining_tokens is not None:

        def tokenize(candidate):
            body = {
                "model": model_name,
                "messages": hydrate_media(candidate, episode),
                "chat_template_kwargs": request["chat_template_kwargs"],
            }
            req = urllib.request.Request(
                endpoint + "/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"}
            )
            with http.open(req, timeout=60) as response:
                counts = json.load(response)
            return counts.get("count"), counts.get("max_model_len")

        selected, prompt_tokens, request["max_tokens"] = fit_pose_context(
            selected,
            tokenize,
            output_tokens,
            context_tokens,
            remaining_tokens,
            trim=trim_context,
        )
    request["messages"] = hydrate_media(selected, episode)
    if thinking_tokens is not None:
        request["thinking_token_budget"] = min(thinking_tokens, max(0, request["max_tokens"] - 160))
    return request, selected, prompt_tokens


def run_episode(
    root,
    endpoint,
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
    pose_prompt=None,
    model_name=None,
    target_steps=None,
    trace_control=False,
    wide_base_origin=False,
    render_on_demand=False,
):
    if split not in {"train", "evaluation"}:
        raise ValueError("invalid episode split")
    if split == "train" or split_manifest is not None:
        check_pose_split(split_manifest, split, [(suite_name, task_id, init_index)])
    model_name = model_name or model
    target_steps, _ = native_pose_limits(target_steps=target_steps)
    protocol = STABLE_POSE_PROTOCOL
    prompt = pose_prompt or STABLE_POSE_INSTRUCTIONS
    if action_format == "final-block":
        prompt += " End your reply with exactly one fenced json action block."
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
    result = {
        "suite": suite_name,
        "split": split,
        "seed": seed,
        "task_id": task_id,
        "init_index": init_index,
        "task": task.language,
        "bddl_sha256": hashlib.sha256(bddl.read_bytes()).hexdigest(),
        "init_sha256": hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
        "turns": 0,
        "invalid_actions": 0,
        "policy_steps": 0,
        "success": False,
        "outcome": "failure",
        "termination": "turn_limit",
        "total_tokens": 0,
        "unknown_usage_requests": 0,
        "first_valid_action": None,
    }
    step_limit = turn_limit * repeat if control_steps is None else control_steps
    messages = MessageHistory(MediaStore(episode))
    messages.append({"role": "system", "content": prompt})
    start = time.monotonic()
    try:
        env.seed(seed)
        env.reset()
        obs = env.set_init_state(state)
        for _ in range(10):
            obs, *_ = env.step([0] * 6 + [-1])
        if env.check_success():
            raise RuntimeError("initial state already satisfies the task")
        origin = base_origin(env) if wide_base_origin else None
        if trace_control:
            result["initial_pose_after_warmup"] = pose_state(obs)
        feedback = None
        with (episode / "trace.jsonl").open("w") as journal:
            for turn in range(turn_limit):
                state_text = base_origin_state(obs, origin) if wide_base_origin else pose_state(obs)
                observation, guidance, view, wrist = observe(
                    env, obs, task.language, state_text, feedback, render_on_demand
                )
                messages.append(observation)
                request, selected, prompt_tokens = pose_request(
                    endpoint,
                    model_name,
                    messages,
                    episode,
                    reasoning=reasoning,
                    action_format=action_format,
                    context_images=context_images,
                    output_tokens=output_tokens,
                    context_tokens=context_tokens,
                    thinking_tokens=thinking_tokens,
                    remaining_tokens=episode_tokens - result["total_tokens"] if episode_tokens is not None else None,
                    trim_context=trim_context,
                )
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
                    if choice.get("finish_reason") == "length":
                        raise InvalidAction("response reached the output token limit")
                    parse = parse_wide_pose if wide_base_origin else parse_pose
                    action = parse(raw, final_block=action_format == "final-block")
                except (TypeError, ValueError) as error:
                    action_error = str(error)
                event = {
                    "turn": turn,
                    "proprioception": state_text,
                    "raw": raw,
                    "action": action,
                    "usage": reply.get("usage"),
                }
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
                    result["first_valid_action"] = {
                        "turn": turn + 1,
                        "elapsed_s": time.monotonic() - start,
                        "total_tokens": None if result["unknown_usage_requests"] else result["total_tokens"],
                    }
                if action is None:
                    result["invalid_actions"] += 1
                    feedback = {"error": "The previous reply did not contain a valid complete pose action."}
                else:
                    control_trace = [] if trace_control else None
                    obs, done, feedback = execute_pose(
                        env,
                        obs,
                        action,
                        step_limit - result["policy_steps"],
                        target_steps=target_steps,
                        on_tick=control_trace.append if trace_control else None,
                    )
                    if wide_base_origin:
                        feedback = base_origin_feedback(feedback, base_origin_state(obs, origin), origin)
                    if trace_control:
                        event["control_trace"] = control_trace
                    result["policy_steps"] += feedback["control_steps"]
                    event["feedback"] = feedback
                event.update(
                    observation=messages[-2],
                    request_images=[
                        {"message_index": index, **part["image_url"]["url"][MARKER]}
                        for index, item in enumerate(selected)
                        if isinstance(item["content"], list)
                        for part in item["content"]
                        if part["type"] == "image_url"
                    ],
                    request_message_count=len(request["messages"]),
                    dropped_messages=len(messages) - 1 - len(selected),
                    finish_reason=choice.get("finish_reason"),
                    reasoning=message.get("reasoning") or message.get("reasoning_content"),
                    guidance=guidance,
                )
                result["success"] = bool(env.check_success())
                event["success"] = result["success"]
                record_turn(episode, journal, event, view, wrist)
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
    except Exception as error:  # noqa: BLE001 - record simulator and endpoint failures as infrastructure errors.
        result.update(
            outcome="infra_error", termination="infrastructure_error", error=f"{type(error).__name__}: {error}"
        )
    finally:
        env.close()
    result["duration_s"] = time.monotonic() - start
    archive_episode(episode, messages, result, protocol, provenance, model_name)
    print(json.dumps(result), flush=True)
    return result


def record_turn(episode, journal, event, view, wrist):
    journal.write(json.dumps(event) + "\n")
    journal.flush()
    if event["turn"] == 0:
        for name, frame in (("external", view), ("wrist", wrist)):
            (episode / f"{name}.png").write_bytes(base64.b64decode(frame.split(",", 1)[1]))


def archive_episode(episode, messages, result, protocol, provenance, model_name):
    suite_name, task_id, init_index = (result[key] for key in ("suite", "task_id", "init_index"))
    split = result["split"]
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
                comparison_key=(f"{task_id}@{version}:{execution_profile_id(provenance)}" if provenance else None),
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


def run_case(root, endpoint, turns, case, **options):
    suite_name, task_id, init_index = case
    try:
        return run_episode(root, endpoint, turns, *case, **options)
    except Exception as error:  # noqa: BLE001 - isolate setup or archive failures to this case.
        return {
            "suite": suite_name,
            "task_id": task_id,
            "init_index": init_index,
            "outcome": "infra_error",
            "error": f"{type(error).__name__}: {error}",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("pose",), default="pose")
    parser.add_argument("--model", default=model)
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
    parser.add_argument(
        "--wide-base-origin", action="store_true", help="Use base-origin observations and a wider rotation range"
    )
    parser.add_argument("--target-steps", type=int, help="Per-target pose control-step budget for native mode")
    parser.add_argument("--context-tokens", type=int, help="Prompt plus completion budget per request")
    parser.add_argument("--episode-tokens", type=int, help="Cumulative prompt plus completion budget")
    parser.add_argument("--thinking-tokens", type=int, help="vLLM thinking-token budget, reserving 160 output tokens")
    parser.add_argument("--context-overflow", choices=("stop", "trim"), default="stop")
    parser.add_argument("--split", choices=("train", "evaluation"), default="evaluation")
    parser.add_argument("--split-manifest", type=Path)
    args = parser.parse_args()
    if args.wide_base_origin and args.pose_prompt is None:
        parser.error("--wide-base-origin requires a matching --pose-prompt")
    if args.target_steps is not None and not 1 <= args.target_steps <= 600:
        parser.error("--target-steps must be between 1 and 600")
    target_steps, effective_stall_steps = native_pose_limits(target_steps=args.target_steps)
    prompt = args.pose_prompt.read_text().strip() if args.pose_prompt else None
    if args.context_overflow == "trim" and args.context_tokens is None:
        parser.error("context trimming requires --context-tokens")
    if args.split == "train" and args.split_manifest is None:
        parser.error("training collection requires --split-manifest")

    token_options = (args.context_tokens, args.episode_tokens, args.thinking_tokens)
    if any(value is not None and value < 1 for value in token_options):
        parser.error("token budgets must be positive")
    if args.thinking_tokens is not None and not args.reasoning:
        parser.error("--thinking-tokens requires --reasoning")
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
        {
            "model": args.model,
            "mode": args.mode,
            "protocol": STABLE_POSE_PROTOCOL,
            "native_source_sha256": hashlib.sha256(Path(native_libero.__file__).read_bytes()).hexdigest(),
            "cases": cases,
            "seed": seed,
            "split": args.split,
            "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest() if manifest_bytes is not None else None,
            "context_overflow": args.context_overflow,
            "turn_limit": args.turns,
            "control_repeat": None,
            "policy_step_limit": args.control_steps or args.turns * repeat,
            "pose_step_limit": target_steps,
            "trace_control": args.trace_control,
            "render_on_demand": args.render_on_demand,
            "osc_full_inertia": False,
            "settle_on_stall": True,
            "compact_feedback": True,
            "wide_base_origin": args.wide_base_origin,
            "motion_stall_steps": effective_stall_steps,
            "warmup_ticks": 10,
            "warmup_gripper": "open",
            "max_output_tokens": output_tokens,
            "reasoning": args.reasoning,
            "context_tokens": args.context_tokens,
            "episode_tokens": args.episode_tokens,
            "thinking_tokens": args.thinking_tokens,
            "context_images": args.context_images,
            "context_bytes": 2 * 1024 * 1024,
            "action_format": action_format,
            "image_size": [256, 256],
            "temperature": 0,
            "prompt": prompt or STABLE_POSE_INSTRUCTIONS,
            "libero_git": subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
            "packages": {name: metadata.version(name) for name in ("mujoco", "robosuite", "torch")},
        },
    )
    provenance = json.loads((args.output / "plan.json").read_text())
    results = []
    for case in cases:
        results.append(
            run_case(
                args.output,
                args.endpoint.rstrip("/"),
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
                pose_prompt=prompt,
                model_name=args.model,
                target_steps=target_steps,
                trace_control=args.trace_control,
                render_on_demand=args.render_on_demand,
                wide_base_origin=args.wide_base_origin,
            )
        )
        write(args.output / "report.json", results)
    return int(any(row["outcome"] == "infra_error" for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
