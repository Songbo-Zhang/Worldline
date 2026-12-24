"""Resume a full paired LIBERO evaluation with independent GPU replicas."""

import argparse
import fcntl
import json
import signal
import threading
import time
from contextlib import contextmanager
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from worldline.adapters.rua.model import get_rua_agent_adapter
from worldline.run import write_json
from worldline.storage import file_sha256 as file_hash

if __package__:
    from .eval_process import backend_env, run_child, serving
else:
    from eval_process import backend_env, run_child, serving


def summarize(rows, wall_seconds):
    valid = [row for row in rows if row["valid"]]
    return {
        "cases": len(rows),
        "scored": len(valid),
        "successes": sum(row["reward"] for row in valid),
        "success_rate": sum(row["reward"] for row in valid) / len(valid) if valid else None,
        "mean_control_steps": sum(row["native_steps"] for row in valid) / len(valid) if valid else None,
        "mean_generated_tokens": sum(row.get("tokens", 0) for row in valid) / len(valid) if valid else None,
        "scored_generated_tokens": sum(row.get("tokens", 0) for row in valid),
        "terminations": dict(Counter(row["termination"] for row in rows)),
        "invalid_actions": sum(row["termination"] == "invalid_action" for row in rows),
        "truncated_actions": sum(row["termination"] == "truncated" for row in rows),
        "wall_seconds": wall_seconds,
        "scored_episodes_per_hour": len(valid) * 3600 / wall_seconds if wall_seconds else None,
        "scored_generated_tokens_per_second": sum(row.get("tokens", 0) for row in valid) / wall_seconds
        if wall_seconds
        else None,
    }


@contextmanager
def record_timing(path, *, prior_results=False):
    prior = 0.0
    complete = not prior_results
    if path.exists():
        record = json.loads(path.read_text())
        prior = record["wall_seconds"]
        complete = record.get("complete", True)
    started = time.monotonic()
    elapsed = 0.0

    def progress(current):
        nonlocal elapsed
        elapsed = current
        write_json(path, {"wall_seconds": prior + elapsed, "complete": complete})

    try:
        progress(0.0)
        yield progress
    finally:
        progress(max(elapsed, time.monotonic() - started))


def reuse_summary(rows, *, retry_unscorable):
    return not retry_unscorable or all(row["valid"] for row in rows)


def pair(rows, expected):
    indexed = [{tuple(r["case"]): r for r in policy} for policy in rows]
    if any(set(xs) != expected or len(xs) != len(source) for xs, source in zip(indexed, rows)):
        raise ValueError("evaluation has missing, repeated or unexpected held-out cases")
    paired = []
    for case in sorted(expected):
        a, b = (xs[case] for xs in indexed)
        if a["seed"] != b["seed"] or a["init_sha256"] != b["init_sha256"]:
            raise ValueError(f"paired evaluation identity mismatch: {case}")
        paired.append({"case": case, "init_sha256": a["init_sha256"], "seed": a["seed"], "epoch1": a, "updated": b})
    return paired


def run(cfg, root, gpus, base, updated, cancelled, *, retry_unscorable=False, selected=None):
    paths = [base.resolve(), updated.resolve()]
    shas = [file_hash(p / "model.safetensors") for p in paths]
    reports = [path for name in ("grpo_update.json", "visual_sft.json") if (path := paths[1] / name).is_file()]
    if len(reports) != 1:
        raise ValueError("expected exactly one GRPO or visual SFT checkpoint report")
    report_path = reports[0]
    parent = json.loads(report_path.read_text())
    adapter = get_rua_agent_adapter(cfg.get("model_adapter", "qwen3-thinking"))
    if parent.get("model_adapter", adapter.name) != adapter.name:
        raise ValueError("checkpoint report uses a different RUA model adapter")
    if shas != [cfg["base_sha256"], parent["export_sha256"]] or parent["base_sha256"] != shas[0]:
        raise ValueError("evaluation checkpoint lineage mismatch")
    if report_path.name == "visual_sft.json":
        for checkpoint, assets in zip(paths, (parent["assets"], parent["exported_assets"]), strict=True):
            if any(file_hash(checkpoint / name) != digest for name, digest in assets.items()):
                raise ValueError("paired evaluation model or processor configuration changed")
    manifest = cfg["split_manifest"]
    fixed = {tuple(case) for case in manifest["evaluation"]}
    if len(fixed) != 100 or len(manifest["evaluation"]) != 100 or any(case[0] != "libero_spatial" for case in fixed):
        raise ValueError("the formal Spatial comparison requires the fixed 100 held-out cases")
    cases = sorted([list(case) for case in fixed] if selected is None else selected)
    if (
        len(cases) < len(gpus)
        or not {tuple(case) for case in cases} <= fixed
        or len(set(map(tuple, cases))) != len(cases)
    ):
        raise ValueError("selected evaluation cases must be unique held-out cases and cover all replicas")
    split_path = root / "split.json"
    parts = [cases[i :: len(gpus)] for i in range(len(gpus))]
    expected = {tuple(x) for x in cases}
    frozen = {
        "split": manifest,
        "parts": parts,
        "policy_sha256": shas,
        "global_step": parent.get("global_step", parent["optimizer_steps"]),
        "update_report_sha256": file_hash(report_path),
        "model_adapter": adapter.name,
        "model_adapter_version": adapter.version,
        "control_steps": 220,
        "workers_per_replica": cfg["workers"],
        "seed": 64,
        "temperature": adapter.request_options(seed=64, budget=1, training=False)["temperature"],
        "top_p": adapter.request_options(seed=64, budget=1, training=False)["top_p"],
        "turns": cfg["turns"],
        "turn_tokens": cfg["turn_tokens"],
        "episode_tokens": cfg["episode_tokens"],
        "context": cfg["context"],
    }
    plan = root / "plan.json"
    if plan.exists() and json.loads(plan.read_text()) != frozen:
        raise ValueError("paired evaluation plan changed")
    write_json(plan, frozen)
    write_json(split_path, manifest)
    lock = threading.Lock()
    live = {}
    evidence = {}

    def status(key, state):
        with lock:
            live[key] = state
            write_json(root / "status.json", {"phase": "evaluation", "shards": live})

    def evaluate(rank, gpu):
        all_rows, durations = {}, {}
        # Alternate the order to overlap both policies on the node.
        for index in [rank % 2, 1 - rank % 2]:
            if cancelled.is_set():
                raise InterruptedError("evaluation cancelled")
            name = ("epoch1", "updated")[index]
            key = f"{name}-{rank:02d}"
            directory = root / key
            directory.mkdir(exist_ok=True)
            xdg = directory / "xdg"
            xdg.mkdir(mode=0o700, exist_ok=True)
            selection = directory / "cases.json"
            write_json(selection, parts[rank])
            out = directory / "rollouts"
            timing = directory / "timing.json"
            cached = (
                timing.exists()
                and (out / "summary.json").exists()
                and reuse_summary(json.loads((out / "summary.json").read_text()), retry_unscorable=retry_unscorable)
            )
            if not cached:
                status(key, "starting")
                with serving(
                    cfg, paths[index], directory / "serving.log", cfg["context"], gpu, cancelled=cancelled
                ) as endpoint:
                    status(key, "rollout")
                    env = backend_env({**cfg["sim_env"], "XDG_RUNTIME_DIR": str(xdg)})
                    command = [
                        cfg["sim_python"],
                        str(Path(__file__).with_name("eval_rollout.py")),
                        "--model-adapter",
                        adapter.name,
                        "--endpoint",
                        endpoint,
                        "--model",
                        "policy",
                        "--policy-sha256",
                        shas[index],
                        "--split-manifest",
                        str(split_path),
                        "--split",
                        "evaluation",
                        "--cases",
                        str(selection),
                        "--output",
                        str(out),
                        "--workers",
                        str(cfg["workers"]),
                        "--turns",
                        str(cfg["turns"]),
                        "--turn-tokens",
                        str(cfg["turn_tokens"]),
                        "--episode-tokens",
                        str(cfg["episode_tokens"]),
                        "--context",
                        str(cfg["context"]),
                        "--seed",
                        "64",
                        "--resume",
                    ]
                    if retry_unscorable:
                        command.append("--retry-unscorable")
                    with record_timing(timing, prior_results=any(out.glob("*/*/sample-*/result.json"))) as add_time:
                        code = run_child(
                            command,
                            directory / "rollout.log",
                            env,
                            timeout=cfg.get("shard_timeout", 86400),
                            cancelled=cancelled,
                            progress=add_time,
                        )
                    if code not in (0, 2):
                        raise RuntimeError(f"{key} exited with status {code}")
            recorded = json.loads(timing.read_text())
            durations[name] = recorded["wall_seconds"] if recorded.get("complete", True) else None
            rows = json.loads((out / "summary.json").read_text())
            shard_plan = json.loads((out / "plan.json").read_text())
            expected_plan = {
                "model_adapter": adapter.name,
                "split": "evaluation",
                "split_manifest": manifest,
                "policy_sha256": shas[index],
                "seed": frozen["seed"],
                "cases": parts[rank],
                **{key: frozen[key] for key in ("turns", "turn_tokens", "episode_tokens", "context")},
            }
            if any(shard_plan.get(field) != value for field, value in expected_plan.items()):
                raise ValueError(f"rollout plan changed or uses a different model adapter for {key}")
            if {tuple(row["case"]) for row in rows} != set(map(tuple, parts[rank])) or any(
                row["policy_sha256"] != shas[index]
                or row["split"] != "evaluation"
                or row["model_adapter"] != adapter.name
                or row["seed"] != frozen["seed"]
                for row in rows
            ):
                raise ValueError(f"incorrect policy, model adapter, case or seed for {key}")
            initial_hashes = {tuple(case): digest for case, digest in shard_plan["init_hashes"]}
            results = {}
            for row in rows:
                suite, task, initial = case = tuple(row["case"])
                path = out / suite / f"task-{task:03d}-init-{initial:03d}" / "sample-0" / "result.json"
                if row["init_sha256"] != initial_hashes[case] or json.loads(path.read_text()) != row:
                    raise ValueError(f"rollout evidence differs from shard summary: {path}")
                results[str(path.relative_to(root))] = file_hash(path)
            serving_proof = directory / "serving.loaded.json"
            if serving_proof.is_file():
                loaded = json.loads(serving_proof.read_text())
                if not loaded["ready"] or Path(loaded["checkpoint"]).resolve() != paths[index]:
                    raise ValueError(f"checkpoint reload evidence differs for {key}")
            with lock:
                evidence[key] = {
                    "plan_sha256": file_hash(out / "plan.json"),
                    "results_sha256": file_hash(out / "summary.json"),
                    "timing_sha256": file_hash(timing),
                    "reload_sha256": file_hash(serving_proof) if serving_proof.is_file() else None,
                    "episode_results": results,
                }
            all_rows[name] = rows
            status(key, "completed")
        return all_rows, durations

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        jobs = [pool.submit(evaluate, rank, gpu) for rank, gpu in enumerate(gpus)]
        try:
            shards = [job.result() for job in as_completed(jobs)]
        except BaseException:
            cancelled.set()
            raise
    names = ("epoch1", "updated")
    rows = [[row for items, _ in shards for row in items[name]] for name in names]
    pairs = pair(rows, expected)
    metrics = {}
    for name, data in zip(names, rows):
        times = [duration[name] for _, duration in shards]
        metrics[name] = summarize(data, sum(times) if None not in times else None)
    report = {
        "plan": frozen,
        "evidence": evidence,
        "throughput_basis": "scored episodes and generated tokens divided by summed replica rollout wall time",
        "metrics": metrics,
        "paired_scored": sum(item["epoch1"]["valid"] and item["updated"]["valid"] for item in pairs),
        "paired_transitions": dict(
            Counter(
                f"{item['epoch1']['reward']}->{item['updated']['reward']}"
                for item in pairs
                if item["epoch1"]["valid"] and item["updated"]["valid"]
            )
        ),
        "pairs": pairs,
    }
    write_json(root / "report.json", report)
    complete = report["paired_scored"] == len(expected)
    write_json(
        root / "status.json",
        {"phase": "completed" if complete else "unscorable", "paired_scored": report["paired_scored"]},
    )
    return 0 if complete else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("updated", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--retry-unscorable", action="store_true", help="Retry only missing or unscorable episodes")
    parser.add_argument("--cases", type=Path, help="Optional held-out subset for a smoke run")
    args = parser.parse_args()
    if min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU indices must be unique and nonnegative")
    cfg = json.loads(args.recipe.read_text())
    evaluation = cfg.get("evaluation", {})
    cfg.update({**dict(turns=220, turn_tokens=64000, episode_tokens=256000, context=260096, workers=4), **evaluation})
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cancelled = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: cancelled.set())
    with (root / "owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return run(
                cfg,
                root,
                args.gpus,
                Path(cfg["base_model"]),
                args.updated,
                cancelled,
                retry_unscorable=args.retry_unscorable,
                selected=json.loads(args.cases.read_text()) if args.cases else None,
            )
        except Exception as error:
            write_json(root / "status.json", {"phase": "failed", "error": str(error)})
            raise


if __name__ == "__main__":
    raise SystemExit(main())
