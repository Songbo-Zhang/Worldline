"""Verify LIBERO collection and replay with a local scripted reference policy."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

from worldline.datasets import export_dataset

HERE = Path(__file__).resolve().parent
SUITE = "libero_spatial"
MODEL = "libero-reference-fixture"


def run_script(script, args, log):
    with log.open("w") as stream:
        return subprocess.run(
            [sys.executable, str(HERE / script), *args], stdout=stream, stderr=subprocess.STDOUT, check=False
        ).returncode


def reference_verdict(rows, exit_code):
    success = rows[-1].get("success") if rows else None
    if type(success) is not bool or exit_code != int(not success):
        raise ValueError("reference process did not report a consistent terminal verifier verdict")
    return success


def collect_case(root, case, split_path, *, render_on_demand, legacy_pose):
    task, initial = case
    name = f"task-{task:03d}-init-{initial:03d}"
    run = root / name
    run.mkdir()
    reference_log = run / "reference.log"
    mode_flags = ["--legacy-pose"] if legacy_pose else []
    reference_exit = run_script(
        "reference_pick.py", ["--headless", "--case", str(task), str(initial), *mode_flags], reference_log
    )
    rows = [json.loads(line) for line in reference_log.read_text().splitlines() if line.startswith("{")]
    actions = [row["action"] for row in rows if "action" in row]
    if not actions:
        raise RuntimeError(f"{name}: reference policy did not produce any actions")
    try:
        expected_success = reference_verdict(rows, reference_exit)
    except ValueError as error:
        raise RuntimeError(f"{name}: {error}; see {reference_log}") from error
    remaining = iter(actions)

    class ReferenceHandler(BaseHTTPRequestHandler):
        def send_json(self, value):
            data = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/v1/models":
                self.send_json({"data": [{"id": MODEL}]})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            images = sum(part["type"] == "image_url" for part in body["messages"][-1]["content"])
            if body["model"] != MODEL or images != 2:
                self.send_error(400, "expected the fixture model and both LIBERO cameras")
                return
            action = next(remaining, None)
            if action is None:
                self.send_error(400, "fixture exhausted its scripted actions")
                return
            self.send_json({"choices": [{"message": {"content": json.dumps(action)}, "finish_reason": "stop"}]})

        def log_message(self, *_args):
            pass

    collection = run / "collection"
    with HTTPServer(("127.0.0.1", 0), ReferenceHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            code = run_script(
                "evaluate.py",
                [
                    "--endpoint",
                    f"http://127.0.0.1:{server.server_port}",
                    "--model",
                    MODEL,
                    "--output",
                    str(collection),
                    "--mode",
                    "pose",
                    "--trace-control",
                    "--turns",
                    str(len(actions)),
                    "--control-steps",
                    "220",
                    "--case",
                    SUITE,
                    str(task),
                    str(initial),
                    "--split",
                    "train",
                    "--split-manifest",
                    str(split_path),
                    *mode_flags,
                    *(["--render-on-demand"] if render_on_demand else []),
                ],
                run / "collection.log",
            )
        finally:
            server.shutdown()
            thread.join()

    episode = collection / "episodes" / SUITE / name
    result = json.loads((episode / "result.json").read_text())
    if code or result["invalid_actions"] or result["success"] != expected_success:
        raise RuntimeError(f"{name}: collected outcome differs from the reference execution")
    replay_log = run / "replay.log"
    replay_code = run_script("replay_control.py", [str(episode)], replay_log)
    if replay_code:
        raise RuntimeError(f"{name}: control replay diverged; see {replay_log}")
    return {"case": [SUITE, task, initial], "success": result["success"], "steps": result["policy_steps"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, type=int, action="append", required=True, metavar=("TASK", "INIT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--render-on-demand", action="store_true")
    parser.add_argument("--legacy-pose", action="store_true")
    args = parser.parse_args()
    cases = [tuple(case) for case in args.case]
    if args.workers < 1 or len(set(cases)) != len(cases) or any(min(case) < 0 for case in cases):
        parser.error("cases must be unique and nonnegative, and workers must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True)
    split_path = root / "fixture-split.json"
    split_path.write_text(json.dumps({"train": [[SUITE, *case] for case in cases], "evaluation": []}) + "\n")
    with ThreadPoolExecutor(max_workers=args.workers) as pool, (root / "cases.jsonl").open("w") as stream:
        futures = {
            pool.submit(
                collect_case,
                root,
                case,
                split_path,
                render_on_demand=args.render_on_demand,
                legacy_pose=args.legacy_pose,
            ): case
            for case in cases
        }

        results = []
        for future in as_completed(futures):
            try:
                row = future.result()
            except (OSError, RuntimeError, ValueError) as error:
                row = {"case": [SUITE, *futures[future]], "error": str(error)}
            results.append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
    if any("error" in result for result in results):
        return 1
    # The exported fixture proves the handoff. It must not enter a model's actual training corpus.
    manifest = export_dataset([root], root / "fixture-sft.jsonl", format="sft")
    successes = sum(result["success"] for result in results)
    summary = {"cases": len(results), "successes": successes, "replays": len(results), "sft_rows": manifest["records"]}
    (root / "summary.json").write_text(json.dumps(summary) + "\n")
    print(json.dumps(summary))
    return int(successes == 0 or manifest["records"] != successes)


if __name__ == "__main__":
    raise SystemExit(main())
