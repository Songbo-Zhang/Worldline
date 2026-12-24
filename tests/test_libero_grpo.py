import importlib
import json
import math
import os
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch


class LiberoGrpoTest(unittest.TestCase):
    def test_rollout_keeps_exact_sampled_tokens(self):
        rollout = importlib.import_module("examples.integrations.libero.grpo_rollout")
        reply = {
            "prompt_token_ids": [10, 11],
            "choices": [
                {
                    "token_ids": [20, 21],
                    "logprobs": {
                        "content": [
                            {"token": "token_id:20", "logprob": -0.2},
                            {"token": "token_id:21", "logprob": -0.1},
                        ]
                    },
                }
            ],
        }
        self.assertEqual(rollout.sampled_tokens(reply), ([10, 11], [20, 21], [-0.2, -0.1]))
        reply["choices"][0]["logprobs"]["content"][0]["token"] = "token_id:21"
        with self.assertRaisesRegex(ValueError, "aligned"):
            rollout.sampled_tokens(reply)

    def test_advantages_only_use_valid_same_case_groups(self):
        update = importlib.import_module("examples.integrations.libero.grpo_update")
        groups = [(["libero_spatial", 0, 1], i, reward) for i, reward in enumerate((0, None, 1, 1))] + [
            (["libero_spatial", 0, 2], i, 0) for i in range(4)
        ]
        advantages = update.group_advantages(groups, 3)
        self.assertEqual(set(advantages), {(("libero_spatial", 0, 1), i) for i in (0, 2, 3)})
        self.assertTrue(math.isclose(sum(advantages.values()), 0, abs_tol=1e-9))
        self.assertLess(advantages[("libero_spatial", 0, 1), 0], 0)
        self.assertGreater(advantages[("libero_spatial", 0, 1), 2], 0)

    def test_resume_lineage_rejects_wrong_parent(self):
        run = importlib.import_module("examples.integrations.libero.grpo_run")
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            step = root / "step-000002"
            step.mkdir()
            state = {"global_step": 2, "policy_sha256": "before", "export_sha256": "after"}
            (step / "grpo_update.json").write_text(json.dumps(state))
            (step / "training_state.pt").touch()
            self.assertEqual(run.published_step(step, 2, "before"), "after")
            with self.assertRaisesRegex(ValueError, "lineage"):
                run.published_step(step, 2, "other")

    def test_optimizer_counters_must_follow_the_parent(self):
        update = importlib.import_module("examples.integrations.libero.grpo_update")
        optimizer = {"state": {1: {"step": 3}}}
        self.assertEqual(update.optimizer_step(optimizer, 3), 3)
        with self.assertRaisesRegex(ValueError, "optimizer"):
            update.optimizer_step(optimizer, 2)

    def test_continuous_run_resumes_from_published_policy(self):
        run = importlib.import_module("examples.integrations.libero.grpo_run")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            base.mkdir()
            weights = base / "model.safetensors"
            weights.write_bytes(b"epoch 1")
            first = run.file_hash(weights)
            cfg = {
                "base_model": str(base),
                "base_sha256": first,
                "steps": 3,
                "split_manifest": {"train": [["libero_spatial", 1, 0]], "evaluation": [["libero_spatial", 1, 1]]},
                "learner_python": "learner",
                "learner_env": {},
                "learner_gpu": 0,
                "minimum_valid": 3,
                "rank": 8,
                "learning_rate": 0.0001,
                "clip": 0.2,
            }
            calls = []

            def update(command, _log, _env, **_options):
                parent = Path(command[command.index("--model") + 1])
                dest = Path(command[command.index("--output") + 1])
                calls.append(parent.name)
                number = int(dest.name.split("-")[1])
                self.assertEqual("--base-model" in command, number > 1)
                dest.mkdir()
                model = dest / weights.name
                model.write_bytes(f"policy {number}".encode())
                run.write_json(
                    dest / "grpo_update.json",
                    {
                        "global_step": number,
                        "policy_sha256": run.file_hash(parent / weights.name),
                        "export_sha256": run.file_hash(model),
                    },
                )
                (dest / "training_state.pt").touch()
                return 0

            out = root / "run"
            out.mkdir()
            wave = root / "rollouts"
            wave.mkdir()
            (wave / "summary.json").write_text("[]")
            with patch.object(run, "collect", return_value=[wave]) as collect:
                with patch.object(run, "run_child", side_effect=update):
                    run.run(cfg, "same-recipe", out, 1)
                    self.assertEqual(json.loads((out / "status.json").read_text())["phase"], "checkpoint_exit")
                    run.run(cfg, "same-recipe", out, None)
                    run.run(cfg, "same-recipe", out, None)
            self.assertEqual(calls, ["base", "step-000001", "step-000002"])
            self.assertEqual([call.args[1] for call in collect.call_args_list], [1, 2, 3])
            self.assertEqual(json.loads((out / "status.json").read_text())["completed"], 3)

    def test_sampler_replicas_assign_distinct_waves_and_close_before_learning(self):
        run = importlib.import_module("examples.integrations.libero.grpo_run")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = {"train": [["libero_spatial", task, 0] for task in range(5)], "evaluation": []}
            cfg = {"rollout_gpus": [0, 5, 6, 7], "cases_per_wave": 1, "context": 1024, "samples": 3, "minimum_valid": 3}
            rendezvous = threading.Barrier(4, timeout=5)
            active = set()
            assigned = {}

            @contextmanager
            def serving(_cfg, _policy, _log, _context, gpu, **_options):
                active.add(gpu)
                try:
                    yield gpu
                finally:
                    active.remove(gpu)

            def wave(_cfg, _step, index, cases, _policy, _sha, directory, gpu, **_options):
                rendezvous.wait()
                assigned[index] = gpu
                output = directory / f"wave-{index:03d}"
                for sample, reward in enumerate((0, 1, 1)):
                    episode = output / f"sample-{sample}"
                    episode.mkdir(parents=True)
                    run.write_json(episode / "result.json", {"termination": "done", "reward": reward})
                return output

            def load(paths, _sha):
                return {
                    (tuple(manifest["train"][index]), sample): (path / f"sample-{sample}", reward)
                    for index, path in enumerate(paths)
                    for sample, reward in enumerate((0, 1, 1))
                }

            with (
                patch.object(run, "serving", serving),
                patch.object(run, "collect_wave", wave),
                patch.object(run, "load_episodes", load),
            ):
                ready = run.collect(cfg, 1, root / "base", "policy", root, manifest, lambda *args, **kwargs: None)
            self.assertEqual(len(ready), 4)
            self.assertEqual(assigned, {0: 0, 1: 5, 2: 6, 3: 7})
            self.assertFalse(active)

    def test_terminal_policy_failure_is_reused_and_infra_error_is_retried(self):
        rollout = importlib.import_module("examples.integrations.libero.grpo_rollout")
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = SimpleNamespace(output=root, infra_retries=1, policy_sha256="policy", split="train", seed=100)
            case = ("libero_spatial", 1, 1)
            folder = rollout.episode_path(root, case, 0)
            calls = []

            def episode(*_):
                calls.append(1)
                folder.mkdir(parents=True)
                row = {
                    "case": case,
                    "sample": 0,
                    "init_sha256": "state",
                    "policy_sha256": "policy",
                    "split": "train",
                    "seed": 100,
                    "valid": len(calls) == 2,
                    "reward": 0 if len(calls) == 2 else None,
                }
                rollout.write_json(folder / "result.json", row)
                return row

            with patch.object(rollout, "episode", side_effect=episode):
                self.assertEqual(rollout.recover_episode(cfg, case, "state", 0)["reward"], 0)
                self.assertEqual(rollout.recover_episode(cfg, case, "state", 0)["reward"], 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(list(folder.parent.glob("sample-0.attempt-*"))), 1)

    def test_child_timeout_reaps_launched_process(self):
        run = importlib.import_module("examples.integrations.libero.eval_process")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "child.log"
            with self.assertRaisesRegex(TimeoutError, "wall deadline"):
                run.run_child(
                    [sys.executable, "-u", "-c", "import os,time; print(os.getpid()); time.sleep(60)"],
                    path,
                    os.environ,
                    timeout=1,
                )
            with self.assertRaises(ProcessLookupError):
                os.kill(int(path.read_text()), 0)

    def test_paired_report_separates_unscorable_and_success(self):
        evaluation = importlib.import_module("examples.integrations.libero.grpo_eval")
        case = ("libero_spatial", 2, 1)
        zero = {
            "case": case,
            "valid": True,
            "reward": 0,
            "termination": "budget",
            "seed": 64,
            "init_sha256": "state",
            "native_steps": 220,
            "tokens": 100,
        }
        infra = {**zero, "valid": False, "reward": None, "termination": "infra_error"}
        summary = evaluation.summarize([zero, infra], 2)
        self.assertEqual((summary["scored"], summary["success_rate"], summary["mean_control_steps"]), (1, 0, 220))
        self.assertEqual(evaluation.pair([[zero], [infra]], {case})[0]["updated"]["reward"], None)
        with self.assertRaisesRegex(ValueError, "identity"):
            evaluation.pair([[zero], [{**infra, "seed": 65}]], {case})

    def test_resume_uses_cumulative_rollout_wall_time(self):
        evaluation = importlib.import_module("examples.integrations.libero.grpo_eval")
        with tempfile.TemporaryDirectory() as temp:
            timing = Path(temp) / "timing.json"
            with evaluation.record_timing(timing) as progress:
                progress(120)
            with evaluation.record_timing(timing) as progress:
                progress(30)
            self.assertEqual(json.loads(timing.read_text())["wall_seconds"], 150)
            with self.assertRaises(InterruptedError), evaluation.record_timing(timing) as progress:
                progress(15)
                raise InterruptedError()
            self.assertEqual(json.loads(timing.read_text())["wall_seconds"], 165)

    def test_unscorable_shard_can_be_retried_explicitly(self):
        evaluation = importlib.import_module("examples.integrations.libero.grpo_eval")
        rows = [{"valid": True}, {"valid": False}]
        self.assertTrue(evaluation.reuse_summary(rows, retry_unscorable=False))
        self.assertFalse(evaluation.reuse_summary(rows, retry_unscorable=True))
        self.assertTrue(evaluation.reuse_summary(rows[:1], retry_unscorable=True))

    def test_exhausted_episode_retry_preserves_old_result(self):
        rollout = importlib.import_module("examples.integrations.libero.grpo_rollout")
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temp:
            case = ("libero_spatial", 1, 1)
            args = SimpleNamespace(
                output=Path(temp),
                infra_retries=0,
                policy_sha256="p",
                split="evaluation",
                seed=64,
                retry_unscorable=False,
            )
            folder = rollout.episode_path(args.output, case, 0)
            row = {
                "case": case,
                "sample": 0,
                "init_sha256": "s",
                "policy_sha256": "p",
                "split": "evaluation",
                "seed": 64,
                "valid": False,
                "reward": None,
            }
            rollout.write_json(folder / "result.json", row)

            def episode(*_):
                valid = {**row, "valid": True, "reward": 0}
                rollout.write_json(folder / "result.json", valid)
                return valid

            with patch.object(rollout, "episode", side_effect=episode) as retry:
                self.assertFalse(rollout.recover_episode(args, case, "s", 0)["valid"])
                args.retry_unscorable = True
                self.assertEqual(rollout.recover_episode(args, case, "s", 0)["reward"], 0)
                self.assertEqual(rollout.recover_episode(args, case, "s", 0)["reward"], 0)
                retry.assert_called_once()
            (archived,) = folder.parent.glob("sample-0.attempt-*/result.json")
            self.assertIsNone(json.loads(archived.read_text())["reward"])

    def test_learner_ignores_retained_attempts(self):
        update = importlib.import_module("examples.integrations.libero.grpo_update")
        rollout = importlib.import_module("examples.integrations.libero.grpo_rollout")
        with tempfile.TemporaryDirectory() as temp:
            wave = Path(temp)
            case = ["libero_spatial", 1, 1]
            held = ["libero_spatial", 1, 2]
            rollout.write_json(
                wave / "plan.json",
                {
                    "split": "train",
                    "policy_sha256": "policy",
                    "split_manifest": {"train": [case], "evaluation": [held]},
                    "init_hashes": [[case, "train"], [held, "held"]],
                },
            )
            path = rollout.episode_path(wave, case, 0)
            row = {
                "case": case,
                "sample": 0,
                "policy_sha256": "policy",
                "init_sha256": "train",
                "split": "train",
                "valid": True,
                "reward": 0,
            }
            rollout.write_json(path / "result.json", row)
            rollout.write_json(
                path.with_name("sample-0.attempt-123") / "result.json",
                {
                    **row,
                    "valid": False,
                    "reward": None,
                },
            )
            self.assertEqual(update.load_episodes([wave], "policy"), {(tuple(case), 0): (path, 0)})
