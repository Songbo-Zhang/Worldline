import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class LiberoPairedEvalTest(unittest.TestCase):
    def test_terminal_policy_failure_is_reused_and_infra_error_is_retried(self):
        rollout = importlib.import_module("examples.integrations.libero.eval_rollout")
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = SimpleNamespace(output=root, infra_retries=1, policy_sha256="policy", split="evaluation", seed=100)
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
                    "split": "evaluation",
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
        rollout = importlib.import_module("examples.integrations.libero.eval_rollout")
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
