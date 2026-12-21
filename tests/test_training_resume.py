import json
import sys
import tempfile
import unittest
from pathlib import Path

from worldline.learning.launch import train


class TrainingResumeTest(unittest.TestCase):
    def test_external_trainer_resume_reuses_job_inputs_and_checks_exported_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "train.jsonl"
            dataset.write_text(
                json.dumps(
                    {
                        "id": "episode",
                        "task_id": "libero/task/0",
                        "messages": [
                            {"role": "user", "content": "image"},
                            {"role": "assistant", "reasoning_content": "reason", "content": "action"},
                        ],
                        "metadata": {"split": "train"},
                    }
                )
                + "\n"
            )
            trainer = root / "trainer.py"
            trainer.write_text(
                "import pathlib,sys\n"
                "root=pathlib.Path(sys.argv[1]); marker=root/'attempts'; n=int(marker.read_text()) if marker.exists() else 0\n"
                "marker.write_text(str(n+1))\n"
                "if n == 0: raise SystemExit(7)\n"
                "root.mkdir(parents=True,exist_ok=True); (root/'model.safetensors').write_bytes(b'updated')\n"
            )
            reload = root / "reload.py"
            reload.write_text(
                "import json,pathlib,sys\n"
                "model=pathlib.Path(sys.argv[1])/'model.safetensors'\n"
                "assert model.read_bytes()==b'updated'\n"
                "pathlib.Path(sys.argv[2]).write_text(json.dumps({'passed':True,'model_sha256':__import__('hashlib').sha256(model.read_bytes()).hexdigest()}))\n"
            )
            config = root / "trainer.toml"
            command = [sys.executable, str(trainer), "{checkpoint_dir}"]
            resume_command = [sys.executable, str(trainer), "{checkpoint_dir}"]
            reload_command = [sys.executable, str(reload), "{checkpoint_dir}", "{reload_report}"]
            config.write_text(
                'schema_version = "worldline.training/0.1"\n'
                "[trainer]\n"
                'backend = "command"\n'
                'train_file = "train.jsonl"\n'
                'output_dir = "checkpoint"\n'
                'jobs_dir = "jobs"\n'
                f"command = {json.dumps(command)}\n"
                f"resume_command = {json.dumps(resume_command)}\n"
                f"reload_command = {json.dumps(reload_command)}\n"
                "require_reload_check = true\n"
            )
            failed, manifest_path = train(config)
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["attempts"][0]["exit_code"], 7)
            completed, resumed_path = train(config, resume=manifest_path.parent)
            self.assertEqual(resumed_path, manifest_path)
            self.assertEqual(completed["status"], "completed")
            self.assertEqual(completed["resume_count"], 1)
            self.assertEqual([attempt["status"] for attempt in completed["attempts"]], ["failed", "completed"])
            self.assertTrue(completed["reload_check"]["tested"])
            self.assertEqual(
                completed["checkpoint"]["files"],
                {
                    "attempts": completed["checkpoint"]["files"]["attempts"],
                    "model.safetensors": completed["checkpoint"]["files"]["model.safetensors"],
                },
            )
            self.assertEqual(
                completed["checkpoint"]["files"]["model.safetensors"],
                completed["reload_check"]["result"]["model_sha256"],
            )
            same, _ = train(config, resume=manifest_path)
            self.assertEqual(same, completed)

    def test_reload_retry_reuses_exported_checkpoint_without_restarting_trainer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "train.jsonl"
            dataset.write_text(
                json.dumps(
                    {
                        "id": "episode",
                        "task_id": "task",
                        "messages": [{"role": "assistant", "content": "reason action"}],
                        "metadata": {"split": "train"},
                    }
                )
                + "\n"
            )
            trainer = root / "trainer.py"
            trainer.write_text(
                "import pathlib,sys\n"
                "root=pathlib.Path(sys.argv[1]); root.mkdir(parents=True,exist_ok=True)\n"
                "marker=root/'trainer-count'; marker.write_text(str(int(marker.read_text())+1) if marker.exists() else '1')\n"
                "(root/'model.safetensors').write_bytes(b'checkpoint')\n"
            )
            reload_script = root / "reload.py"
            reload_script.write_text(
                "import json,pathlib,sys\n"
                "root=pathlib.Path(sys.argv[1]); report=pathlib.Path(sys.argv[2]); marker=report.parent/'reload-count'\n"
                "n=int(marker.read_text())+1 if marker.exists() else 1; marker.write_text(str(n))\n"
                "report.write_text(json.dumps({'passed':n>1,'loaded':(root/'model.safetensors').exists()}))\n"
            )
            config = root / "trainer.toml"
            command = [sys.executable, str(trainer), "{checkpoint_dir}"]
            reload_command = [sys.executable, str(reload_script), "{checkpoint_dir}", "{reload_report}"]
            config.write_text(
                'schema_version = "worldline.training/0.1"\n[trainer]\nbackend = "command"\n'
                'train_file = "train.jsonl"\noutput_dir = "checkpoint"\njobs_dir = "jobs"\n'
                f"command = {json.dumps(command)}\nreload_command = {json.dumps(reload_command)}\n"
                "require_reload_check = true\n"
            )
            failed, manifest_path = train(config)
            self.assertEqual(failed["status"], "failed")
            checkpoint_sha = failed["checkpoint"]["sha256"]
            completed, _ = train(config, resume=manifest_path)
            self.assertEqual(completed["status"], "completed")
            self.assertEqual(completed["checkpoint"]["sha256"], checkpoint_sha)
            self.assertEqual((root / "checkpoint/trainer-count").read_text(), "1")
            self.assertEqual((root / "jobs" / completed["id"] / "reload-count").read_text(), "2")
            self.assertTrue(completed["attempts"][1]["reload_only"])

    def test_resume_rejects_changed_dataset_hash_before_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "train.jsonl"
            dataset.write_text(
                json.dumps(
                    {
                        "id": "episode",
                        "task_id": "task",
                        "messages": [{"role": "assistant", "content": "action"}],
                        "metadata": {"split": "train"},
                    }
                )
                + "\n"
            )
            trainer = root / "trainer.py"
            trainer.write_text(
                "from pathlib import Path; import sys; root=Path(sys.argv[1]); root.mkdir(parents=True,exist_ok=True); (root/'model.safetensors').write_bytes(b'model')\n"
            )
            config = root / "trainer.toml"
            command = [sys.executable, str(trainer), "{checkpoint_dir}"]
            config.write_text(
                'schema_version = "worldline.training/0.1"\n[trainer]\nbackend = "command"\n'
                'train_file = "train.jsonl"\noutput_dir = "checkpoint"\njobs_dir = "jobs"\n'
                f"command = {json.dumps(command)}\nresume_command = {json.dumps(command)}\n"
            )
            failed, manifest = train(config)
            self.assertEqual(failed["status"], "completed")
            dataset.write_text(dataset.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "input package changed"):
                train(config, resume=root / "jobs" / failed["id"])
