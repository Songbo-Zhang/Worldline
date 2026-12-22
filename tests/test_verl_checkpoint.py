import importlib.util
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(
    importlib.util.find_spec("omegaconf") and importlib.util.find_spec("pyarrow"),
    "install the pinned verl integration environment",
)
class VerlCheckpointTest(unittest.TestCase):
    def test_tracker_without_optimizer_shard_cannot_resume(self):
        from examples.integrations.libero.verl_run import _checkpoint

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            self.assertIsNone(_checkpoint(output, 1))
            (output / "latest_checkpointed_iteration.txt").write_text("2\n")
            checkpoint = output / "global_step_2"
            actor = checkpoint / "actor"
            actor.mkdir(parents=True)
            (checkpoint / "data.pt").write_bytes(b"loader state")
            (actor / "model_world_size_1_rank_0.pt").write_bytes(b"weights")
            (actor / "extra_state_world_size_1_rank_0.pt").write_bytes(b"rng state")
            with self.assertRaisesRegex(ValueError, "incomplete verl checkpoint"):
                _checkpoint(output, 1)
            (actor / "optim_world_size_1_rank_0.pt").write_bytes(b"optimizer state")
            result = _checkpoint(output, 1)
            self.assertEqual(result["step"], 2)
            self.assertEqual(len(result["files"]), 4)
