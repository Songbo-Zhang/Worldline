import tempfile
import unittest
from pathlib import Path

from worldline.learning.verl_data import training_rows


def inventory_rows():
    return {
        "schema_version": "worldline.libero_sources/1",
        "backend": {"libero_revision": "a" * 40},
        "states": [
            {"case": ["libero_spatial", 0, 1], "split": "train", "initial_state_sha256": "b" * 64},
            {"case": ["libero_spatial", 0, 2], "split": "test", "initial_state_sha256": "c" * 64},
        ],
    }


class LiberoVERLDataTest(unittest.TestCase):
    def write_task(self, root, task_id, case, split, digest):
        path = root / task_id
        path.mkdir()
        (path / "instruction.md").write_text("pick up the object and place it")
        (path / "worldline.toml").write_text(
            '"task" = {"id"="' + task_id + '","split"="' + split + '","seed"=64}\n'
            '"environment" = {"source" = {"case"='
            + repr(case).replace("'", '"')
            + ',"initial_state_sha256"="'
            + digest
            + '","backend"={"libero_revision"="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}}\n'
            + '"metadata"={"source"={"evidence"={"inventory"={"sha256"="dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"}}}}\n'
        )
        return path

    def test_only_declared_train_cases_become_verl_agent_loop_prompts(self):
        inventory = inventory_rows()
        split = {"train": [inventory["states"][0]["case"]], "evaluation": [inventory["states"][1]["case"]]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            task = self.write_task(root, "spatial-0-1", ["libero_spatial", 0, 1], "train", "b" * 64)
            rows, tasks = training_rows(inventory, split, [task], inventory_sha256="d" * 64)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["agent_name"], "worldline_libero")
        self.assertEqual(rows[0]["extra_info"]["case"], ["libero_spatial", 0, 1])
        self.assertEqual(rows[0]["extra_info"]["initial_state_sha256"], "b" * 64)
        self.assertEqual(tasks, {"libero_spatial-00-01": str(task)})

    def test_rejects_evaluation_or_mismatched_task_package(self):
        inventory = inventory_rows()
        split = {"train": [inventory["states"][0]["case"]], "evaluation": [inventory["states"][1]["case"]]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            heldout = self.write_task(root, "spatial-0-2", ["libero_spatial", 0, 2], "test", "c" * 64)
            with self.assertRaises(ValueError):
                training_rows(inventory, split, [heldout], inventory_sha256="d" * 64)
            mismatch = self.write_task(root, "spatial-0-1", ["libero_spatial", 0, 1], "train", "c" * 64)
            with self.assertRaises(ValueError):
                training_rows(inventory, split, [mismatch], inventory_sha256="d" * 64)


if __name__ == "__main__":
    unittest.main()
