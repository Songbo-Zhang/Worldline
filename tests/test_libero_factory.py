import copy
import json
import unittest
from pathlib import Path

from worldline.domains.rua.libero_data import validate_inventory

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/data-factory/libero/inventory.json"


class LiberoFactoryTest(unittest.TestCase):
    def setUp(self):
        self.inventory = json.loads(EXAMPLE.read_text())

    def test_fixed_split_checks_indices_and_content(self):
        cases = validate_inventory(self.inventory)
        self.assertGreater(len(cases), 6000)
        self.assertEqual(
            {case[0] for case in cases},
            {"libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"},
        )
        first, last = self.inventory["states"][0], self.inventory["states"][-1]
        for change, reason in (
            ({"case": first["case"]}, "duplicate"),
            ({"initial_state_sha256": first["initial_state_sha256"]}, "overlap"),
            ({"case": ["libero_spatial", 0, 50]}, "out of range"),
            ({"case": ["libero_spatial", 10, 0]}, "unknown task"),
        ):
            with self.subTest(change=change):
                saved = copy.deepcopy(last)
                last.update(change)
                with self.assertRaisesRegex(ValueError, reason):
                    validate_inventory(self.inventory)
                last.update(saved)

    def test_factory_build_checks_bddl_binding_and_keeps_test_task_out_of_collection_plan(self):
        import shutil
        import tempfile

        from worldline.data_factory.pipeline import build_tasks
        from worldline.data_factory.recipe import load_recipe

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("inventory.json", "sources.json", "recipe.toml"):
                shutil.copy(EXAMPLE.with_name(name), root)
            from hashlib import sha256

            sources_path = root / "sources.json"
            sources = json.loads(sources_path.read_text())
            inventory_sha256 = sha256((root / "inventory.json").read_bytes()).hexdigest()
            for source in sources["sources"]:
                source["evidence"]["inventory"]["sha256"] = inventory_sha256
            sources_path.write_text(json.dumps(sources))
            recipe = root / "recipe.toml"
            recipe.write_text(recipe.read_text().replace("../../../datasets/libero-spatial-sft-smoke", "output"))
            plan = load_recipe(recipe).plan
            self.assertEqual(plan["collectors"][0]["splits"], ["train"])
            bundle = build_tasks(recipe)
            self.assertEqual([task["split"] for task in bundle["tasks"]], ["train", "train", "test"])
            sources = root / "sources.json"
            data = json.loads(sources.read_text())
            data["sources"][0]["metadata"]["bddl_sha256"] = "0" * 64
            sources.write_text(json.dumps(data))
            recipe.write_text(recipe.read_text().replace('output_dir = "output"', 'output_dir = "mismatch"'))
            with self.assertRaisesRegex(ValueError, "task definition hash"):
                build_tasks(recipe)
