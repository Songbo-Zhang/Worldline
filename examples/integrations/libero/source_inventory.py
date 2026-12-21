"""Record LIBERO split and asset identities in the trusted simulator interpreter."""

import argparse
import json
import shutil
from pathlib import Path

from worldline.adapters.rua.libero_session import backend_identity, case_hash, task_identity
from worldline.run import write_json
from worldline.storage import file_sha256


def write_full_recipe(inventory_path, recipe_path):
    inventory_path = Path(inventory_path).resolve()
    recipe_path = Path(recipe_path).resolve()
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    local_inventory = recipe_path.parent / "inventory.json"
    if inventory_path != local_inventory:
        shutil.copyfile(inventory_path, local_inventory)
    inventory = json.loads(local_inventory.read_text())
    digest = file_sha256(local_inventory)
    revision = inventory["backend"]["libero_revision"]
    sources, tasks = [], []
    for state in inventory["states"]:
        suite, task, initial = state["case"]
        identifier = f"{suite}-{task:02d}-{initial:02d}"
        group = f"libero-state-{state['initial_state_sha256']}"
        definition = inventory["definitions"][f"{suite}/{task}"]
        sources.append(
            {
                "id": identifier,
                "kind": "official-task",
                "uri": "https://github.com/Lifelong-Robot-Learning/LIBERO",
                "revision": revision,
                "split": state["split"],
                "split_group": group,
                "scene_id": group,
                "episode_id": f"{suite}/{task}/{initial}",
                "evidence": {"inventory": {"path": "inventory.json", "sha256": digest}},
                "metadata": {
                    "case": state["case"],
                    "initial_state_sha256": state["initial_state_sha256"],
                    "bddl_sha256": definition["bddl_sha256"],
                },
            }
        )
        tasks.append((identifier, suite, task, initial))
    write_json(recipe_path.parent / "sources.json", {"schema_version": "worldline.sources/0.1", "sources": sources})
    lines = [
        'schema_version = "worldline.data_factory/0.1"',
        'id = "libero-all-suite-v1"',
        'domain = "rua"',
        'sources = "sources.json"',
        'output_dir = "datasets/libero-all-suite-v1"',
    ]
    limits = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 520}
    for identifier, suite, task, initial in tasks:
        lines.extend(
            [
                "",
                "[[task]]",
                f"id = {json.dumps(identifier)}",
                f"source = {json.dumps(identifier)}",
                'generator = "rua.libero"',
                f"seeds = [{64 + initial}]",
                "[task.parameters]",
                'inventory = "inventory.json"',
                "[task.initialization]",
                'mode = "physical-snapshot"',
                'description = "Pinned LIBERO indexed state, simulator seed 7 and ten open-gripper settle steps. Retry starts a fresh scene from the same state."',
                "[task.evaluation]",
                "timeout_sec = 14400",
                "max_turns = 80",
                f"max_actions = {limits[suite]}",
            ]
        )
    lines.extend(
        [
            "",
            "[[collector]]",
            'id = "teacher"',
            'harness = "rua-model"',
            'splits = ["train"]',
            "max_workers = 4",
            "max_infra_retries = 1",
            "[collector.model]",
            'reference = "served-open-vlm"',
            'base_url = "http://localhost:8000/v1"',
            "vision = true",
            'revision = "REPLACE_WITH_CHECKPOINT_REVISION"',
            "[collector.options]",
            'model_adapter = "base-pose-json"',
            "context_tokens = 98304",
            "episode_tokens = 65536",
            "max_output_tokens = 16384",
            "request_timeout_sec = 1800",
        ]
    )
    recipe_path.write_text("\n".join(lines) + "\n")
    return {"recipe": str(recipe_path), "sources": len(sources), "tasks": len(tasks)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--write-full-recipe", type=Path)
    args = parser.parse_args()
    splits = json.loads(args.split.read_text())
    definitions, entries = {}, []
    for split, cases in splits.items():
        for suite, task, initial in cases:
            key = f"{suite}/{task}"
            if key not in definitions:
                definitions[key] = task_identity(suite, task)
            digest = case_hash((suite, task, initial))
            entries.append(
                {
                    "case": [suite, task, initial],
                    "split": "test" if split == "evaluation" else split,
                    "initial_state_sha256": digest,
                }
            )
    write_json(
        args.output,
        {
            "schema_version": "worldline.libero_sources/1",
            "action_contract": "worldline.rua.pose-action/1",
            "backend": backend_identity(),
            "sim_seed": 7,
            "definitions": definitions,
            "states": entries,
        },
    )
    if args.write_full_recipe:
        print(json.dumps(write_full_recipe(args.output, args.write_full_recipe)))


if __name__ == "__main__":
    main()
