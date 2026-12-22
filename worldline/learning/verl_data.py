"""Source-bound train prompts for the optional verl AgentLoop integration."""

from __future__ import annotations

import tomllib
from pathlib import Path


def training_rows(inventory, split, task_dirs, *, inventory_sha256):
    states = {tuple(row["case"]): row for row in inventory["states"]}
    train_cases = {tuple(case) for case in split["train"]}
    if any(states.get(case, {}).get("split") != "train" for case in train_cases) or train_cases.intersection(
        map(tuple, split["evaluation"])
    ):
        raise ValueError("verl training split overlaps held-out data or disagrees with the inventory")
    tasks = {}
    rows = []
    for task_dir in task_dirs:
        task_dir = Path(task_dir).resolve()
        document = tomllib.loads((task_dir / "worldline.toml").read_text())
        task, source = document["task"], document["environment"]["source"]
        case = tuple(source["case"])
        row = states.get(case)
        if row is None or row["split"] != "train" or case not in train_cases or task["split"] != "train":
            raise ValueError(f"task is outside the declared verl training split: {task_dir}")
        if source["initial_state_sha256"] != row["initial_state_sha256"]:
            raise ValueError(f"initial-state hash mismatch: {task_dir}")
        if source.get("backend", {}).get("libero_revision") != inventory["backend"]["libero_revision"]:
            raise ValueError(f"LIBERO revision mismatch: {task_dir}")
        source_metadata = document.get("metadata", {}).get("source", {})
        if source_metadata.get("evidence", {}).get("inventory", {}).get("sha256") != inventory_sha256:
            raise ValueError(f"task does not bind the reviewed inventory hash: {task_dir}")
        task_key = f"{case[0]}-{case[1]:02d}-{case[2]:02d}"
        if task_key in tasks:
            raise ValueError(f"duplicate LIBERO task: {task_key}")
        tasks[task_key] = str(Path(task_dir).resolve())
        instruction = (task_dir / "instruction.md").read_text().strip()
        if not instruction:
            raise ValueError(f"task has no instruction: {task_dir}")
        rows.append(
            {
                "data_source": "worldline.libero",
                "prompt": [{"role": "user", "content": instruction}],
                "agent_name": "worldline_libero",
                "extra_info": {
                    "task_key": task_key,
                    "case": list(case),
                    "initial_state_sha256": row["initial_state_sha256"],
                    "source_revision": source.get("backend", {}).get("libero_revision"),
                    "inventory_sha256": inventory_sha256,
                    "episode_seed": task["seed"],
                },
            }
        )
    return rows, tasks
