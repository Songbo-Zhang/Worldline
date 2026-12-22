"""Prepare a train-only Worldline LIBERO dataset for verl's RLHFDataset."""

from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import pyarrow as pa
from pyarrow import parquet

from worldline.learning.verl_data import training_rows
from worldline.storage import file_sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inventory", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    split = json.loads(args.split.read_text())
    task_dirs = []
    for case in split["train"]:
        suite, task, initial = case
        task_key = f"{suite}-{task:02d}-{initial:02d}"
        matches = []
        for path in args.tasks.glob(f"{task_key}/**/worldline.toml"):
            document = tomllib.loads(path.read_text())
            if document.get("task", {}).get("split") == "train":
                source = document.get("environment", {}).get("source", {})
                if tuple(source.get("case", ())) == tuple(case):
                    matches.append(path.parent)
        if len(matches) != 1:
            raise ValueError(f"expected exactly one native train task for {task_key}, found {len(matches)}")
        task_dirs.extend(matches)
    rows, task_map = training_rows(
        inventory,
        split,
        task_dirs,
        inventory_sha256=file_sha256(args.inventory),
    )
    if not rows:
        raise ValueError("no train rows were found")
    parquet_rows = [
        {
            **row,
            "extra_info": {**row["extra_info"], "case": json.dumps(row["extra_info"]["case"])},
        }
        for row in rows
    ]
    schema = pa.schema(
        [
            ("data_source", pa.string()),
            ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
            ("agent_name", pa.string()),
            (
                "extra_info",
                pa.struct(
                    [
                        ("task_key", pa.string()),
                        ("case", pa.string()),
                        ("initial_state_sha256", pa.string()),
                        ("source_revision", pa.string()),
                        ("inventory_sha256", pa.string()),
                        ("episode_seed", pa.int64()),
                    ]
                ),
            ),
        ]
    )
    schema = schema.with_metadata(
        {
            "worldline_split_sha256": file_sha256(args.split),
            "worldline_inventory_sha256": file_sha256(args.inventory),
        }
    )
    table = pa.Table.from_pylist(parquet_rows, schema=schema)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_table(table, args.output)
    service = ["cpus = 8", "gpu_devices = []", "max_sessions = 16", 'runs_dir = "runs/verl-libero"', "", "[tasks]"]
    service.extend(f"{key} = {json.dumps(value)}" for key, value in task_map.items())
    args.output.with_suffix(".service.toml").write_text("\n".join(service) + "\n")
    print(json.dumps({"rows": len(rows), "tasks": len(task_map), "output": str(args.output)}))


if __name__ == "__main__":
    main()
