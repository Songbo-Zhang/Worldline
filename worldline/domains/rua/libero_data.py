"""Compile reviewed LIBERO initial states into ordinary native tasks."""

import json
import re
from functools import lru_cache
from pathlib import Path

from worldline.data_factory.contracts import TaskGenerator
from worldline.data_factory.generators import write_task
from worldline.storage import file_sha256

ENVIRONMENT_VERSION = "worldline.libero.native/1"
ACTION_CONTRACT = "worldline.rua.pose-action/1"

_SUITE_LIMITS = {"libero_spatial": 10, "libero_object": 10, "libero_goal": 10, "libero_10": 10, "libero_90": 90}
INITIALIZATION = {
    "mode": "physical-snapshot",
    "description": "LIBERO indexed state, simulator seed 7 and ten open-gripper settle steps. "
    "Retry starts a fresh scene from the same state. No mid-episode restore or replay.",
}


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)


def validate_inventory(inventory):
    if inventory.get("schema_version") != "worldline.libero_sources/1":
        raise ValueError("unsupported LIBERO source inventory")
    if inventory.get("action_contract") != ACTION_CONTRACT:
        raise ValueError("unsupported canonical RUA action contract")
    definitions = inventory["definitions"]
    cases, hashes = {}, set()
    for row in inventory["states"]:
        suite, task, initial = case = tuple(row["case"])
        if suite not in _SUITE_LIMITS or type(task) is not int or not 0 <= task < _SUITE_LIMITS[suite]:
            raise ValueError(f"unknown task in LIBERO inventory: {case}")
        definition = definitions.get(f"{suite}/{task}")
        if not definition or not all(
            _sha256(definition.get(key)) for key in ("bddl_sha256", "initial_state_asset_sha256")
        ):
            raise ValueError(f"missing pinned LIBERO task asset hashes: {case}")
        count = definition["initial_state_count"]
        if type(count) is not int or not 0 < count <= 50 or type(initial) is not int or not 0 <= initial < count:
            raise ValueError(f"LIBERO initial state index out of range: {case}")
        if case in cases:
            raise ValueError(f"duplicate LIBERO initial state: {case}")
        digest = row["initial_state_sha256"]
        if not _sha256(digest) or row["split"] not in {"train", "test", "validation"}:
            raise ValueError(f"invalid LIBERO initial state provenance: {case}")
        if digest in hashes:
            raise ValueError(f"LIBERO initial state content hash overlap: {case}")
        cases[case] = row
        hashes.add(digest)
    splits = {row["split"] for row in cases.values()}
    if not {"train", "test"} <= splits:
        raise ValueError("LIBERO inventory requires train and held-out initial states")
    return cases


def _inventory(parameters, base):
    if set(parameters) != {"inventory"}:
        raise ValueError("rua.libero requires exactly the inventory parameter")
    path = (base / parameters["inventory"]).resolve()
    stat = path.stat()
    inventory, cases = _load_inventory(str(path), stat.st_size, stat.st_mtime_ns)
    return path, inventory, cases


@lru_cache(maxsize=8)
def _load_inventory(path, size, modified_ns):
    del size, modified_ns
    inventory = json.loads(Path(path).read_text())
    return inventory, validate_inventory(inventory)


@lru_cache(maxsize=8)
def _inventory_sha256(path, size, modified_ns):
    del size, modified_ns
    return file_sha256(Path(path))


def _inputs(parameters, base):
    path, _, _ = _inventory(parameters, base)
    stat = path.stat()
    return {
        "environment_version": ENVIRONMENT_VERSION,
        "inventory_sha256": _inventory_sha256(str(path), stat.st_size, stat.st_mtime_ns),
        "action_contract_sha256": file_sha256(Path(__file__).parents[2] / "adapters/rua/model.py"),
        "simulator_adapter_sha256": file_sha256(Path(__file__).parents[2] / "adapters/rua/libero_session.py"),
    }


def _build(request, output):
    path, inventory, cases = _inventory(request.parameters, request.base_dir)
    source = request.source
    case = tuple(source.metadata["case"])
    row = cases.get(case)
    if row is None or row["split"] != request.split:
        raise ValueError("LIBERO source split and case must match the reviewed inventory")
    suite, task, _ = case
    definition = inventory["definitions"][f"{suite}/{task}"]
    digest = row["initial_state_sha256"]
    if (
        source.split_group != f"libero-state-{digest}"
        or source.scene_id != f"libero-state-{digest}"
        or source.metadata["initial_state_sha256"] != digest
        or source.metadata["bddl_sha256"] != definition["bddl_sha256"]
        or source.revision != inventory["backend"]["libero_revision"]
        or source.evidence.get("inventory", {}).get("sha256")
        != _inventory_sha256(str(path), path.stat().st_size, path.stat().st_mtime_ns)
    ):
        raise ValueError("LIBERO source revision, task definition hash or initial state hash mismatch")
    if request.initialization != INITIALIZATION or any(
        request.budgets[key] for key in ("reset_budget", "restore_budget", "fork_budget")
    ):
        raise ValueError("LIBERO only initializes a fresh session from the pinned state")
    action_contract = inventory["action_contract"]
    write_task(
        request,
        output,
        {
            "task": {"domain": "rua", "environment": "rua.libero"},
            "environment": {
                "action_contract": action_contract,
                "source": {
                    "case": list(case),
                    "initial_state_sha256": digest,
                    "definition": definition,
                    "backend": inventory["backend"],
                    "sim_seed": inventory["sim_seed"],
                },
            },
            "metadata": {"action_contract": action_contract},
        },
        definition["instruction"],
    )


def generator():
    return TaskGenerator(
        "rua.libero", "rua", "rua.libero.generator/1", _build, _inputs, source_kinds=("official-task",)
    )
