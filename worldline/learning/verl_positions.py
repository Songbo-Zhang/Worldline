"""Repair verl 0.10.0's equal-length multimodal position layout after TransferQueue."""

import torch
from verl.utils import tensordict_utils
from verl.workers import engine_workers
from verl.workers.engine import base


def restore_position_layout(batch):
    positions = batch.get("position_ids")
    if positions is None or not positions.is_nested or positions.dim() != 3:
        return

    offsets = batch["input_ids"].offsets()
    if torch.equal(positions.offsets(), offsets):
        positions._ragged_idx = 2
        return

    # With equal response lengths PyTorch may pack the four RoPE rows rather
    # than the sequence axis. The token offsets disambiguate these layouts.
    values = positions.values()
    lengths = offsets.diff()
    rows = positions.offsets().diff()
    if (
        values.ndim != 2
        or values.shape[0] != 4 * len(batch)
        or not bool(torch.all(rows == 4))
        or not bool(torch.all(lengths == values.shape[1]))
    ):
        raise ValueError("verl position IDs do not align with the sampled token sequences")
    packed = torch.cat(values.split(4, dim=0), dim=1)
    batch["position_ids"] = torch.nested.nested_tensor_from_jagged(values=packed, offsets=offsets, jagged_dim=2)


# HFModelConfig.external_lib imports this module in the actor process.
# The workers capture this helper at import time, so update those bindings too.
tensordict_utils.maybe_fix_3d_position_ids = restore_position_layout
base.maybe_fix_3d_position_ids = restore_position_layout
engine_workers.maybe_fix_3d_position_ids = restore_position_layout
