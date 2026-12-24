"""Canonical RUA observations and lazy model-adapter registration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points
from sys import float_info
from typing import Any, Protocol, runtime_checkable

from worldline.errors import InvalidAction

CanonicalJSON = str | int | float | bool | None | list["CanonicalJSON"] | dict[str, "CanonicalJSON"]


@dataclass(frozen=True)
class CameraFrame:
    name: str
    mime_type: str
    data: str


@dataclass(frozen=True)
class RUAObservation:
    state: Mapping[str, Any]
    images: tuple[CameraFrame, ...] = ()
    feedback: Mapping[str, Any] | None = None
    done: bool = False
    context: Mapping[str, Any] | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> RUAObservation:
        if not isinstance(value, Mapping) or not isinstance(value.get("state"), Mapping):
            raise TypeError("RUA observation requires a state object")
        raw_images = value.get("images", ())
        if not isinstance(raw_images, (list, tuple)):
            raise TypeError("RUA observation images must be an array")
        images = []
        names = set()
        for row in raw_images:
            if not isinstance(row, Mapping):
                raise TypeError("RUA camera frame must be an object")
            frame = CameraFrame(row.get("name"), row.get("mime_type"), row.get("data"))
            if (
                not isinstance(frame.name, str)
                or not frame.name
                or frame.name in names
                or not isinstance(frame.mime_type, str)
                or not frame.mime_type.startswith("image/")
                or not isinstance(frame.data, str)
                or not frame.data
            ):
                raise ValueError("RUA camera frame requires a unique name and encoded image")
            names.add(frame.name)
            images.append(frame)
        feedback = value.get("feedback")
        context = value.get("adapter_context")
        if feedback is not None and not isinstance(feedback, Mapping):
            raise ValueError("RUA feedback must be an object")
        if context is not None and not isinstance(context, Mapping):
            raise ValueError("RUA adapter context must be an object")
        if type(value.get("done", False)) is not bool:
            raise ValueError("RUA done flag must be boolean")
        return cls(value["state"], tuple(images), feedback, value.get("done", False), context)


@dataclass(frozen=True)
class ParsedRUAAction:
    assistant: Mapping[str, Any]
    action: Mapping[str, Any]


@runtime_checkable
class RUAAgentAdapter(Protocol):
    name: str
    version: str
    context_reserve: int
    supports_logprobs: bool
    action_schema: Mapping[str, Any]
    canonical_action_schema: Mapping[str, Any]

    def system_message(
        self, instruction: str, action_schema: Mapping[str, Any], environment: Mapping[str, Any]
    ) -> dict: ...

    def observation_message(self, observation: RUAObservation) -> dict: ...

    def request_options(self, *, seed: int, budget: int, training: bool) -> dict: ...

    def assistant_message(self, message: Mapping[str, Any]) -> dict: ...

    def parse_action(
        self,
        content: str,
        *,
        finish_reason: str,
        observation: RUAObservation,
        action_schema: Mapping[str, Any],
    ) -> Mapping[str, Any]: ...

    def sampled_tokens(self, reply: Mapping[str, Any]) -> tuple[list[int], list[int], list[float]]: ...


def _builtins() -> dict[str, RUAAgentAdapter]:
    from worldline.adapters.rua.libero_protocol import built_in_adapters

    return {adapter.name: adapter for adapter in built_in_adapters()}


def rua_agent_adapters() -> dict[str, RUAAgentAdapter]:
    registered = _builtins()
    for entry in entry_points(group="worldline.rua_agent_adapters"):
        adapter = entry.load()()
        if not isinstance(adapter, RUAAgentAdapter) or adapter.name != entry.name:
            raise ValueError(f"invalid RUA model adapter entry point: {entry.name}")
        if adapter.name in registered:
            raise ValueError(f"duplicate RUA model adapter: {adapter.name}")
        if not isinstance(adapter.version, str) or not adapter.version:
            raise ValueError(f"invalid RUA model adapter version: {adapter.name}")
        registered[adapter.name] = adapter
    return registered


def get_rua_agent_adapter(name: str) -> RUAAgentAdapter:
    try:
        return rua_agent_adapters()[name]
    except KeyError as error:
        raise ValueError(f"unknown RUA model adapter: {name}") from error


CANONICAL_POSE_SCHEMA = {
    "type": "object",
    "properties": {
        "translation_world_cm": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
        },
        "rotation_world_axis_angle_rad": {
            "type": "array",
            "items": {"type": "number", "minimum": -1.5, "maximum": 1.5},
            "minItems": 3,
            "maxItems": 3,
        },
        "gripper": {"type": "string", "enum": ["hold", "open", "close"]},
    },
    "required": ["translation_world_cm", "rotation_world_axis_angle_rad", "gripper"],
    "additionalProperties": False,
}


def is_finite_pose_value(value: Any) -> bool:
    # Compare before conversion so oversized JSON integers are rejected cleanly.
    return type(value) in {int, float} and -float_info.max <= value <= float_info.max


def validate_canonical_pose_action(action: Mapping[str, Any]) -> dict:
    if not isinstance(action, Mapping) or set(action) != set(CANONICAL_POSE_SCHEMA["required"]):
        raise InvalidAction("expected canonical translation, rotation and gripper fields")
    translation = action["translation_world_cm"]
    rotation = action["rotation_world_axis_angle_rad"]
    if (
        not isinstance(translation, (list, tuple))
        or len(translation) != 3
        or any(not is_finite_pose_value(value) for value in translation)
    ):
        raise InvalidAction("canonical world translation must contain three finite values in cm")
    if (
        not isinstance(rotation, (list, tuple))
        or len(rotation) != 3
        or any(type(value) not in {int, float} or not -1.5 <= value <= 1.5 for value in rotation)
    ):
        raise InvalidAction("canonical world axis-angle must contain three values in [-1.5, 1.5] rad")
    if action["gripper"] not in {"hold", "open", "close"}:
        raise InvalidAction("canonical gripper must be hold, open or close")
    return {
        "translation_world_cm": [float(value) for value in translation],
        "rotation_world_axis_angle_rad": list(rotation),
        "gripper": action["gripper"],
    }
