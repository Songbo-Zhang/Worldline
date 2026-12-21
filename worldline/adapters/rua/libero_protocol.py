"""LIBERO pose model adapters over Worldline's canonical RUA action."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any, ClassVar

from worldline.adapters.rua.model import CANONICAL_POSE_SCHEMA, RUAObservation, validate_canonical_pose_action
from worldline.errors import InvalidAction

_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)
_BASE_REMINDER = (
    "End with one fenced json object. Use exactly these keys and do not rename them: "
    "translation_world_cm (three world-frame centimeters), rotation_world_axis_angle_rad "
    "(three world-frame radians), and gripper (hold, open, or close). "
    'For a no-op, return {"translation_world_cm":[0,0,0],'
    '"rotation_world_axis_angle_rad":[0,0,0],"gripper":"hold"}.'
)
_QWEN_REMINDER = "The current camera frames follow. End your response with one json block containing the next action."

_BASE_INSTRUCTIONS = """Control the robot using its measured state and camera images.
Position measurements are in centimeters. Rotation is represented in radians.
Return the change requested by the action schema. Translation and axis-angle rotation are world-frame increments.
The gripper command is hold, open, or close. Inspect the next measured observation before deciding again.
Return values, never the schema itself. For a no-op, output exactly this action object:
```json
{"translation_world_cm":[0,0,0],"rotation_world_axis_angle_rad":[0,0,0],"gripper":"hold"}
```
"""

_QWEN_INSTRUCTIONS = """You are controlling a robot. Each turn you see the robot's current state and its camera images, and you respond with the next action.

## OBSERVATION

The robot is made of named parts, and each part has named quantities you can set. Every turn begins with the current value of every such quantity, grouped by part, followed by the camera images:

{"<part>": {"<quantity>": <value>, ...}, ...}

Lengths are in centimeters and angles are in radians; any other quantity is a plain number. Nothing beyond these names is given about what each quantity corresponds to.

## ACTION

The action changes the listed quantities by these amounts:

{"<part>": {"<quantity>": <change>, ...}, ...}

Write the change of every quantity; 0 leaves a quantity as it is.

## EXECUTION

The action ends once every target is reached and the robot is at rest. If something keeps a target from being reached, the robot stops there and the action ends. Either way, you then receive the next observation.

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the action, and nothing after it:

```json
<action>
```

{environment}## TASK

{instruction}
"""


def _object(content: str) -> dict:
    blocks = _JSON_BLOCK.findall(content)
    if blocks:
        if len(blocks) != 1 or content.strip().rsplit("```", 2)[-1].strip():
            raise InvalidAction("return exactly one complete json action block")
        text = blocks[-1]
    else:
        text = content.strip()
    try:
        value = json.loads(text)
    except (TypeError, ValueError) as error:
        raise InvalidAction("return one complete JSON action") from error
    if not isinstance(value, dict):
        raise InvalidAction("action must be a JSON object")
    return value


def _rpy_matrix(rpy):
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _multiply(left, right):
    return tuple(
        tuple(sum(left[row][k] * right[k][column] for k in range(3)) for column in range(3)) for row in range(3)
    )


def _transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def _axis_angle(rotation):
    cosine = max(-1.0, min(1.0, (sum(rotation[index][index] for index in range(3)) - 1) / 2))
    angle = math.acos(cosine)
    if angle < 1e-8:
        return [0.0, 0.0, 0.0]
    denominator = 2 * math.sin(angle)
    if abs(denominator) < 1e-7:
        diagonal = [max(0.0, (rotation[index][index] + 1) / 2) for index in range(3)]
        axis = [math.sqrt(value) for value in diagonal]
        signs = (
            math.copysign(1.0, rotation[2][1] - rotation[1][2]),
            math.copysign(1.0, rotation[0][2] - rotation[2][0]),
            math.copysign(1.0, rotation[1][0] - rotation[0][1]),
        )
        axis = [value * sign for value, sign in zip(axis, signs, strict=True)]
        length = math.sqrt(sum(value * value for value in axis))
        return [angle * value / length for value in axis] if length else [angle, 0.0, 0.0]
    return [
        angle * (rotation[2][1] - rotation[1][2]) / denominator,
        angle * (rotation[0][2] - rotation[2][0]) / denominator,
        angle * (rotation[1][0] - rotation[0][1]) / denominator,
    ]


class BasePoseJSONAdapter:
    """Model-neutral JSON mapping from canonical RUA observations to pose actions."""

    name = "base-pose-json"
    version = "worldline.rua.model.base-pose-json/1"
    context_reserve = 2048
    supports_logprobs = False
    action_schema = CANONICAL_POSE_SCHEMA
    canonical_action_schema = CANONICAL_POSE_SCHEMA

    def system_message(self, instruction: str, action_schema: Mapping[str, Any], environment: Mapping[str, Any]):
        return {
            "role": "system",
            "content": (
                _BASE_INSTRUCTIONS
                + f"Environment: {json.dumps(environment, ensure_ascii=False)}\n"
                + f"Task: {instruction}\n"
                + "Action schema: "
                + json.dumps(action_schema, ensure_ascii=False)
            ),
        }

    def observation_message(self, observation: RUAObservation):
        content = [{"type": "text", "text": json.dumps(observation.state, ensure_ascii=False, allow_nan=False)}]
        if observation.feedback:
            content[0]["text"] += "\nMeasured feedback: " + json.dumps(
                observation.feedback, ensure_ascii=False, allow_nan=False
            )
        for frame in observation.images:
            content.extend(
                [
                    {"type": "text", "text": f"[{frame.name}]"},
                    {"type": "image_url", "image_url": {"url": f"data:{frame.mime_type};base64,{frame.data}"}},
                ]
            )
        content.append({"type": "text", "text": _BASE_REMINDER})
        return {"role": "user", "content": content}

    def request_options(self, *, seed: int, budget: int, training: bool):
        del training
        return {"temperature": 0.2, "top_p": 0.95, "seed": seed, "max_tokens": budget}

    def assistant_message(self, message: Mapping[str, Any]):
        content = message.get("content") or ""
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        if message.get("role") != "assistant" or not isinstance(content, str) or not isinstance(reasoning, str):
            raise ValueError("invalid model assistant response")
        return {"role": "assistant", "content": content, "reasoning_content": reasoning}

    def parse_action(self, content: str, *, finish_reason: str, observation: RUAObservation, action_schema):
        del observation
        if finish_reason == "length":
            raise InvalidAction("model response was truncated")
        if action_schema != self.action_schema:
            raise ValueError("base-pose adapter action schema mismatch")
        return validate_canonical_pose_action(_object(content))

    def sampled_tokens(self, reply: Mapping[str, Any]):
        raise ValueError(f"model adapter {self.name} does not provide sampled log probabilities")


class QwenThinkingPoseAdapter(BasePoseJSONAdapter):
    """Compatibility adapter for Qwen checkpoints trained on the named-arm pose format."""

    name = "qwen3-thinking"
    version = "worldline.rua.model.qwen-thinking-pose/1"
    context_reserve = 2048
    supports_logprobs = True
    canonical_action_schema = CANONICAL_POSE_SCHEMA
    action_schema: ClassVar[Mapping[str, Any]] = {
        "type": "object",
        "properties": {
            "arm": {
                "type": "object",
                "properties": {
                    key: {
                        "type": "number",
                        "minimum": -20 if key in {"x", "y", "z"} else -0.5,
                        "maximum": 20 if key in {"x", "y", "z"} else 0.5,
                    }
                    for key in ("x", "y", "z", "roll", "pitch", "yaw")
                },
                "required": ["x", "y", "z", "roll", "pitch", "yaw"],
                "additionalProperties": False,
            },
            "gripper": {
                "type": "object",
                "properties": {"width": {"type": "number", "minimum": -8, "maximum": 8}},
                "required": ["width"],
                "additionalProperties": False,
            },
        },
        "required": ["arm", "gripper"],
        "additionalProperties": False,
    }

    def system_message(self, instruction: str, action_schema: Mapping[str, Any], environment: Mapping[str, Any]):
        del action_schema
        environment_text = environment.get("description", "")
        section = f"## ENVIRONMENT\n\n{environment_text}\n\n" if environment_text else ""
        return {
            "role": "system",
            "content": _QWEN_INSTRUCTIONS.replace("{environment}", section).replace("{instruction}", instruction),
        }

    def observation_message(self, observation: RUAObservation):
        legacy_state = observation.context.get("qwen_state") if observation.context else None
        state = legacy_state if isinstance(legacy_state, Mapping) else observation.state
        content = [
            {"type": "text", "text": json.dumps(state, ensure_ascii=False, allow_nan=False) + "\n\n" + _QWEN_REMINDER}
        ]
        for frame in observation.images:
            content.extend(
                [
                    {"type": "text", "text": f"[{frame.name}]"},
                    {"type": "image_url", "image_url": {"url": f"data:{frame.mime_type};base64,{frame.data}"}},
                ]
            )
        return {"role": "user", "content": content}

    def request_options(self, *, seed: int, budget: int, training: bool):
        return {
            "temperature": 1.0,
            "top_p": 1.0 if training else 0.95,
            "seed": seed,
            "max_tokens": budget,
            "chat_template_kwargs": {"enable_thinking": True},
            **(
                {
                    "logprobs": True,
                    "top_logprobs": 0,
                    "return_token_ids": True,
                    "return_tokens_as_token_ids": True,
                    "include_reasoning": True,
                    "top_k": 0,
                    "min_p": 0.0,
                    "repetition_penalty": 1.0,
                }
                if training
                else {}
            ),
        }

    def parse_action(self, content: str, *, finish_reason: str, observation: RUAObservation, action_schema):
        del action_schema
        if finish_reason == "length":
            raise InvalidAction("model response was truncated")
        legacy = _object(content)
        arm = legacy.get("arm")
        gripper = legacy.get("gripper")
        if (
            not isinstance(arm, Mapping)
            or set(arm) != {"x", "y", "z", "roll", "pitch", "yaw"}
            or not isinstance(gripper, Mapping)
            or set(gripper) != {"width"}
            or any(
                type(value) not in {int, float} or not math.isfinite(value)
                for value in (*arm.values(), *gripper.values())
            )
            or any(not -20 <= arm[key] <= 20 for key in ("x", "y", "z"))
            or any(not -0.5 <= arm[key] <= 0.5 for key in ("roll", "pitch", "yaw"))
            or not -8 <= gripper["width"] <= 8
        ):
            raise InvalidAction("legacy model action does not match its declared pose schema")
        context = observation.context or {}
        base = context.get("base_rotation")
        current_rpy = context.get("eef_rpy_base_rad")
        if (
            not isinstance(base, (tuple, list))
            or len(base) != 3
            or not isinstance(current_rpy, (tuple, list))
            or len(current_rpy) != 3
        ):
            raise ValueError("Qwen pose adapter requires base rotation and current RPY context")
        base_rotation = tuple(tuple(float(value) for value in row) for row in base)
        if any(len(row) != 3 for row in base_rotation):
            raise ValueError("Qwen pose adapter received an invalid base rotation")
        local_translation = (arm["x"], arm["y"], arm["z"])
        world_translation = [
            sum(base_rotation[row][column] * local_translation[column] for column in range(3)) for row in range(3)
        ]
        current_rotation = _rpy_matrix(current_rpy)
        target_rpy = tuple(current_rpy[index] + arm[key] for index, key in enumerate(("roll", "pitch", "yaw")))
        relative = _multiply(
            _multiply(base_rotation, _rpy_matrix(target_rpy)), _transpose(_multiply(base_rotation, current_rotation))
        )
        width = gripper["width"]
        canonical = {
            "translation_world_cm": world_translation,
            "rotation_world_axis_angle_rad": _axis_angle(relative),
            "gripper": "open" if width > 0 else "close" if width < 0 else "hold",
        }
        return validate_canonical_pose_action(canonical)

    def sampled_tokens(self, reply: Mapping[str, Any]):
        choice = reply["choices"][0]
        prompt = choice.get("prompt_token_ids", reply.get("prompt_token_ids"))
        response = choice["token_ids"]
        entries = choice["logprobs"]["content"]
        if (
            not prompt
            or not response
            or len(entries) != len(response)
            or any(entry["token"] != f"token_id:{token}" for entry, token in zip(entries, response, strict=True))
        ):
            raise ValueError("sampled token IDs and logprobs are not aligned")
        logprobs = [entry["logprob"] for entry in entries]
        if not all(math.isfinite(value) and -9999 < value <= 0 for value in logprobs):
            raise ValueError("invalid sampling logprob")
        return prompt, response, logprobs


def built_in_adapters():
    return BasePoseJSONAdapter(), QwenThinkingPoseAdapter()
