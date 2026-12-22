"""Optional verl AgentLoop that drives a Worldline RUA episode."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import math
import time
import os
from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register

from worldline.adapters.rua.model import RUAObservation, get_rua_agent_adapter
from worldline.errors import EnvironmentError, InvalidAction
from worldline.learning.service import EpisodeClient


def _image_parts(observation: RUAObservation) -> list[Any]:
    from PIL import Image

    result = []
    for frame in observation.images:
        raw = base64.b64decode(frame.data, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            result.append(image.convert("RGB").copy())
    return result


def _assistant_message(content: str, call_id: str, action: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "act", "arguments": json.dumps({"action": action}, allow_nan=False)},
            }
        ],
    }


def _structured_messages(messages, images):
    """Convert OpenAI image URLs to the structured image parts expected by verl processors."""
    index = 0
    result = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            result.append(dict(message))
            continue
        parts = []
        for part in content:
            if part.get("type") == "image_url":
                if index >= len(images):
                    raise ValueError("RUA observation image count changed while merging context")
                parts.append({"type": "image", "image": images[index]})
                index += 1
            else:
                parts.append(dict(part))
        result.append({**message, "content": parts})
    if index != len(images):
        raise ValueError("verl image payload does not match RUA message history")
    return result


@register("worldline_libero")
class WorldlineLiberoAgentLoop(AgentLoopBase):
    """A token-preserving multimodal loop over the Worldline episode service."""

    merges_context_messages = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adapter = get_rua_agent_adapter(os.environ.get("WORLDLINE_RUA_MODEL_ADAPTER", "base-pose-json"))
        self.client = EpisodeClient(
            os.environ.get("WORLDLINE_EPISODE_ENDPOINT", "http://127.0.0.1:8770"),
            os.environ.get("WORLDLINE_TRAINING_KEY_ENV", "WORLDLINE_TRAINING_KEY"),
        )
        self.turn_limit = int(os.environ.get("WORLDLINE_EPISODE_TURN_LIMIT", "20"))
        self.turn_tokens = int(os.environ.get("WORLDLINE_TURN_TOKENS", "2048"))
        self.infra_retries = int(os.environ.get("WORLDLINE_INFRA_RETRIES", "1"))
        if min(self.turn_limit, self.turn_tokens) < 1 or self.infra_retries < 0:
            raise ValueError("rollout limits must be positive and retry count nonnegative")

    async def _call(self, operation, **payload):
        return await asyncio.to_thread(self.client.call, operation, **payload)

    async def run(self, sampling_params: dict[str, Any], **kwargs):
        task_key = kwargs["extra_info"]["task_key"]
        for attempt in range(self.infra_retries + 1):
            try:
                result = await self._rollout(
                    task_key, sampling_params, kwargs["extra_info"], training="global_steps" in kwargs
                )
                result.extra_fields["worldline_infrastructure_retries"] = attempt
                return result
            except EnvironmentError:
                if attempt == self.infra_retries:
                    raise

    async def _rollout(self, task_key, sampling_params, provenance, *, training):
        start = await self._call("begin", task_key=task_key)
        episode_id = start["episode_id"]
        finalized = False
        elapsed = 0.0
        try:
            observation = RUAObservation.from_mapping(start["observation"])
            source = start.get("source", {})
            for field in ("initial_state_sha256", "source_revision"):
                actual = (
                    source.get(field)
                    if field == "initial_state_sha256"
                    else source.get("backend", {}).get("libero_revision")
                )
                if field in provenance and provenance[field] != actual:
                    raise ValueError(f"episode {field} differs from the training dataset")
            turns = min(
                self.turn_limit, start.get("max_turns", self.turn_limit), start.get("max_actions", self.turn_limit)
            )
            spec = start["spec"]
            if spec["action_schema"] != self.adapter.canonical_action_schema:
                raise ValueError("the episode action schema does not match the model adapter")
            if "episode_seed" in provenance and provenance["episode_seed"] != start["task"]["seed"]:
                raise ValueError("episode seed differs from the training dataset")
            system = self.adapter.system_message(
                start["task"]["instruction"], self.adapter.action_schema, spec.get("model_environment", {})
            )
            images = _image_parts(observation)
            messages = _structured_messages([system, self.adapter.observation_message(observation)], images)
            self._assert_mm_supported(bool(images))
            prompt_ids = await self.ct_build_initial_tokens(messages, images=images)
            runtime_ids = list(prompt_ids)
            mask, logprobs = [], []
            policy_steps = []
            mm_kwargs = self._get_mm_processor_kwargs()
            for turn in range(turns):
                budget = min(self.turn_tokens, self.rollout_config.response_length - len(mask))
                started = time.monotonic()
                output = await self.server_manager.generate(
                    request_id=episode_id,
                    prompt_ids=runtime_ids,
                    sampling_params={**sampling_params, "max_tokens": budget, "logprobs": True},
                    image_data=list(images),
                    mm_processor_kwargs=mm_kwargs,
                )
                elapsed += time.monotonic() - started
                minimum = output.extra_fields.get("min_global_steps")
                maximum = output.extra_fields.get("max_global_steps")
                if type(minimum) is int and type(maximum) is int and 0 <= minimum <= maximum:
                    policy_steps.extend((minimum, maximum))
                elif training:
                    raise EnvironmentError("verl did not report the sampled policy version")
                if output.stop_reason == "aborted" or not 0 < len(output.token_ids) <= budget:
                    raise EnvironmentError("verl did not return a usable token response")
                if (
                    output.log_probs is None
                    or len(output.log_probs) != len(output.token_ids)
                    or any(not math.isfinite(value) or value > 0 for value in output.log_probs)
                ):
                    raise EnvironmentError("verl did not return aligned sampled log probabilities")
                merged, mask, logprobs = await self.ct_merge_assistant_token(
                    runtime_ids, output.token_ids, mask, logprobs, assistant_logprobs=output.log_probs
                )
                runtime_ids = merged.token_ids
                text = self.tokenizer.decode(output.token_ids, skip_special_tokens=False)
                # Remove the model's end-of-turn marker without discarding reasoning delimiters.
                eos = self.tokenizer.eos_token
                if eos:
                    text = text.rstrip().removesuffix(eos)
                content = text.rsplit("</think>", 1)[-1]
                request_id = str(turn)
                try:
                    action = self.adapter.parse_action(
                        content,
                        finish_reason=output.stop_reason or "stop",
                        observation=observation,
                        action_schema=self.adapter.action_schema,
                    )
                except InvalidAction:
                    await self._call(
                        "advance",
                        episode_id=episode_id,
                        message={"role": "assistant", "content": text},
                        request_id=request_id,
                    )
                    break
                replies = await self._call(
                    "advance",
                    episode_id=episode_id,
                    message=_assistant_message(text, request_id, action),
                    request_id=request_id,
                )
                if len(replies) != 1 or replies[0]["tool_call_id"] != request_id:
                    raise EnvironmentError("episode service did not acknowledge the action")
                if isinstance(replies[0]["content"], str) and "error" in json.loads(replies[0]["content"]):
                    break
                observation = RUAObservation.from_mapping(await self._call("observe", episode_id=episode_id))
                if observation.done or turn + 1 == turns:
                    break
                new_images = _image_parts(observation)
                (next_message,) = _structured_messages([self.adapter.observation_message(observation)], new_images)
                previous = [*messages, {"role": "assistant", "content": text}]
                updated = [*previous, next_message]
                merged, next_mask, next_logprobs = await self.ct_merge_context_msg(
                    previous, updated, runtime_ids, mask, logprobs
                )
                if len(next_mask) >= self.rollout_config.response_length:
                    break
                runtime_ids, mask, logprobs = merged.token_ids, next_mask, next_logprobs
                messages = updated
                images.extend(new_images)
            outcome = await self._call("finish", episode_id=episode_id)
            finalized = True
            if outcome.get("valid") is not True:
                raise EnvironmentError(f"unscorable Worldline episode {episode_id}")
            reward = outcome["reward"]
            if type(reward) not in (int, float) or reward not in (0, 1):
                raise ValueError("LIBERO verifier must return binary reward")
            response = runtime_ids[len(runtime_ids) - len(mask) :]
            retained_prompt = runtime_ids[: len(runtime_ids) - len(mask)]
            if retained_prompt != prompt_ids or len(response) != len(logprobs) or not mask or mask[-1] != 1:
                raise ValueError("verl changed the rollout prefix or produced misaligned response metadata")
            policy_range = (
                {"min_global_steps": min(policy_steps), "max_global_steps": max(policy_steps)} if policy_steps else {}
            )
            return AgentLoopOutput(
                prompt_ids=retained_prompt,
                response_ids=response,
                response_mask=mask,
                response_logprobs=logprobs,
                multi_modal_data={"images": images},
                mm_processor_kwargs=mm_kwargs,
                reward_score=float(reward),
                num_turns=turn + 1,
                metrics=AgentLoopMetrics(generate_sequences=elapsed),
                extra_fields={
                    **policy_range,
                    "worldline_episode_id": episode_id,
                    "worldline_task_id": outcome.get("task_id"),
                    "worldline_task_version": outcome.get("task_version"),
                    "worldline_model_adapter": self.adapter.name,
                    "worldline_model_adapter_version": self.adapter.version,
                    "worldline_native_steps": outcome["metrics"].get("native_steps", 0),
                    "reward_extra_info": {
                        "worldline_episode_id": episode_id,
                        "native_steps": outcome["metrics"].get("native_steps", 0),
                    },
                },
            )
        finally:
            if not finalized:
                try:
                    await self._call("abort", episode_id=episode_id, reason="verl rollout did not finalize")
                except EnvironmentError:
                    logging.getLogger(__name__).exception("Could not abort Worldline episode %s", episode_id)
