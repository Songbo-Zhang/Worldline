import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from worldline.adapters.rua.model import get_rua_agent_adapter
from worldline.errors import EnvironmentError


@unittest.skipUnless(importlib.util.find_spec("verl"), "install the pinned verl integration environment")
class WorldlineVERLAgentLoopTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from verl.workers.rollout.replica import TokenOutput

        from worldline.learning.verl_agent_loop import WorldlineLiberoAgentLoop

        self.AgentLoop = WorldlineLiberoAgentLoop
        self.TokenOutput = TokenOutput

    @staticmethod
    def observation(x, done=False):
        return {
            "state": {"position_cm": {"x": x, "y": 0, "z": 20}},
            "images": [{"name": name, "mime_type": "image/png", "data": "AA=="} for name in ("agentview", "wrist")],
            "feedback": None if x == 0 else {"reason": "reached"},
            "done": done,
            "adapter_context": {},
        }

    async def test_agent_loop_keeps_token_ids_and_masks_worldline_feedback(self):
        first_action = {
            "translation_world_cm": [1, 0, 0],
            "rotation_world_axis_angle_rad": [0, 0, 0],
            "gripper": "hold",
        }
        second_action = {
            "translation_world_cm": [0, 0, 0],
            "rotation_world_axis_angle_rad": [0, 0, 0],
            "gripper": "hold",
        }
        responses = {
            (10, 11): json.dumps(first_action),
            (12,): json.dumps(second_action),
        }

        class Tokenizer:
            eos_token = None

            def decode(self, tokens, **_kwargs):
                return responses[tuple(tokens)]

        class Server:
            def __init__(self, outputs):
                self.outputs = iter(outputs)
                self.requests = []

            async def generate(self, **kwargs):
                self.requests.append(kwargs)
                return next(self.outputs)

        class Client:
            def __init__(self):
                self.calls = []
                self.observations = iter(
                    [WorldlineVERLAgentLoopTest.observation(1), WorldlineVERLAgentLoopTest.observation(2, done=True)]
                )

            def call(self, operation, **payload):
                self.calls.append((operation, payload))
                if operation == "begin":
                    return {
                        "episode_id": "episode-1",
                        "task": {"instruction": "move the object"},
                        "spec": {
                            "action_schema": get_rua_agent_adapter("base-pose-json").canonical_action_schema,
                            "model_environment": {},
                        },
                        "observation": WorldlineVERLAgentLoopTest.observation(0),
                    }
                if operation == "advance":
                    return [{"role": "tool", "tool_call_id": payload["request_id"], "content": "{}"}]
                if operation == "observe":
                    return next(self.observations)
                if operation == "finish":
                    return {"valid": True, "reward": 0.0, "run_id": "worldline-run-1", "metrics": {}}
                if operation == "abort":
                    return {"valid": False, "reward": None}
                raise AssertionError(operation)

        loop = self.AgentLoop.__new__(self.AgentLoop)
        loop.adapter = get_rua_agent_adapter("base-pose-json")
        loop.rollout_config = SimpleNamespace(response_length=128)
        loop.mm_processor_kwargs = {}
        loop._assert_mm_supported = lambda present: self.assertTrue(present)
        loop.request_timeout_sec = 30
        loop.infra_retries = 0
        loop.turn_limit = 3
        loop.turn_tokens = 64
        loop.episode_tokens = 128
        loop.client = Client()
        loop.tokenizer = Tokenizer()
        loop.server_manager = Server(
            [
                self.TokenOutput(
                    token_ids=[10, 11],
                    log_probs=[-0.1, -0.2],
                    stop_reason="completed",
                    extra_fields={"min_global_steps": 1, "max_global_steps": 2},
                ),
                self.TokenOutput(
                    token_ids=[12],
                    log_probs=[-0.3],
                    stop_reason="completed",
                    extra_fields={"min_global_steps": 2, "max_global_steps": 3},
                ),
            ]
        )
        image = object()
        loop.ct_build_initial_tokens = AsyncMock(return_value=[1, 2, 3])

        async def merge_assistant(runtime, generated, masks, logprobs, assistant_logprobs=None):
            return (
                SimpleNamespace(token_ids=[*runtime, *generated]),
                [*masks, *([1] * len(generated))],
                [*(logprobs or []), *(assistant_logprobs or [])],
            )

        async def merge_context(previous, updated, runtime, masks, logprobs):
            self.assertEqual(updated[-1]["role"], "user")
            return (
                SimpleNamespace(token_ids=[*runtime, 90]),
                [*masks, 0],
                [*(logprobs or []), 0.0],
            )

        loop.ct_merge_assistant_token = merge_assistant
        loop.ct_merge_context_msg = merge_context
        with patch("worldline.learning.verl_agent_loop._image_parts", return_value=[image, image]):
            output = await loop.run(
                {"temperature": 1.0, "top_p": 1.0, "logprobs": True},
                raw_prompt=[{"role": "user", "content": "start"}],
                extra_info={"task_key": "spatial-6-1"},
                priority=3,
            )

        self.assertEqual(output.prompt_ids, [1, 2, 3])
        self.assertEqual(output.response_ids, [10, 11, 90, 12])
        self.assertEqual(output.response_mask, [1, 1, 0, 1])
        self.assertEqual(output.response_logprobs, [-0.1, -0.2, 0.0, -0.3])
        self.assertEqual(output.reward_score, 0.0)
        self.assertEqual(output.extra_fields["min_global_steps"], 1)
        self.assertEqual(output.extra_fields["max_global_steps"], 3)
        self.assertEqual(output.extra_fields["worldline_episode_id"], "episode-1")
        advances = [payload["message"] for operation, payload in loop.client.calls if operation == "advance"]
        self.assertEqual([message["content"] for message in advances], [responses[(10, 11)], responses[(12,)]])
        self.assertEqual(json.loads(advances[0]["tool_calls"][0]["function"]["arguments"])["action"], first_action)
        self.assertEqual(len(loop.server_manager.requests), 2)
        self.assertEqual([len(request["image_data"]) for request in loop.server_manager.requests], [2, 4])
        self.assertEqual(
            [op for op, _payload in loop.client.calls], ["begin", "advance", "observe", "advance", "observe", "finish"]
        )

        loop.client = Client()
        loop.server_manager = Server([self.TokenOutput(token_ids=[10], log_probs=[], stop_reason="completed")])
        with (
            patch("worldline.learning.verl_agent_loop._image_parts", return_value=[image, image]),
            self.assertRaisesRegex(EnvironmentError, "aligned sampled log probabilities"),
        ):
            await loop.run({"temperature": 1.0}, extra_info={"task_key": "spatial-6-1"})
        self.assertEqual([operation for operation, _ in loop.client.calls], ["begin", "abort"])


if __name__ == "__main__":
    unittest.main()
