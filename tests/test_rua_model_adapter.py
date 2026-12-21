import unittest

from worldline.adapters.rua.model import (
    CameraFrame,
    RUAObservation,
    get_rua_agent_adapter,
)
from worldline.errors import InvalidAction


class RUAModelAdapterTest(unittest.TestCase):
    def observation(self):
        return RUAObservation({"position_cm": [0, 0, 0]})

    def test_canonical_observation_keeps_named_images_and_measured_feedback(self):
        observation = RUAObservation.from_mapping(
            {
                "state": {"position_cm": [1, 2, 3]},
                "images": [
                    {"name": "agentview", "mime_type": "image/png", "data": "AA=="},
                    {"name": "wrist", "mime_type": "image/png", "data": "AQ=="},
                ],
                "feedback": {"control_steps": 8},
            }
        )
        self.assertEqual(
            observation.images,
            (
                CameraFrame("agentview", "image/png", "AA=="),
                CameraFrame("wrist", "image/png", "AQ=="),
            ),
        )
        self.assertEqual(observation.feedback, {"control_steps": 8})

    def test_model_adapter_maps_model_text_to_environment_canonical_action(self):
        adapter = get_rua_agent_adapter("base-pose-json")
        action = adapter.parse_action(
            '```json\n{"translation_world_cm":[2,0,-1],"rotation_world_axis_angle_rad":[0,0,0],"gripper":"close"}\n```',
            finish_reason="stop",
            observation=self.observation(),
            action_schema=adapter.action_schema,
        )
        self.assertEqual(
            action,
            {
                "translation_world_cm": [2.0, 0.0, -1.0],
                "rotation_world_axis_angle_rad": [0.0, 0.0, 0.0],
                "gripper": "close",
            },
        )
        self.assertEqual(adapter.version, "worldline.rua.model.base-pose-json/1")
        content = '```json\n{"translation_world_cm":[200,0,0],"rotation_world_axis_angle_rad":[0,0,0],'
        content += '"gripper":"hold"}\n```'
        with self.assertRaises(InvalidAction):
            adapter.parse_action(
                content, finish_reason="stop", observation=self.observation(), action_schema=adapter.action_schema
            )

    def test_qwen_reasoning_adapter_maps_legacy_checkpoint_action_to_canonical_pose(self):
        adapter = get_rua_agent_adapter("qwen3-thinking")
        action = adapter.parse_action(
            '```json\n{"arm":{"x":2,"y":0,"z":-1,"roll":0,"pitch":0,"yaw":0},"gripper":{"width":-1}}\n```',
            finish_reason="stop",
            observation=RUAObservation(
                {"position_cm": [0, 0, 0]},
                context={
                    "base_rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                    "eef_rpy_base_rad": [0, 0, 0],
                },
            ),
            action_schema=adapter.action_schema,
        )
        self.assertEqual(
            action,
            {
                "translation_world_cm": [2.0, 0.0, -1.0],
                "rotation_world_axis_angle_rad": [0.0, 0.0, 0.0],
                "gripper": "close",
            },
        )
        self.assertTrue(
            adapter.request_options(seed=5, budget=128, training=True)["chat_template_kwargs"]["enable_thinking"]
        )

    def test_adapter_rejects_truncated_or_unbounded_actions(self):
        adapter = get_rua_agent_adapter("base-pose-json")
        with self.assertRaisesRegex(InvalidAction, "truncated"):
            adapter.parse_action(
                "{}", finish_reason="length", observation=self.observation(), action_schema=adapter.action_schema
            )

    def test_trainer_message_conversion_preserves_reasoning_and_action(self):
        import base64
        import io
        import tempfile
        from pathlib import Path

        from PIL import Image

        from worldline.learning.formats.messages import normalized_messages
        from worldline.media import MediaStore

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = io.BytesIO()
            Image.new("RGB", (1, 1)).save(output, format="PNG")
            encoded = base64.b64encode(output.getvalue()).decode()
            row = {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}],
                    },
                    {
                        "role": "assistant",
                        "reasoning_content": "align, then descend",
                        "content": '{"translation_world_cm":[0,0,0],"rotation_world_axis_angle_rad":[0,0,0],"gripper":"hold"}',
                    },
                ]
            }
            messages, images = normalized_messages(row, MediaStore(root / "trainer"), source_root=root)
            self.assertIn("<think>align, then descend</think>", messages[1]["content"])
            self.assertIn('"gripper":"hold"', messages[1]["content"])
            self.assertEqual(len(images), 1)
