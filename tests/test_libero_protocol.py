import unittest

from worldline.errors import InvalidAction
from worldline.adapters.rua.libero import parse_control, control_feedback


class LiberoProtocolTest(unittest.TestCase):
    def test_bare_and_fenced_actions_have_identical_semantics(self):
        action = "[0.3,0,-0.1,0,0,0,-1]"
        self.assertEqual(parse_control(action), parse_control(f"```json\n{action}\n```"))
        for invalid in ("[true,0,0,0,0,0,0]", "[NaN,0,0,0,0,0,0]", "[2,0,0,0,0,0,0]", action + action):
            with self.subTest(invalid=invalid), self.assertRaises(InvalidAction):
                parse_control(invalid)

    def test_control_feedback_reports_motion_in_centimeters(self):
        result = control_feedback([0, 0, 1], [0.01, -0.02, 1], 4)
        self.assertEqual(result, {"translation_cm": [1.0, -2.0, 0.0], "control_steps": 4})

    def test_camera_axes_follow_the_delivered_image(self):
        from worldline.adapters.rua.libero import camera_axes

        self.assertEqual(
            camera_axes([0, 0, 1], [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0]),
            {"x": "left", "y": "up"},
        )

    def test_pose_action_validates_units_and_gripper(self):
        from worldline.adapters.rua.libero import parse_pose

        value = '{"dx_cm":4,"dy_cm":0,"dz_cm":-2,"rx_rad":0,"ry_rad":0,"rz_rad":0,"gripper":"hold"}'
        self.assertEqual(parse_pose(value)["dx_cm"], 4)
        with self.assertRaises(InvalidAction):
            parse_pose(value.replace('"hold"', '"toggle"'))

    def test_pose_stop_distinguishes_success_stall_and_budget(self):
        from worldline.adapters.rua.libero import PoseProgress

        progress = PoseProgress(12)
        self.assertIsNone(progress.update(0.001, 0.01, True))
        self.assertEqual(progress.update(0.001, 0.01, True), "reached")
        progress = PoseProgress(12)
        for _ in range(5):
            self.assertIsNone(progress.update(0.1, 0.0, True))
        self.assertEqual(progress.update(0.1, 0.0, True), "stalled")
        self.assertEqual(PoseProgress(1).update(0.1, 0.0, False), "budget")

    def test_reasoning_mode_accepts_only_a_complete_final_action(self):
        from worldline.adapters.rua.libero import parse_pose

        command = '{"dx_cm":2,"dy_cm":0,"dz_cm":0,"rx_rad":0,"ry_rad":0,"rz_rad":0,"gripper":"hold"}'
        block = f"```json\n{command}\n```"
        self.assertEqual(parse_pose("Move right.\n" + block, final_block=True)["dx_cm"], 2)
        for invalid in (command, block + "\nMore", block + "\n" + block, block[:-3]):
            with self.subTest(invalid=invalid), self.assertRaises(InvalidAction):
                parse_pose(invalid, final_block=True)

    def test_pose_translation_uses_named_world_axes(self):
        from worldline.adapters.rua.libero import xyz_cm

        self.assertEqual(xyz_cm([0.12, -0.035, 0.5]), {"x": 12.0, "y": -3.5, "z": 50.0})

    def test_thinking_does_not_select_the_action_format(self):
        from worldline.adapters.rua.libero import pose_request_options

        self.assertEqual(
            pose_request_options(True, "json-object"),
            {
                "chat_template_kwargs": {"enable_thinking": True},
                "response_format": {"type": "json_object"},
            },
        )
        self.assertEqual(
            pose_request_options(False, "final-block"),
            {
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    def test_token_budget_reserves_space_for_the_action(self):
        from worldline.errors import BudgetExceeded
        from worldline.harnesses.pose_budget import completion_limit

        self.assertEqual(completion_limit(1024, 200, 1000, 600), 400)
        self.assertEqual(completion_limit(1024, 200, 1000, 900), 700)
        for context, episode, reason in ((200, 900, "context_tokens"), (1000, 200, "episode_tokens")):
            with self.subTest(reason=reason), self.assertRaisesRegex(BudgetExceeded, reason):
                completion_limit(1024, 200, context, episode)

    def test_episode_usage_includes_prompt_and_completion(self):
        from worldline.harnesses.pose_budget import reported_tokens

        self.assertEqual(reported_tokens({"prompt_tokens": 200, "completion_tokens": 30}), 230)
        self.assertIsNone(reported_tokens({"total_tokens": True}))
        self.assertIsNone(reported_tokens({"prompt_tokens": 200}))

    def test_token_trim_preserves_latest_exchange_and_archive(self):
        from worldline.harnesses.pose_budget import fit_pose_context

        messages = [
            {"role": role, "content": str(i)}
            for i, role in enumerate(("system", "user", "assistant", "user", "assistant", "user"))
        ]
        selected, count, limit = fit_pose_context(messages, lambda rows: (len(rows) * 10, 100), 20, 60, None, trim=True)
        self.assertEqual([m["content"] for m in selected], ["0", "3", "4", "5"])
        self.assertEqual((count, limit, len(messages)), (40, 20, 6))

    def test_training_refuses_held_out_case(self):
        from worldline.harnesses.pose_budget import check_pose_split

        splits = {"train": [["libero_spatial", 2, 30]], "evaluation": [["libero_spatial", 2, 9]]}
        check_pose_split(splits, "train", [("libero_spatial", 2, 30)])
        with self.assertRaises(ValueError):
            check_pose_split(splits, "train", [("libero_spatial", 2, 9)])
        splits["train"].append(splits["evaluation"][0])
        with self.assertRaises(ValueError):
            check_pose_split(splits, "train", [("libero_spatial", 2, 30)])
