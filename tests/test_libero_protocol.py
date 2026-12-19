import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from worldline.adapters.rua.libero import control_feedback, parse_control
from worldline.errors import InvalidAction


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

    def test_native_pose_defaults_match_legacy_and_stable_overrides(self):
        from worldline.adapters.rua.libero import native_pose_limits

        self.assertEqual(native_pose_limits(stable=True), (50, 6))
        self.assertEqual(native_pose_limits(stable=False), (24, None))
        self.assertEqual(native_pose_limits(stable=True, target_steps=35), (35, 6))
        for target in (0, -1, True):
            with self.subTest(target=target), self.assertRaises(ValueError):
                native_pose_limits(stable=True, target_steps=target)

    def test_pose_control_budget_respects_target_and_episode_limits(self):
        from worldline.adapters.rua.libero import pose_control_budget

        self.assertEqual(pose_control_budget(220, 24), 24)
        self.assertEqual(pose_control_budget(220, 50), 50)
        self.assertEqual(pose_control_budget(17, 100), 17)
        for remaining, target in ((0, 24), (10, 0), (10, -1), (10, True)):
            with self.subTest(remaining=remaining, target=target), self.assertRaises(ValueError):
                pose_control_budget(remaining, target)

    def test_stable_pose_waits_for_gripper_command(self):
        from worldline.adapters.rua.libero import panda_gripper_state

        self.assertEqual(panda_gripper_state("close", 0.5, 0.03, 0.0), "moving")
        self.assertEqual(panda_gripper_state("open", 1.0, 0.03, 0.004), "moving")
        self.assertEqual(panda_gripper_state("open", 1.0, 0.03, 0.0), "blocked")
        self.assertEqual(panda_gripper_state("close", -1.0, 0.03, 0.0), "complete")
        self.assertEqual(panda_gripper_state("open", 1.0, 0.079, 0.003), "complete")
        self.assertEqual(panda_gripper_state("hold", 0.0, 0.03, 0.0), "complete")

    def test_full_inertia_uses_the_controller_supported_switch(self):
        from worldline.adapters.rua.libero import use_full_osc_inertia

        controller = SimpleNamespace(uncoupling=True)
        use_full_osc_inertia(controller)
        self.assertIs(controller.uncoupling, False)
        with self.assertRaisesRegex(ValueError, "OSC inertia"):
            use_full_osc_inertia(SimpleNamespace())

    def test_settling_progress_stops_pushing_before_returning(self):
        from worldline.adapters.rua.libero import SettlingPoseProgress

        progress = SettlingPoseProgress(12)
        self.assertIsNone(progress.update(0.03, 0.1, False, gripper_complete=True))
        for _ in range(5):
            self.assertIsNone(progress.update(0.03, 0.1, False, gripper_complete=True))
        self.assertEqual(progress.update(0.03, 0.1, False, gripper_complete=True), "brake")
        self.assertIsNone(progress.update(0.03, 0.1, True, gripper_complete=False))
        self.assertEqual(progress.update(0.03, 0.1, True, gripper_complete=True), "stalled")
        self.assertEqual(
            SettlingPoseProgress(1).update(0.03, 0.1, False, gripper_complete=True),
            "budget",
        )

    def test_compact_feedback_preserves_diagnostics_and_field_order(self):
        from worldline.adapters.rua.libero import compact_pose_feedback

        feedback = {
            "translation_cm": [1, 0, 0],
            "control_steps": 12,
            "actual_pose": {"gripper_width_cm": 3},
            "position_error_cm": 0.4,
            "rotation_error_rad": 0.02,
            "gripper": {"command": "open", "width_cm": 3, "width_change_cm": 2, "qpos": [0.015, -0.015]},
            "reason": "gripper_blocked",
            "goal_position_cm": {"x": 20},
        }
        compact = compact_pose_feedback(feedback)
        self.assertEqual(list(compact), list(feedback)[:-1])
        self.assertEqual(compact["reason"], "stopped")
        self.assertNotIn("qpos", compact["gripper"])
        self.assertEqual(feedback["reason"], "gripper_blocked")
        self.assertIn("qpos", feedback["gripper"])

    def test_base_origin_feedback_keeps_world_frame_diagnostics(self):
        from worldline.adapters.rua.turborua import base_origin_feedback

        feedback = {
            "actual_pose": {"position_cm": {"x": 1, "y": 2, "z": 3}},
            "goal_position_cm": {"x": 4.002, "y": -3.0, "z": 5.0},
            "remaining_translation_cm": {"x": 3, "y": -5, "z": 2},
        }
        state = {"position_cm": {"x": 11, "y": 2, "z": 3}}
        transformed = base_origin_feedback(feedback, state, [-0.100004, 0, 0])
        self.assertEqual(transformed["actual_pose"], state)
        self.assertEqual(transformed["goal_position_cm"], {"x": 14.002, "y": -3.0, "z": 5.0})
        self.assertEqual(transformed["remaining_translation_cm"], feedback["remaining_translation_cm"])
        self.assertEqual(feedback["actual_pose"]["position_cm"]["x"], 1)

    def test_execution_profile_distinguishes_settings_but_not_model(self):
        from worldline.adapters.rua.libero import execution_profile_id

        plan = {"protocol": "pose", "pose_step_limit": 50, "osc_full_inertia": False, "model": "teacher"}
        initial = execution_profile_id(plan)
        self.assertEqual(initial, execution_profile_id({**plan, "model": "student", "trace_control": True}))
        for key, value in (("pose_step_limit", 24), ("osc_full_inertia", True), ("motion_stall_steps", 8)):
            with self.subTest(key=key):
                self.assertNotEqual(initial, execution_profile_id({**plan, key: value}))

    def test_control_contact_diagnostics_record_named_pairs(self):
        from worldline.adapters.rua.libero import control_contacts

        sim = SimpleNamespace(
            data=SimpleNamespace(ncon=1, contact=[SimpleNamespace(geom1=1, geom2=2, dist=-0.002)]),
            model=SimpleNamespace(geom_id2name={1: "finger", 2: None}.get),
        )
        self.assertEqual(
            control_contacts(sim),
            [{"geom1": "finger", "geom2": None, "geom1_id": 1, "geom2_id": 2, "distance_m": -0.002}],
        )
        sim.data.ncon = 0
        self.assertEqual(control_contacts(sim), [])

    def test_reference_verdict_requires_a_trusted_terminal_record(self):
        from examples.integrations.libero.reference_batch import reference_verdict

        action = {"action": {"gripper": "hold"}}
        for rows, status in (([action], 1), ([action, {"success": False}], 2), ([action, {"success": True}], 1)):
            with self.subTest(rows=rows, status=status), self.assertRaises(ValueError):
                reference_verdict(rows, status)
        self.assertFalse(reference_verdict([action, {"success": False}], 1))
        self.assertTrue(reference_verdict([action, {"success": True}], 0))

    def test_control_replay_rejects_missing_and_out_of_range_commands(self):
        from examples.integrations.libero.replay_control import recorded_ticks
        from worldline.adapters.rua.libero import STABLE_POSE_PROTOCOL

        plan = {
            "protocol": STABLE_POSE_PROTOCOL,
            "trace_control": True,
            "pose_step_limit": 50,
            "policy_step_limit": 220,
        }
        result = {"policy_steps": 1}
        turn = {"turn": 0, "feedback": {"control_steps": 1}, "control_trace": [{"step": 1, "action": [0] * 7}]}
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            trace.write_text(json.dumps(turn))
            self.assertEqual(len(recorded_ticks(trace, result, plan)), 1)
            turn["control_trace"][0]["action"][0] = 2
            trace.write_text(json.dumps(turn))
            with self.assertRaisesRegex(ValueError, "invalid recorded action"):
                recorded_ticks(trace, result, plan)
            turn["control_trace"].clear()
            trace.write_text(json.dumps(turn))
            with self.assertRaisesRegex(ValueError, "inconsistent control-step accounting"):
                recorded_ticks(trace, result, plan)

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
