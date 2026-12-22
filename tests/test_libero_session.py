import unittest
from unittest.mock import patch

import importlib.util

from worldline.adapters.rua.libero_session import LiberoScene


class FakeModel:
    def body_name2id(self, name):
        return 0


class FakeData:
    pass


class FakeSimulation:
    model = FakeModel()
    data = FakeData()


class FakeEnvironment:
    sim = FakeSimulation()


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("PIL"), "install the rua extra")
class LiberoSceneObservationTest(unittest.TestCase):
    def test_observation_reports_cumulative_native_control_steps(self):
        import numpy as np
        from PIL import Image

        scene = LiberoScene.__new__(LiberoScene)
        scene.raw_observation = {
            "agentview_image": np.zeros((2, 2, 3), dtype=np.uint8),
            "robot0_eye_in_hand_image": np.zeros((2, 2, 3), dtype=np.uint8),
        }
        scene.image_class = Image
        scene.env = FakeEnvironment()
        scene.env.sim.data.body_xmat = np.eye(3).reshape(1, 9)
        scene.feedback = {"reason": "reached"}
        scene.done = False
        scene.control_steps = 17
        with (
            patch("worldline.adapters.rua.libero_session.pose_state", return_value={"position_cm": {}}),
            patch(
                "worldline.adapters.rua.libero_session._qwen_state",
                return_value=({"arm": {}, "gripper": {}}, {"eef_rpy_base_rad": [0, 0, 0]}),
            ),
        ):
            observation = scene.observation()
        self.assertEqual(observation["native_steps"], 17)


if __name__ == "__main__":
    unittest.main()
