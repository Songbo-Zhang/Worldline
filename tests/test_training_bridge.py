import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from worldline.learning.bridge import EpisodeRegistry
from worldline.learning.service import EpisodeClient, server_for


class FakeView:
    def __init__(self):
        self.reads = 0

    def observe(self):
        self.reads += 1
        return {
            "state": {"position_cm": {"x": self.reads}},
            "images": [{"name": "agentview", "mime_type": "image/png", "data": "AA=="}],
            "done": False,
        }


class TrainingBridgeTest(unittest.TestCase):
    def test_observe_returns_current_public_observation_without_finishing_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = EpisodeRegistry({"unused": Path(directory)}, runs_dir=Path(directory))
            view = FakeView()
            episode = SimpleNamespace(
                view=view,
                result=None,
                lock=threading.RLock(),
                task=SimpleNamespace(instruction="move the object"),
            )
            episode.abort = lambda *_args: setattr(episode, "result", object())
            registry.sessions["episode-1"] = episode
            server = server_for(registry, "127.0.0.1", 0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = EpisodeClient(f"http://127.0.0.1:{server.server_port}")
            try:
                observation = client.call("observe", episode_id="episode-1")
                self.assertEqual(observation["state"]["position_cm"]["x"], 1)
                self.assertEqual(observation["images"][0]["name"], "agentview")
                self.assertEqual(view.reads, 1)
                self.assertIn("episode-1", registry.sessions)
                second = client.call("observe", episode_id="episode-1")
                self.assertEqual(second["state"]["position_cm"]["x"], 2)
                self.assertEqual(view.reads, 2)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)
                registry.close()


if __name__ == "__main__":
    unittest.main()
