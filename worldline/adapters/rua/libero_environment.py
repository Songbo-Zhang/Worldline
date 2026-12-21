"""Worldline-owned native LIBERO environment backed by an isolated simulator process."""

import json
import os
import subprocess

from worldline.adapters.rua.model import CANONICAL_POSE_SCHEMA
from worldline.contracts import RunResult
from worldline.errors import EnvironmentError, InvalidAction

ENVIRONMENT_VERSION = "worldline.libero.native/1"


class LiberoEnvironment:
    def __init__(self, task, config):
        if config.get("action_contract") != "worldline.rua.pose-action/1":
            raise ValueError("unsupported canonical RUA action contract")
        self.action_contract = config["action_contract"]
        self.source = {**config["source"], "action_contract": config["action_contract"]}
        interpreter = os.environ.get("WORLDLINE_LIBERO_PYTHON")
        if not interpreter:
            raise ValueError("set WORLDLINE_LIBERO_PYTHON to the pinned simulator's Python interpreter")
        self.process = subprocess.Popen(
            [interpreter, "-m", "worldline.adapters.rua.libero_session"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            start = self._call("start", case=self.source["case"], source=self.source)
            self.system_environment = start["environment"]
            self.observation = start["observation"]
            if start.get("instruction") != task.instruction:
                raise ValueError("generated task instruction disagrees with the installed LIBERO benchmark")
        except BaseException:
            self.close()
            raise

    def _call(self, method, **payload):
        try:
            self.process.stdin.write(json.dumps({"method": method, **payload}, allow_nan=False) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise EOFError("simulator closed its response stream")
            reply = json.loads(line)
        except (OSError, EOFError, ValueError) as error:
            raise EnvironmentError(str(error), code="libero.process", retryable=True) from error
        if "error" in reply:
            raise EnvironmentError(reply["error"], code="libero.simulator", retryable=method != "start")
        return reply["result"]

    def spec(self):
        return {
            "domain": "rua",
            "action_schema": CANONICAL_POSE_SCHEMA,
            "model_environment": self.system_environment,
            "action_contract": self.action_contract,
            "capabilities": {"visual_observations": True},
        }

    def execution_info(self):
        return {**self.source, "action_contract": self.action_contract, "verifier": "LIBERO check_success"}

    def observe(self):
        return self.observation

    def step(self, action):
        from worldline.adapters.rua.model import validate_canonical_pose_action

        self.observation = self._call("step", action=validate_canonical_pose_action(action))
        return self.observation

    def reset(self, seed):
        raise InvalidAction("LIBERO requires a new attempt to restore the indexed initial state")

    def verify(self):
        success = int(self._call("verify")["success"])
        return RunResult(
            success,
            {
                "success": success,
                "terminated": int(self.observation["done"]),
                "native_steps": self.observation["native_steps"],
            },
        )

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()
