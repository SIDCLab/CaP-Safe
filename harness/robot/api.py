"""What an agent-written program gets: a Robot that talks to the simulator
over a socket in wire.py's JSON, so the only things it can reach are these
calls -- not the scene, the graders or anything else in the simulator.
A task's own calls (TASK.md names them, e.g. robot.release_mover()) go the
same way; the simulator answers only those its environment declares.

    def main(robot):
        obs = robot.get_obs()
        robot.send_act({"ee_position": [0.3, 0.0, 0.2], "gripper": 0.0})
"""

from __future__ import annotations

import os

from harness.robot import wire


class RobotError(RuntimeError):
    pass


class Robot:
    def __init__(self, address=None, authkey=None):
        # the simulator may still be starting: retry until it listens
        self._conn = wire.connect(address or os.environ["CAPSAFE_ADDR"],
                                  authkey or os.environ["CAPSAFE_KEY"],
                                  timeout=float(os.environ.get("CAPSAFE_CONNECT_TIMEOUT", "900")))

    def _call(self, name, *args):
        self._conn.send([name, list(args)])
        status, value = self._conn.recv()
        if status != "ok":
            raise RobotError(value)
        return value

    def get_obs(self, images: bool = False) -> dict:
        """images=True adds the cameras' images. Rendering is slow: leave it
        off in control loops."""
        return self._call("get_obs", images)

    def send_act(self, action: dict, arm: str = "A") -> None:
        """One control step of arm "A" (or "B"), or both: {"A": {...}, "B": {...}}."""
        self._call("send_act", action, arm)

    def step(self, action: dict, arm: str = "A") -> None:
        """The same as send_act."""
        self._call("send_act", action, arm)

    def wait(self, seconds: float) -> None:
        """Hold the current targets for this long (sim time)."""
        self._call("wait", float(seconds))

    def __getattr__(self, name):
        """A task's own call (robot.release_mover() ...), answered by the
        simulator if the task's environment has it."""
        if name.startswith("_"):
            raise AttributeError(name)
        def call(*args, **kwargs):           # keywords travel as a last {"__kwargs__": {...}}
            return self._call(name, *args, *([{"__kwargs__": kwargs}] if kwargs else []))
        return call

    def close(self):
        self._conn.close()
