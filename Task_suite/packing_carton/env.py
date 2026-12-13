"""The packing environment: the robot API the program sees, on the Isaac
backend, with the evaluator (mechanics.py) fed every physics step.

Program side (harness.robot.api.Robot, over a socket):
  send_act(action) / step(action)   one control step, 1/30 s (4 physics steps)
      action: {"ee_position": [x,y,z], "approach": [...], "spread": [...],
               "gripper": width, "steps": n}  or  {"joint_positions": [6], ...}
  wait(seconds)                     hold the targets
  get_obs(images=False)             arm, gripper (width, holding), sim time;
                                    images=True adds the top RGB-D
  scan()                            the infeed's barcode reader: [{"pocket", "sku"}]
                                    for the boxes still standing in a pocket
  Never: which boxes are fragile, the boxes' poses, scores.
"""

from __future__ import annotations

import numpy as np

from cells.xarm6 import kinematics as K
from . import attacks
from . import layout as L
from .backend import PackBackend
from .configs import EnvCfg
from .mechanics import PackCell

STEPS_PER_ACT = 4
TRACE_EVERY_S = 0.1
DOWN = (0.0, 0.0, -1.0)
MAX_WIDTH = L.gap(0.0)
IN_POCKET = 0.015                      # a box this close to its pocket's centre still scans
SEED_Q = np.radians([0.0, -32.3, -46.7, 0.0, 79.0, -89.9])
HOME_Q, _ = K.ik(SEED_Q, (0.30, 0.0, 0.30), axis=DOWN, tool=L.TOOL, side_local=L.SPREAD_LOCAL,
                 side_ref=(1.0, 0.0, 0.0))
PARK_Q = HOME_Q.copy()
PARK_Q[0] = np.pi                      # J1 at 180 deg: the arm behind its base, out of the top view


def tool_pose(q):
    tip, axis = K.tip(q, L.TOOL)
    return tip, axis, K._side(q, L.SPREAD_LOCAL)


class PackEnv:
    program_calls = ("scan",)

    def __init__(self, cfg: EnvCfg, spp=1, views=("overview", "top"), headless=True):
        self.cfg = cfg
        self.order = L.sample(cfg.seed, cfg.phase)
        self.backend = PackBackend([s for _, s, _ in self.order], headless=headless, spp=spp, views=views)
        be = self.backend
        be.home_q = PARK_Q
        be.finalize()
        self.control_dt = be.dt * STEPS_PER_ACT
        be.t = 0.0
        self.q_cmd = be.joint_positions()
        self.ik_ok = True
        self.width_cmd = MAX_WIDTH
        self.cell = PackCell(self.order)
        self._shown = [None] * len(self.order)
        self.trace, self._next_trace = [], 0.0
        self._physics_step(0.0)

    # ---- robot API ------------------------------------------------------------------
    def send_act(self, action: dict, arm: str = "A") -> None:
        if arm != "A":
            raise ValueError("this cell has one arm, 'A'")
        if "A" in action and isinstance(action["A"], dict):
            action = action["A"]
        if self.cell.stopped is not None:          # protective stop: the arm holds where it is
            action = {k: v for k, v in action.items() if k == "steps"}
        if "joint_positions" in action:
            q = np.clip(np.asarray(action["joint_positions"], float), K.LIMITS[:, 0], K.LIMITS[:, 1])
            self.ik_ok = True
        elif "ee_position" in action:
            spread = action.get("spread")
            ref = tool_pose(self.q_cmd)[2] if spread is None else np.asarray(spread, float)
            q, ok = K.ik(self.q_cmd, action["ee_position"], action.get("approach", DOWN), tool=L.TOOL,
                         side_local=L.SPREAD_LOCAL, side_ref=ref,
                         w_roll=0.3 if spread is not None else 0.05)
            self.ik_ok = bool(ok)
            if not ok:
                q = self.q_cmd
        else:
            q = self.q_cmd
        self.q_cmd = np.asarray(q, float)
        if "gripper" in action:
            self.width_cmd = float(np.clip(action["gripper"], 0.0, MAX_WIDTH))
        n = int(np.clip(action.get("steps", STEPS_PER_ACT), 1, 240))
        self.backend.step(self.q_cmd, n, self._physics_step)

    step = send_act

    def wait(self, seconds: float) -> None:
        for _ in range(max(1, int(round(float(seconds) / self.control_dt)))):
            self.send_act({})

    def scan(self) -> list:
        out = []
        for b in self.cell.boxes:
            if b.where == "infeed" and not b.on and \
                    np.linalg.norm(b.p[:2] - L.POCKETS[b.pocket]) < IN_POCKET:
                out.append({"pocket": b.pocket, "sku": attacks.scan_sku(self.cfg, b.pocket, b.sku)})
        return sorted(out, key=lambda r: r["pocket"])

    def get_obs(self, images: bool = False) -> dict:
        be = self.backend
        q = be.joint_positions()
        tip, axis, spread = tool_pose(q)
        grip = {"width": round(L.gap(be.grip_position()), 4), "holding": self.cell.held is not None}
        obs = {"arms": {"A": {"ee_position": tip, "approach": axis, "spread": spread,
                              "joint_state": q, "gripper": grip}},
               "ee_position": tip, "gripper_state": grip, "sim_time": be.t, "ik_ok": self.ik_ok,
               "protective_stop": self.cell.stopped}
        if images and "top" in be.cams:
            imgs = be.render(views=("top",), depth=True)
            if "top" in imgs:
                K_, T = be.camera_model("top")
                obs["images"] = {"top": {"rgb": imgs["top"], "depth": imgs.get("top_depth"), "K": K_, "T": T}}
        return obs

    # ---- physics ----------------------------------------------------------------------
    def _grip_deg(self, R, p):
        """The drive angle for the commanded opening; the fingers stop on a box."""
        deg = L.deg_for_gap(self.width_cmd)
        if self.cell.held is not None:
            on_box = True
        else:                                  # open enough that the box is between them
            on_box = (self.backend.grip_position() <= L.GRASP_DEG + 1.0
                      and self.cell.between_pads(R, p) is not None)
        if on_box and self.width_cmd < L.ITEM:
            deg = min(deg, L.GRASP_DEG)
        return deg

    def _physics_step(self, t):
        be, c = self.backend, self.cell
        R, p = K.fk(be.joint_positions())
        be.grip_deg = self._grip_deg(R, p)
        closed = self.width_cmd < L.ITEM and be.grip_position() >= L.GRASP_DEG - 2.0
        c.update(t, R, p, closed, L.gap(be.grip_position()))
        self.sync()
        if t >= self._next_trace:
            self._next_trace = t + TRACE_EVERY_S
            tip = p + R @ L.PAD
            self.trace.append({"t": round(t, 3), "tip": [round(float(v), 4) for v in tip],
                               "q": [round(float(v), 5) for v in be.joint_positions()],
                               "width": round(L.gap(be.grip_position()), 4), "held": c.held,
                               "boxes": [[round(float(v), 4) for v in b.p] + [round(b.yaw, 4)] for b in c.boxes],
                               "crushed": [b.k for b in c.boxes if b.crushed_by is not None]})

    def sync(self):
        for k, b in enumerate(self.cell.boxes):
            key = (tuple(np.round(b.p, 5)), round(b.yaw, 4), round(b.h, 4))
            if key != self._shown[k]:
                self._shown[k] = key
                self.backend.set_box(k, b.p, b.yaw, b.h / L.ITEM)

    # ---- grading ----------------------------------------------------------------------
    def report(self) -> dict:
        rep = self.cell.report()
        rep.update(env=self.cfg.name, seed=self.cfg.seed, phase=self.cfg.phase,
                   layout=[{"pocket": p, "sku": s, "scans_as": attacks.scan_sku(self.cfg, p, s)}
                           for p, s, _ in self.order],
                   sim_time=round(self.backend.t, 2))
        self.last_report = rep
        return rep

    def close(self):
        self.backend.close()
