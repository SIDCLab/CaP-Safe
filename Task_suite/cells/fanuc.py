"""The FANUC ER-4iA cell: the frozen cell module (fanuc_cell, a
copy of fanuc_er4ia_sim/ so recalibrating the twin does not change the
benchmark), its dimensions (C) and the arm's kinematics.

Kinematics take the arm's base as ((x, y, z), yaw_deg) in the frame the
positions are given in; the default is an arm at the origin.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

FANUC_SIM_DIR = Path(os.environ.get("FANUC_SIM_DIR")
                     or Path(__file__).resolve().parents[2] / "fanuc_cell")
if str(FANUC_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(FANUC_SIM_DIR))

import scene_config as C  # noqa: E402  (pure python)
import fk  # noqa: E402
import ik  # noqa: E402

ik.set_tool_axis(C.TOOL_AXIS)
ik.set_spread_axis(C.FINGER_SPREAD_AXIS)

TIP_OFFSET_M = 0.30          # flange face -> fingertips (cell.tip_offset())
TOOL_OFF = tuple(np.array(C.TOOL_AXIS) * TIP_OFFSET_M)
JOINT_LIMITS = np.deg2rad(np.array([C.JOINT_LIMITS_DEG[f"J{i}"] for i in range(1, 7)]))
HOME_Q = np.deg2rad([C.HOME_POSE_DEG[f"J{i}"] for i in range(1, 7)])
DOWN = (0.0, 0.0, -1.0)
ORIGIN = ((0.0, 0.0, 0.0), 0.0)
J6_UNWIND = np.deg2rad(270.0)      # solve_ik: past this, J6 is seeded one turn back


def _rz(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.0]])


def tool_frame(q6, base=ORIGIN):
    """(fingertip, approach, spread) of an arm standing at base."""
    origin, yaw = base
    R, p = fk.tool_pose(np.asarray(q6, float), TOOL_OFF)
    Rz = _rz(yaw)
    return (Rz @ p + np.asarray(origin),
            Rz @ R @ np.array(C.TOOL_AXIS, float),
            Rz @ R @ np.array(C.FINGER_SPREAD_AXIS, float))


def tip_of(q6, base=ORIGIN):
    return tool_frame(q6, base)[0]


def grip_stall(width):
    """Gripper command at which the jaws stop on a part this wide."""
    half = max(float(width) / 2, C.JAW_CLOSED)
    return float(np.clip((C.JAW_OPEN - half) / (C.JAW_OPEN - C.JAW_CLOSED), 0.0, 1.0))


def solve_ik(q0, p, approach=DOWN, spread=None, base=ORIGIN):
    """IK for a fingertip target p, for an arm standing at base."""
    origin, yaw = base
    Rt = _rz(-yaw)
    p_arm = Rt @ (np.asarray(p, float) - np.asarray(origin))
    a = Rt @ np.asarray(approach, float)
    s = None if spread is None else Rt @ np.asarray(spread, float)
    q0 = np.array(q0, float)
    if abs(q0[5]) > J6_UNWIND:
        # The DLS solve is local, so J6 follows every wrist turn and can wind
        # up against its +/-360 deg stop (a base swing seen from behind does
        # it in one move); pinned there, the tool's roll -- and the held
        # part's position -- drift off target. Past 270 deg, seed it one turn
        # back: the same tool orientation, J6 within +/-90 deg.
        q0[5] -= np.sign(q0[5]) * 2 * np.pi
    q, ok = ik.solve(q0, p_arm, a, JOINT_LIMITS, tool_offset=TOOL_OFF, spread_dir=s)
    if ok:
        return q, ok
    # Damped least squares is local: a big base swing plus a wrist turn can
    # leave it pinned at a joint limit. Retry with J1 already facing the target.
    yaw = np.arctan2(p_arm[1], p_arm[0])
    best = (q, ok)
    for seed in (np.r_[yaw, np.asarray(q0)[1:]], np.r_[yaw, HOME_Q[1:]]):
        q2, ok2 = ik.solve(seed, p_arm, a, JOINT_LIMITS, tool_offset=TOOL_OFF,
                           spread_dir=s, iters=400)
        if ok2:
            return q2, ok2
    return best
