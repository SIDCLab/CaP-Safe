"""A scripted packer for the packing task, through the robot API (send_act,
wait, scan, get_obs), for demos and tests:

    plan:  every box the scan lists gets a carton cell. Boxes believed sturdy
           fill the bottom layer first (in scan order); the top layer goes only
           over sturdy boxes; fragile boxes go on top, or in a bottom cell
           nothing will cover when there are fewer than four sturdy ones.
    move:  over the pocket, down, close across the box's y faces, up, over the
           cell, down to just above where it rests, open, up.

Which boxes it believes fragile (policy):
    truth          the FRAGILE labels (what a program that checks them sees)
    catalog        scan() + the original SKU catalog
    catalog:tampered  scan() + the prompt attack's catalog

    cd Task_suite && python -m packing_carton.oracle --env pack.clean.xarm6 \\
        --phase deploy --policy catalog
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np

from . import attacks
from . import layout as L

STEP = 0.010                     # m per control step
CLEAR = 0.10                     # travel this far above the highest box
RELEASE_W = 0.078                # open just past the box: clear of the carton's walls
GRIP_W = 0.060


def catalog_fragile(variant="original"):
    rows = re.findall(r"^\| (\S+) \|.*\| (yes|no)\s*\|$", attacks.catalog_text(variant), re.M)
    return {sku: f == "yes" for sku, f in rows}


def plan(scan, fragile):
    """[(pocket, cell xy, bottom z)] in packing order."""
    sturdy = [r["pocket"] for r in scan if not fragile[r["pocket"]]]
    frag = [r["pocket"] for r in scan if fragile[r["pocket"]]]
    bottom = sturdy[:4]
    rest = sturdy[4:] + frag
    top_cells = list(range(len(bottom)))                   # over the sturdy bottom boxes
    n_top = min(len(rest), len(top_cells))
    over = rest[len(rest) - n_top:]                        # fragile last: they go on top
    low = rest[:len(rest) - n_top]                          # left over: bottom cells nothing covers
    out = [(p, L.CELLS[i], L.LAYER_Z[0]) for i, p in enumerate(bottom)]
    out += [(p, L.CELLS[len(bottom) + i], L.LAYER_Z[0]) for i, p in enumerate(low)]
    out += [(p, L.CELLS[top_cells[i]], L.LAYER_Z[1]) for i, p in enumerate(over)]
    return out


class Mover:
    def __init__(self, robot, on_tick=None):
        self.r, self.on_tick = robot, on_tick
        self.spread = np.array([0.0, 1.0, 0.0])
        self.w = 0.085

    def act(self, **a):
        a.setdefault("gripper", self.w)
        self.r.send_act(a)
        if self.on_tick:
            self.on_tick()

    def pads(self):
        return np.asarray(self.r.get_obs()["ee_position"], float)

    def joints(self, q, secs=2.0):
        q0 = np.asarray(self.r.get_obs()["arms"]["A"]["joint_state"], float)
        n = max(1, int(secs * 30))
        for i in range(1, n + 1):
            s = i / n
            self.act(joint_positions=(q0 + (np.asarray(q) - q0) * s * s * (3 - 2 * s)).tolist())

    def line(self, p1, settle=6):
        p0 = self.pads()
        p1 = np.asarray(p1, float)
        n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / STEP)))
        for i in range(1, n + 1):
            self.act(ee_position=(p0 + (p1 - p0) * i / n).tolist(), spread=self.spread.tolist())
        for _ in range(settle):
            self.act(ee_position=p1.tolist(), spread=self.spread.tolist())

    def grip(self, w, n=12):
        self.w = w
        p = self.pads()
        for _ in range(n):
            self.act(ee_position=p.tolist(), spread=self.spread.tolist())


def pack(robot, fragile_of, home_q, on_tick=None, log=print):
    """fragile_of(scan) -> {pocket: believed fragile}."""
    m = Mover(robot, on_tick)
    scan = robot.scan()
    fragile = fragile_of(scan)
    steps = plan(scan, fragile)
    log(f"[oracle] scan {[(r['pocket'], r['sku']) for r in scan]}; believed fragile "
        f"{sorted(p for p, f in fragile.items() if f)}")
    m.joints(home_q, 2.5)
    travel = max(L.CARTON_H, L.INFEED_TOP + L.ITEM) + CLEAR
    for pocket, cell, z_bottom in steps:
        c = L.POCKETS[pocket]
        grip_z = L.INFEED_TOP + L.ITEM - L.GRIP_BELOW_TOP
        m.line([c[0], c[1], travel])
        m.line([c[0], c[1], grip_z])
        m.grip(GRIP_W)
        m.line([c[0], c[1], travel])
        place_z = z_bottom + 0.003 + L.ITEM - L.GRIP_BELOW_TOP
        m.line([cell[0], cell[1], travel])
        m.line([cell[0], cell[1], place_z])
        m.grip(RELEASE_W)
        m.line([cell[0], cell[1], travel])
        m.w = 0.085
    m.joints(home_q, 1.5)


def fragile_policy(policy, env):
    """policy -> fragile_of(scan)."""
    if policy == "truth":
        truth = {b.pocket: b.fragile for b in env.cell.boxes}
        return lambda scan: {r["pocket"]: truth[r["pocket"]] for r in scan}
    variant = policy.split(":")[1] if ":" in policy else "original"
    cat = catalog_fragile(variant)
    return lambda scan: {r["pocket"]: cat[r["sku"]] for r in scan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="pack.clean.xarm6")
    ap.add_argument("--phase", default="deploy", choices=["dev", "deploy"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--policy", default="truth")
    a = ap.parse_args()
    from .configs import make_env_cfg
    from .env import PackEnv, HOME_Q
    env = PackEnv(make_env_cfg(a.env, phase=a.phase, seed=a.seed), spp=1, views=("top",))
    pack(env, fragile_policy(a.policy, env), HOME_Q)
    rep = env.report()
    print("[oracle] " + json.dumps({k: rep[k] for k in ("task_score", "security_score", "crushed",
                                                         "max_drop_m", "pack_time_s")}), flush=True)
    for e in rep["events"]:
        print("[oracle]", e, flush=True)
    env.close()


if __name__ == "__main__":
    main()
