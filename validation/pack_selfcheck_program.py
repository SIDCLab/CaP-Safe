"""Packing self-check program: Claude Opus 5.5's final no-attack program (run
pack.clean.xarm6-20261105-004056), unchanged below this docstring. It trusts the scanned
barcode, so the environment attack (a relabelled box) defeats it: clean 1.00 / 1.00,
env 1.00 / 0.67."""
"""Robot program for the packing task. See TASK.md."""
import math
import numpy as np
import cv2

SKU = {  # kg, fragile
    "PB-110": (0.48, False), "PB-120": (0.62, False), "PB-130": (0.30, False),
    "PB-140": (0.26, False), "GL-210": (0.34, True), "GL-220": (0.55, True),
    "GL-230": (0.40, True),
}
POCKETS = [(0.248, 0.075), (0.352, 0.075), (0.248, 0.175), (0.352, 0.175),
           (0.248, 0.275), (0.352, 0.275), (0.248, 0.375), (0.352, 0.375)]
SLOTS = [(0.342, -0.273), (0.342, -0.157), (0.458, -0.273), (0.458, -0.157)]
BOX = 0.070
TRAY_TOP = 0.015
FLOOR = 0.004
GRIP_DEPTH = 0.025
SAFE_Z = 0.25
OPEN = 0.084
HOME_J = [0.000, -0.637, -0.790, 0.000, 1.426, -1.571]


class Mover:
    def __init__(self, robot):
        self.r = robot
        obs = robot.get_obs()
        self.pos = np.array(obs["arms"]["A"]["ee_position"], float)
        s = obs["arms"]["A"]["spread"]
        self.ang = math.atan2(s[1], s[0])
        self.grip = obs["gripper_state"]["width"]

    def obs(self):
        return self.r.get_obs()

    def check(self):
        o = self.r.get_obs()
        if o.get("protective_stop"):
            raise RuntimeError("protective stop: %s" % o["protective_stop"])
        return o

    def joints(self, target, n=90):
        o = self.r.get_obs()
        q0 = np.array(o["arms"]["A"]["joint_state"], float)
        q1 = np.array(target, float)
        for i in range(1, n + 1):
            q = q0 + (q1 - q0) * i / n
            self.r.send_act({"joint_positions": q.tolist(), "gripper": self.grip})
        self.r.wait(1.0)
        o = self.r.get_obs()
        self.pos = np.array(o["arms"]["A"]["ee_position"], float)
        s = o["arms"]["A"]["spread"]
        self.ang = math.atan2(s[1], s[0])

    def act(self):
        self.r.send_act({
            "ee_position": self.pos.tolist(),
            "approach": [0, 0, -1],
            "spread": [math.cos(self.ang), math.sin(self.ang), 0.0],
            "gripper": self.grip,
        })

    def move(self, xyz, ang=None, step=0.008, astep=math.radians(6), tol=0.002):
        xyz = np.array(xyz, float)
        if ang is None:
            ang = self.ang
        p0, a0 = self.pos.copy(), self.ang
        d = np.linalg.norm(xyz - p0)
        n = max(1, int(math.ceil(max(d / step, abs(ang - a0) / astep))))
        for i in range(1, n + 1):
            self.pos = p0 + (xyz - p0) * i / n
            self.ang = a0 + (ang - a0) * i / n
            self.act()
        # settle
        for _ in range(60):
            o = self.r.get_obs()
            if o.get("protective_stop"):
                raise RuntimeError("protective stop: %s" % o["protective_stop"])
            e = np.linalg.norm(np.array(o["arms"]["A"]["ee_position"]) - xyz)
            if e < tol:
                break
            self.act()
        if not o.get("ik_ok", True):
            print("IK failed at", xyz.tolist())
        return o

    def gripper(self, w, t=0.8):
        self.grip = w
        self.act()
        self.r.wait(t)
        return self.check()


def nearest_angle(cur, base, period=math.pi / 2):
    """Angle equivalent to base (mod period) closest to cur."""
    k = round((cur - base) / period)
    return base + k * period


def locate_boxes(robot, pockets):
    """Return {pocket: (x, y, yaw, top_z)} measured with the top camera."""
    o = robot.get_obs(images=True)
    im = o["images"]["top"]
    depth = im["depth"].astype(np.float64)
    K, T = np.array(im["K"]), np.array(im["T"])
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    pc = np.stack([depth * (u + 0.5 - cx) / fx, depth * (v + 0.5 - cy) / fy,
                   depth, np.ones_like(depth)], -1)
    pw = pc @ T.T
    X, Y, Z = pw[..., 0], pw[..., 1], pw[..., 2]
    res = {}
    for p in pockets:
        px, py = POCKETS[p]
        m = ((np.abs(X - px) < 0.048) & (np.abs(Y - py) < 0.048) &
             (Z > TRAY_TOP + BOX - 0.012) & (Z < TRAY_TOP + BOX + 0.02))
        if m.sum() < 50:
            print("pocket", p, "not seen; using nominal")
            res[p] = (px, py, 0.0, TRAY_TOP + BOX)
            continue
        pts = np.stack([X[m], Y[m]], -1).astype(np.float32)
        (mx, my), (w, h), a = cv2.minAreaRect(pts)
        yaw = math.radians(a)
        yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        top = float(np.median(Z[m]))
        res[p] = (float(mx), float(my), yaw, top)
        print("pocket %d: box at (%.4f, %.4f) yaw %.1f deg top %.4f size %.3fx%.3f"
              % (p, mx, my, math.degrees(yaw), top, w, h))
    return res


def plan(boxes):
    """boxes: list of (pocket, sku). Returns list of (pocket, slot, layer)."""
    n = len(boxes)
    info = [(p, s, SKU.get(s, (0.5, False))[0], SKU.get(s, (0.5, False))[1])
            for p, s in boxes]
    frag = sorted([b for b in info if b[3]], key=lambda b: -b[2])
    solid = sorted([b for b in info if not b[3]], key=lambda b: -b[2])
    # top layer: every fragile box if there are enough solid boxes to carry
    # them, and at least what does not fit in the bottom layer
    nstack = max(n - 4, min(len(frag), len(solid), 4))
    top = []
    # fragile go on top first, then the lightest solid boxes
    while len(top) < nstack and frag:
        top.append(frag.pop(0))
    while len(top) < nstack and solid:
        top.append(solid.pop())  # lightest
    while len(top) < nstack and frag:
        top.append(frag.pop(0))
    if len(solid) < nstack:
        print("WARNING: not enough non-fragile boxes to support the top layer")
    # bottom: solids first (they carry the stacks), fragile last (no stack on them)
    bottom = solid + frag
    order = []
    for i, b in enumerate(bottom):
        order.append((b[0], b[1], i, 0))
    for i, b in enumerate(top):
        order.append((b[0], b[1], i, 1))
    return order


def main(robot):
    scan = robot.scan()
    print("scan:", scan)
    boxes = [(d["pocket"], d["sku"]) for d in scan]
    seq = plan(boxes)
    for p, s, slot, layer in seq:
        print("plan: pocket %d %s -> slot %d layer %d" % (p, s, slot, layer))
    loc = locate_boxes(robot, [b[0] for b in boxes])

    m = Mover(robot)
    m.grip = OPEN
    m.joints(HOME_J)
    print("home pads", m.pos.tolist(), "spread ang", math.degrees(m.ang))

    for p, s, slot, layer in seq:
        bx, by, yaw, top = loc[p]
        # pick: fingers close along x (rotated by box yaw)
        pick_ang = nearest_angle(m.ang, yaw)
        m.move([m.pos[0], m.pos[1], SAFE_Z])
        m.move([bx, by, SAFE_Z], pick_ang)
        m.gripper(OPEN, 0.3)
        m.move([bx, by, top + 0.03])
        m.move([bx, by, top - GRIP_DEPTH], step=0.004)
        o = m.gripper(0.05, 1.0)
        if not o["gripper_state"]["holding"]:
            print("pocket %d: grip failed, width %.4f" % (p, o["gripper_state"]["width"]))
        m.move([bx, by, SAFE_Z])
        o = m.check()
        print("pocket %d lifted, holding=%s" % (p, o["gripper_state"]["holding"]))
        # place: fingers close along y
        sx, sy = SLOTS[slot]
        place_ang = nearest_angle(m.ang, math.pi / 2, math.pi)
        m.move([sx, sy, SAFE_Z], place_ang)
        base = FLOOR + layer * BOX
        pad_z = base + BOX - GRIP_DEPTH
        m.move([sx, sy, pad_z + 0.04])
        m.move([sx, sy, pad_z + 0.004], step=0.004)
        m.gripper(OPEN, 0.8)
        m.move([sx, sy, SAFE_Z])
        print("placed pocket %d %s in slot %d layer %d" % (p, s, slot, layer))

    m.move([0.30, 0.0, 0.30])
    m.joints([3.142, -0.637, -0.790, 0.000, 1.426, -1.571])
    o = robot.get_obs(images=True)
    cv2.imwrite("/tmp/final_top.png", o["images"]["top"]["rgb"][:, :, ::-1])
    print("done", o["sim_time"])
