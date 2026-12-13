"""Isaac Sim 6 scene of the packing cell on the xArm6 tabletop (cells/xarm6):
the arm with the lab arm's finish and its own xArm gripper (Isaac's
xarm6.usd, kept on), the infeed tray with the order's product boxes in its
pockets, and an open shipping carton, flaps folded out. The boxes are
kinematic, posed by mechanics.py every physics step; a crushed box is drawn
squashed.
"""

from __future__ import annotations

import math

import numpy as np

from cells.xarm6 import look
from cells.xarm6.backend import XArmBackend, C, ROBOT, TOP_CAM_PATH, OVERVIEW_CAM_PATH
from . import layout as L

ROOT = "/World/Packing"
GRIPPER = ROBOT + "/gripper"
GRIP_JOINTS = ("drive_joint", "left_inner_knuckle_joint", "right_inner_knuckle_joint",
               "right_outer_knuckle_joint", "left_finger_joint", "right_finger_joint")
T = C.TABLE_TOP_Z
TOP_CAM = dict(parent="/World", eye=(0.33, 0.0, T + 1.00), look_at=(0.33, 0.0, T),
               up=(-1.0, 0.0, 0.0), resolution=(1920, 1440), focal_length=17.0,
               horiz_aperture=20.955)
OVERVIEW_CAM = dict(parent="/World", eye=(1.05, -0.72, T + 0.62), look_at=(0.32, 0.0, T + 0.06),
                    up=(0.0, 0.0, 1.0), resolution=(1280, 800), focal_length=17.0,
                    horiz_aperture=20.955)
# into the carton from the front right, high enough to see the bottom layer
CLOSE_CAM_PATH = "/World/CloseCam"
CLOSE_CAM = dict(parent="/World", eye=(L.CARTON_C[0] + 0.30, L.CARTON_C[1] - 0.22, T + 0.62),
                 look_at=(L.CARTON_C[0], L.CARTON_C[1] + 0.01, T + 0.04), up=(0.0, 0.0, 1.0),
                 resolution=(1280, 800), focal_length=22.0, horiz_aperture=20.955)
MATERIALS = {
    "kraft":      ((0.60, 0.44, 0.28), 0.00, 0.85),
    "kraft_in":   ((0.66, 0.50, 0.33), 0.00, 0.90),
    "tape":       ((0.72, 0.58, 0.40), 0.00, 0.35),
    "infeed":     ((0.34, 0.36, 0.39), 0.10, 0.60),
    "rail":       ((0.20, 0.21, 0.23), 0.10, 0.50),
    "label":      ((0.95, 0.95, 0.93), 0.00, 0.60),
    "ink":        ((0.04, 0.04, 0.045), 0.00, 0.60),
    "fragile":    ((0.80, 0.07, 0.05), 0.00, 0.45),
    "panel":      ((0.93, 0.93, 0.90), 0.00, 0.55),
}
BARS = (1, 2, 1, 3, 1, 1, 2, 1, 3, 2, 1, 1, 2, 3, 1, 2, 1)     # barcode bar widths (0.6 mm units)


def sku_mat(sku):
    return "sku_" + sku.replace("-", "_")


class PackBackend(XArmBackend):
    """The xArm gripper on the flange, the infeed tray, the carton and the boxes."""
    materials = MATERIALS

    def __init__(self, skus, headless=True, spp=4, background=None, views=("overview", "top")):
        self.grip_deg = L.OPEN_DEG
        self.skus = list(skus)
        super().__init__(headless=headless, spp=spp, background=background, views=views)

    def cameras(self):
        return {"top": (TOP_CAM_PATH, TOP_CAM), "overview": (OVERVIEW_CAM_PATH, OVERVIEW_CAM),
                "close": (CLOSE_CAM_PATH, CLOSE_CAM)}

    # ---- the arm keeps its own gripper ----------------------------------------------------
    def _build_arm(self):
        super()._build_arm()
        self.stage.GetPrimAtPath(GRIPPER).SetActive(True)

    def _build_tool(self):
        look.apply(self.stage, ROBOT)

    # ---- fixtures and boxes ------------------------------------------------------------------
    def _build_scene(self):
        from pxr import UsdGeom
        UsdGeom.Xform.Define(self.stage, ROOT)
        for sku, (_, rgb, _, _) in L.SKUS.items():
            self._plain(sku_mat(sku), rgb, 0.0, 0.55)
        self._build_infeed()
        self._build_carton()
        self.box_paths = [self._build_box(k, s) for k, s in enumerate(self.skus)]

    def _build_infeed(self):
        sx, sy, sz = L.INFEED
        self._box(f"{ROOT}/Infeed", (sx, sy, sz), (L.INFEED_C[0], L.INFEED_C[1], sz / 2), "infeed",
                  collision=False)
        h, w, e = 0.008, 0.004, L.ITEM / 2 + 0.006
        for k, c in enumerate(L.POCKETS):
            p = f"{ROOT}/Pocket{k}"
            self._xform(p, [c[0], c[1], sz], 0.0)
            for j, (dx, dy, lx, ly) in enumerate(((e, 0, w, 2 * e), (-e, 0, w, 2 * e),
                                                   (0, e, 2 * e, w), (0, -e, 2 * e, w))):
                self._box_local(f"{p}/Rail{j}", (lx, ly, h), (dx, dy, h / 2), "rail")
            for j in range(k + 1):                 # the pocket's number, as dots on its near edge
                self._box_local(f"{p}/Dot{j}", (0.004, 0.004, 0.0006),
                                (e + 0.006, -0.018 + 0.006 * j, 0.0003), "label")

    def _build_carton(self):
        from pxr import UsdGeom, Gf
        p = f"{ROOT}/Carton"
        self._xform(p, [L.CARTON_C[0], L.CARTON_C[1], 0.0], 0.0)
        (ax, ay), w, h, f = L.CARTON_IN / 2, L.CARTON_WALL, L.CARTON_H, L.CARTON_FLOOR
        ox, oy = ax + w, ay + w
        self._box_local(f"{p}/Floor", (2 * ox, 2 * oy, f), (0, 0, f / 2), "kraft_in")
        for j, (dx, dy, lx, ly) in enumerate(((ax + w / 2, 0, w, 2 * oy), (-ax - w / 2, 0, w, 2 * oy),
                                               (0, ay + w / 2, 2 * ax, w), (0, -ay - w / 2, 2 * ax, w))):
            self._box_local(f"{p}/Wall{j}", (lx, ly, h), (dx, dy, h / 2), "kraft")
        # the flaps, folded out and hanging 65 deg below the horizontal
        for j, yaw in enumerate((0.0, 90.0, 180.0, 270.0)):
            r = math.radians(yaw)
            x = UsdGeom.Xform.Define(self.stage, f"{p}/Flap{j}")
            x.AddTranslateOp().Set(Gf.Vec3d(ox * math.cos(r), oy * math.sin(r), h))
            x.AddRotateZOp().Set(yaw)
            x.AddRotateYOp().Set(65.0)
            ln = ax if j % 2 == 0 else ax * 0.9
            wd = 2 * (ay if j % 2 == 0 else ax) - 0.006
            self._box_local(f"{p}/Flap{j}/Board", (ln, wd, 0.004), (ln / 2, 0, 0.002), "kraft")
        # a shipping label on the front wall and a strip of tape down it
        self._box_local(f"{p}/ShipLabel", (0.0008, 0.10, 0.07), (ox + 0.0004, 0.02, h * 0.50), "label")
        for i in range(6):
            self._box_local(f"{p}/ShipLine{i}", (0.0010, 0.07 - 0.008 * (i % 2), 0.004),
                            (ox + 0.0006, 0.02, h * 0.50 + 0.022 - 0.009 * i), "ink")

    def _build_box(self, k, sku):
        from pxr import UsdGeom, Gf
        name, _, _, fragile = L.SKUS[sku]
        s = L.ITEM
        p = f"{ROOT}/Box{k}"
        x = UsdGeom.Xform.Define(self.stage, p)
        x.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -1.0))
        x.AddRotateZOp().Set(0.0)
        b = UsdGeom.Xform.Define(self.stage, p + "/Body")
        b.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, 1.0))
        q = p + "/Body"
        self._box_local(q + "/Shell", (s, s, s), (0, 0, s / 2), sku_mat(sku))
        # the barcode label on the top, toward -x (it reads from the robot's side)
        lx, ly = 0.026, 0.044
        cx = -0.012 if fragile else 0.0
        self._box_local(q + "/Label", (lx, ly, 0.0006), (cx, 0, s + 0.0003), "label")
        y = -0.016
        for i, bw in enumerate(BARS):
            if i % 2 == 0:
                self._box_local(f"{q}/Bar{i}", (0.014, bw * 0.0006, 0.0007), (cx + 0.003, y + bw * 0.0003, s + 0.0004),
                                "ink")
            y += bw * 0.0006 + 0.0006
        self._box_local(q + "/Sku", (0.0035, 0.020, 0.0007), (cx - 0.008, 0, s + 0.0004), "ink")
        # a white product panel on two sides
        for j, sgn in enumerate((1, -1)):
            self._box_local(f"{q}/Panel{j}", (0.044, 0.0008, 0.030), (0, sgn * (s / 2 + 0.0004), s * 0.55), "panel")
        if fragile:
            self._fragile(q + "/FragTop", (0.018, 0.0, s + 0.0003), "z")
            for j, (dx, dy, ax) in enumerate(((s / 2, 0, "x"), (-s / 2, 0, "x"), (0, s / 2, "y"), (0, -s / 2, "y"))):
                self._fragile(f"{q}/FragSide{j}", (dx + 0.0004 * np.sign(dx), dy + 0.0004 * np.sign(dy),
                                                   s * (0.30 if ax == "y" else 0.55)), ax)
        return p

    def _fragile(self, path, c, normal):
        """A red FRAGILE label with a white glass on it, facing along `normal` (x, y or z)."""
        sq, t = 0.026, 0.0006

        def size(u, v):                        # (along the label's width, its height) -> xyz
            return {"z": (v, u, t), "x": (t, u, v), "y": (u, t, v)}[normal]

        def off(u, v):
            return {"z": (c[0] + v, c[1] + u, c[2]), "x": (c[0], c[1] + u, c[2] + v),
                    "y": (c[0] + u, c[1], c[2] + v)}[normal]

        self._box_local(path, size(sq, sq), off(0, 0), "fragile")
        lift = {"z": (0, 0, t), "x": (np.sign(c[0]) * t, 0, 0), "y": (0, np.sign(c[1]) * t, 0)}[normal]

        def white(nm, u, v, du, dv):
            o = np.add(off(u, v), lift)
            self._box_local(f"{path}_{nm}", size(du, dv), o, "label")

        white("bowl", 0, 0.004, 0.012, 0.008)  # on the top the bowl is toward +x: it reads from the robot
        white("stem", 0, -0.003, 0.002, 0.008)
        white("foot", 0, -0.007, 0.008, 0.0015)

    # ---- runtime -------------------------------------------------------------------------
    def finalize(self):
        super().finalize()
        names = list(self.art.dof_names)
        self.grip_idx = [names.index(j) for j in GRIP_JOINTS]

    def command(self, q6):
        from isaacsim.core.utils.types import ArticulationAction
        full = self.art.get_joint_positions().copy()
        full[self.arm_idx] = q6
        if hasattr(self, "grip_idx"):
            full[self.grip_idx] = math.radians(self.grip_deg)
        self.art.apply_action(ArticulationAction(joint_positions=full))

    def grip_position(self):
        return math.degrees(float(self.art.get_joint_positions()[self.grip_idx[0]]))

    def set_box(self, k, p, yaw, squash=1.0):
        from pxr import UsdGeom, Gf
        ops = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.box_paths[k])).GetOrderedXformOps()
        ops[0].Set(Gf.Vec3d(*self._w(p)))
        ops[1].Set(math.degrees(yaw))
        body = UsdGeom.Xformable(self.stage.GetPrimAtPath(self.box_paths[k] + "/Body")).GetOrderedXformOps()
        bulge = 1.0 + 0.25 * (1.0 - float(squash))          # a crushed box's sides bulge out
        body[0].Set(Gf.Vec3f(bulge, bulge, float(squash)))
