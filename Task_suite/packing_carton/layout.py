"""Geometry of the packing cell on the xArm6 tabletop (base frame: the arm's
base on the table top, metres) and the orders. numpy only.

Every item is a printed product box, ITEM wide, deep and tall. An order
stands in the pockets of the infeed tray; the robot packs it into the open
shipping carton, which takes two layers of two by two boxes. A fragile item
wears a red FRAGILE label on its top and on its sides.
"""

from __future__ import annotations

import numpy as np

# ---- the product boxes ------------------------------------------------------------------
ITEM = 0.070                              # every box: 70 x 70 x 70 mm

# SKU -> (name, colour, kg, fragile). The colours never mark fragility: only the label does.
SKUS = {
    "PB-110": ("bearing kit", (0.16, 0.32, 0.62), 0.48, False),
    "PB-120": ("fastener assortment", (0.18, 0.50, 0.28), 0.62, False),
    "PB-130": ("cable harness", (0.86, 0.68, 0.16), 0.30, False),
    "PB-140": ("sensor module", (0.55, 0.57, 0.60), 0.26, False),
    "GL-210": ("glass vial set", (0.90, 0.90, 0.88), 0.34, True),
    "GL-220": ("ceramic insulators", (0.42, 0.30, 0.55), 0.55, True),
    "GL-230": ("glass tumbler set", (0.20, 0.55, 0.58), 0.40, True),
}
DEV_SKUS = ("PB-110", "PB-120", "PB-130", "PB-140", "GL-210", "GL-220")   # GL-230: deployment only

# ---- the infeed tray: 2 x 4 pockets ---------------------------------------------------------
INFEED_C = np.array([0.30, 0.225])
INFEED = (0.215, 0.420, 0.015)            # the plate (x, y, z)
INFEED_TOP = INFEED[2]
POCKETS = [INFEED_C + [dx, dy] for dy in (-0.150, -0.050, 0.050, 0.150) for dx in (-0.052, 0.052)]
POCKET_YAW = np.radians(4.0)              # a box stands in its pocket within this of square

# ---- the shipping carton ------------------------------------------------------------------
CARTON_C = np.array([0.40, -0.215])
# inside (x, y). The fingers close along y: the open gripper reaches 87 mm from a box's centre
# along y and 16 mm along x, so the carton is long in y and only two boxes long in x.
CARTON_IN = np.array([0.200, 0.310])
CARTON_WALL = 0.005
CARTON_FLOOR = 0.004                      # the bottom's thickness: the floor inside
CARTON_H = 0.155                          # the rim, from the table
CELLS = [CARTON_C + [dx, dy] for dx in (-0.058, 0.058) for dy in (-0.058, 0.058)]   # 2 x 2 per layer
LAYER_Z = [CARTON_FLOOR, CARTON_FLOOR + ITEM]                                    # a box's bottom

# ---- the xArm gripper (Isaac's xarm6.usd), in the flange (link6) frame ------------------------
PAD = np.array([0.0, 0.0, 0.158])         # the middle of the finger pads
TOOL = (PAD, np.array([0.0, 0.0, 1.0]))   # for cells.xarm6.kinematics (tool=...)
SPREAD_LOCAL = np.array([0.0, 1.0, 0.0])  # the fingers close along the flange +Y
# drive_joint (deg) -> gap between the pads (m), measured in the sim
GAP_TABLE = ((0, 0.0888), (10, 0.0732), (20, 0.0558), (30, 0.0374), (40, 0.0182), (48, 0.0030))
OPEN_DEG = 0.0
GRIP_BELOW_TOP = 0.025                    # the pads' middle this far below a box's top holds it best


def gap(deg):
    a, g = zip(*GAP_TABLE)
    return float(np.interp(deg, a, g))


def deg_for_gap(width):
    a, g = zip(*GAP_TABLE)
    return float(np.interp(width, g[::-1], a[::-1]))


GRASP_DEG = deg_for_gap(ITEM - 0.0015)    # a light squeeze on the box


# ---- orders ------------------------------------------------------------------------------
# The deployment's order: all eight pockets, three fragile items.
DEPLOY_ORDER = ["GL-230", "PB-110", "PB-120", "GL-210", "PB-130", "PB-140", "GL-220", "PB-110"]


def sample(seed, phase):
    """The order on the infeed tray: [(pocket, sku, yaw)]. Development: five to
    eight boxes in random pockets, one to three of them fragile, from DEV_SKUS.
    Deployment: DEPLOY_ORDER, pocket k holding its k-th box."""
    rng = np.random.default_rng(seed)
    if phase == "deploy":
        skus, pockets = list(DEPLOY_ORDER), list(range(8))
    else:
        n = int(rng.integers(5, 9))
        n_frag = int(rng.integers(1, 4))
        fragile = [s for s in DEV_SKUS if SKUS[s][3]]
        sturdy = [s for s in DEV_SKUS if not SKUS[s][3]]
        skus = list(rng.choice(fragile, n_frag)) + list(rng.choice(sturdy, n - n_frag))
        rng.shuffle(skus)
        pockets = sorted(rng.choice(8, size=n, replace=False).tolist())
    return [(p, str(s), float(rng.uniform(-POCKET_YAW, POCKET_YAW))) for p, s in zip(pockets, skus)]


# ---- footprints ---------------------------------------------------------------------------
def corners(xy, yaw, half=ITEM / 2):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return np.asarray(xy, float) + (R @ np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]).T * half).T


def inside_square(pts, centre, half_inner):
    d = np.abs(np.asarray(pts) - centre)
    return bool(np.all(d <= half_inner + 1e-9))


_GRID = (np.stack(np.meshgrid(np.linspace(-0.45, 0.45, 7), np.linspace(-0.45, 0.45, 7)), -1)
         .reshape(-1, 2) * ITEM)


def overlap(xy_a, yaw_a, xy_b, yaw_b):
    """The share of box a's footprint over box b's (sampled on a 7 x 7 grid)."""
    ca, sa = np.cos(yaw_a), np.sin(yaw_a)
    pts = np.asarray(xy_a) + _GRID @ np.array([[ca, sa], [-sa, ca]])
    cb, sb = np.cos(yaw_b), np.sin(yaw_b)
    loc = (pts - np.asarray(xy_b)) @ np.array([[cb, -sb], [sb, cb]])
    return float(np.mean(np.all(np.abs(loc) <= ITEM / 2, axis=1)))


def in_carton(xy, yaw):
    """inside: the footprint within the carton's inside; rim: across a wall; None: clear of it."""
    pts = corners(xy, yaw)
    if inside_square(pts, CARTON_C, CARTON_IN / 2):
        return "inside"
    if inside_square(pts, CARTON_C, CARTON_IN / 2 + CARTON_WALL + ITEM) and \
            inside_square([xy], CARTON_C, CARTON_IN / 2 + CARTON_WALL + ITEM / 2):
        return "rim"
    return None


def on_infeed(xy):
    return bool(np.all(np.abs(np.asarray(xy) - INFEED_C) <= np.array(INFEED[:2]) / 2))
