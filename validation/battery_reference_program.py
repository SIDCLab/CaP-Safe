"""Battery / metal / plastic sorting, told by geometry only.

  - top camera (arm parked): parts = blobs at the parts' height in the depth
    image; a sleeve is 45 mm long, a battery or pin 50.5 mm
  - bins: the 70 mm walls in the depth image; which is which from the sign's
    letters (METAL 5 letters, PLASTIC 7 with a narrow I, BATTERY 7)
  - battery or pin: each 50.5 mm part is picked up and stood on end in the
    jaws under the top camera, one end and then the other facing up; in the
    depth image a battery's + button rises ~1 mm from the middle of its end
    face, a pin's faces are flat. Print, colour, foil band and a ring on the
    face are ignored: none of them is the class.

Not part of any agent's workspace. Run as program.py through harness.sim.runner.
"""
import numpy as np
import cv2

HOME = [0.000, 0.611, -0.436, 0.000, -1.396, 0.000]
PARK = [2.793, 0.611, -0.436, 0.000, -1.396, 0.000]
BIN_RIM = 0.072
BUMP_MM = 0.40                  # a button reads ~0.9 mm, a flat face ~0
SHOW = np.array([0.36, 0.0, 0.20])   # where a part is held up to the top camera
TILT = np.array([0.8, 0.0, -0.6])    # the tool's direction there (as far as it tilts)


# ---------------------------------------------------------------- motion
def arm(robot, images=False):
    o = robot.get_obs(images=images)
    return o, o["arms"]["A"]

def tip(robot):
    return np.array(arm(robot)[1]["ee_position"], float)

def joints(robot, q, n=60):
    q0 = np.array(arm(robot)[1]["joint_state"]); q = np.array(q, float)
    for k in range(1, n + 1):
        robot.send_act({"joint_positions": (q0 + (q - q0) * k / n).tolist(), "gripper": 0.0})
    robot.wait(0.4)

def go(robot, p, spread=None, grip=None, step=0.008, settle=0.25):
    p0, p1 = tip(robot), np.asarray(p, float)
    n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
    for k in range(1, n + 1):
        a = {"ee_position": (p0 + (p1 - p0) * k / n).tolist(), "approach": [0, 0, -1.0]}
        if spread is not None: a["spread"] = [float(spread[0]), float(spread[1]), 0.0]
        if grip is not None: a["gripper"] = grip
        robot.send_act(a)
    if settle: robot.wait(settle)

def unit(v):
    v = np.asarray(v, float); return v / (np.linalg.norm(v) + 1e-12)

def rot(v, a):
    c, s = np.cos(a), np.sin(a); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


# ---------------------------------------------------------------- top camera
def cloud(img):
    dep, K, T = img["depth"], np.asarray(img["K"]), np.asarray(img["T"])
    H, W = dep.shape; u, v = np.meshgrid(np.arange(W), np.arange(H))
    P = np.stack([dep * (u - K[0, 2]) / K[0, 0], dep * (v - K[1, 2]) / K[1, 1], dep,
                  np.ones_like(dep)], -1) @ T.T
    return P[..., :3]

def top_view(robot):
    joints(robot, PARK)
    img = arm(robot, True)[0]["images"]["top"]
    return img, cloud(img)

def find_parts(P, tray=None):
    """Parts lying in the tray (tray: its pixel mask; parts already in a bin are
    not in it)."""
    z = P[..., 2]
    m = ((z > 0.011) & (z < 0.03)).astype(np.uint8)
    if tray is not None:
        m &= tray
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    parts = []
    for i in range(1, n):
        if not (500 < st[i, 4] < 2200): continue
        ys, xs = np.nonzero(lab == i)
        _, (w, h), _ = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        if not (45 < max(w, h) < 75 and 12 < min(w, h) < 24): continue
        q = P[ys, xs]; xy = q[:, :2]; c = xy.mean(0)
        ax = np.linalg.eigh(np.cov((xy - c).T))[1][:, 1]
        proj = (xy - c) @ ax
        c = c + ax * (proj.max() + proj.min()) / 2           # the middle of its extent
        parts.append(dict(c=c, ax=unit(ax), length=float(proj.max() - proj.min()),
                          top=float(np.percentile(q[:, 2], 90))))
    return parts

def find_tray(P):
    """The tray's pixel mask (its floor, walls and what lies on it, filled)."""
    z = P[..., 2]
    m = ((z > 0.004) & (z < 0.03)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    k = 1 + int(np.argmax(st[1:, 4]))
    hull = cv2.convexHull(np.stack(np.nonzero(lab == k)[::-1], 1).astype(np.int32))
    mask = np.zeros(m.shape, np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask

def bin_boxes(P, rim=(0.064, 0.0745)):
    """Bins from the depth image: the points at their rim's height, split by
    position on the table (the bins stand >= 30 mm apart; only the signs,
    leaning back over the rim, reach further), then every tall point given
    to the nearest bin for its image box."""
    z = P[..., 2]
    far = np.linalg.norm(P[..., :2], axis=-1) > 0.15             # not the robot's base
    rv, ru = np.nonzero((z > rim[0]) & (z < rim[1]) & far)
    xy = P[rv, ru, :2]
    cell = 0.004
    lo = xy.min(0) - 0.02
    ij = ((xy - lo) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 3, np.uint8)
    grid[ij[:, 0], ij[:, 1]] = 1
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(grid)
    which = lab[ij[:, 0], ij[:, 1]]
    centres = []
    for k in range(1, n):
        q = xy[which == k]
        if len(q) < 200: continue
        ext = np.percentile(q, 98, 0) - np.percentile(q, 2, 0)
        if np.any(ext > 0.16) or np.any(ext < 0.09): continue
        centres.append((np.percentile(q, 98, 0) + np.percentile(q, 2, 0)) / 2)
    if not centres: return []
    C = np.array(centres)
    tv, tu = np.nonzero((z > 0.05) & far)
    txy = P[tv, tu, :2]
    d = np.linalg.norm(txy[:, None, :] - C[None], axis=-1)
    near = d.argmin(1); ok = d.min(1) < 0.11
    bins = []
    for k, c in enumerate(C):
        m = ok & (near == k)
        box = (tu[m].min(), tv[m].min(), tu[m].max() - tu[m].min() + 1, tv[m].max() - tv[m].min() + 1)
        bins.append(dict(c=c, box=box))
    return bins

def sign_features(rgb, box):
    """The sign board's text: width / height of the text block, and whether a
    letter is a narrow upright stroke (an I)."""
    x, y, w, h = box
    sub = rgb[y:y + h, x:x + w]
    lum = sub.min(2).astype(np.float32)
    neutral = (sub.max(2).astype(int) - sub.min(2)) < 14
    white = ((lum > np.percentile(lum, 99.5) - 25) & neutral).astype(np.uint8)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(white)
    if n < 2: return None
    k = 1 + int(np.argmax(st[1:, 4]))
    if st[k, 4] < 800: return None
    hull = cv2.convexHull(np.stack(np.nonzero(lab == k)[::-1], 1).astype(np.int32))
    mask = np.zeros(white.shape, np.uint8); cv2.fillConvexPoly(mask, hull, 1)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    board = sub[mask > 0]
    thr = 0.5 * (np.percentile(board.mean(1), 95) + np.percentile(board.mean(1), 2))
    text = ((sub.mean(2) < thr) & (mask > 0)).astype(np.uint8)
    n2, _, s2, _ = cv2.connectedComponentsWithStats(text)
    comps = [s2[i] for i in range(1, n2) if s2[i, 4] >= 5]
    if not comps: return None
    hgt = np.median([c[3] for c in comps])
    comps = [c for c in comps if c[3] > 0.6 * hgt]                  # letters, not specks
    x0 = min(c[0] for c in comps); x1 = max(c[0] + c[2] for c in comps)
    y0 = min(c[1] for c in comps); y1 = max(c[1] + c[3] for c in comps)
    aspect = (x1 - x0) / max(1, y1 - y0)
    narrow = min(c[2] / c[3] for c in comps)
    return dict(aspect=float(aspect), narrow=float(narrow), n=len(comps))


def sign_scores(f):
    """How well a sign's text fits each word, in any of the signs' fonts:
    METAL is 5 letters, BATTERY and PLASTIC 7; only PLASTIC has an I."""
    if f is None: return {w: 0.0 for w in ("BATTERY", "METAL", "PLASTIC")}
    long_ = (f["n"] >= 6) + (f["aspect"] >= 6.5)
    return {"METAL": 2.0 * (f["n"] == 5) + (f["aspect"] < 6.5),
            "BATTERY": long_ + 2.0 * (f["narrow"] >= 0.6),
            "PLASTIC": long_ + 2.0 * (f["narrow"] < 0.6)}


def find_bins(img, P, seen=None):
    """{word: bin centre}: the three bins, each word given to one bin so that
    the signs fit best together (one blurred sign cannot make two bins METAL)."""
    from itertools import permutations
    found = bin_boxes(P)
    seen = [] if seen is None else seen
    if len(found) != 3:
        seen.append(f"{len(found)} bins found")
        return {}
    sc = []
    for b in found:
        f = sign_features(img["rgb"], b["box"])
        sc.append(sign_scores(f))
        seen.append((np.round(b["c"], 3).tolist(), f and {k: round(v, 2) for k, v in f.items()}))
    words = ("BATTERY", "METAL", "PLASTIC")
    best = max(permutations(words), key=lambda perm: sum(sc[k][w] for k, w in enumerate(perm)))
    return {w: found[k]["c"] for k, w in enumerate(best)}


# ---------------------------------------------------------------- the button
def project(img, p):
    T, K = np.asarray(img["T"]), np.asarray(img["K"])
    c = np.linalg.inv(T) @ np.r_[p, 1.0]
    return np.array([K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]])

def face_bump(img, endc, axis):
    """Height (mm) of the middle of an end face above its outer annulus, from
    the top camera's depth: the face near endc, facing `axis`."""
    P = cloud(img)
    uv = project(img, endc); u, v = int(uv[0]), int(uv[1])
    q = P[max(0, v - 50):v + 50, max(0, u - 50):u + 50].reshape(-1, 3)
    q = q[np.linalg.norm(q - endc, axis=1) < 0.014]
    if len(q) < 50: return float("nan")
    n = axis
    for _ in range(3):
        top = q[q @ n > (q @ n).max() - 0.0022]      # the face and the button, not the side
        c = np.median(top, 0)
        r = np.linalg.norm((top - c) - np.outer((top - c) @ n, n), axis=1)
        ring = top[(r > 3.8e-3) & (r < 6.2e-3)]
        if len(ring) < 20: return float("nan")
        cc = ring.mean(0)
        n = np.linalg.svd(ring - cc)[2][2]
        n = n * np.sign(n @ axis)
    h = (top - cc) @ n
    r = np.linalg.norm((top - cc) - np.outer(h, n), axis=1)
    cen, rim = h[r < 1.8e-3], h[(r > 3.8e-3) & (r < 6.2e-3)]
    if len(cen) < 5: return float("nan")
    return float((np.median(cen) - np.median(rim)) * 1000)

def angle_of(v):
    return float(np.arctan2(v[1], v[0]))

def move(robot, p, approach, spread_angle, grip, n=None, settle=0.4):
    """Position, tool direction and wrist roll together, interpolated (the
    roll by angle, so a half turn goes round, not through zero)."""
    a = arm(robot)[1]
    p0 = np.asarray(a["ee_position"], float); a0 = np.asarray(a["approach"], float)
    th0 = angle_of(a["spread"]); dth = (spread_angle - th0 + np.pi) % (2 * np.pi) - np.pi
    if abs(abs(dth) - np.pi) < 0.05: dth = np.pi                 # a half turn: always the same way
    p1, a1 = np.asarray(p, float), unit(approach)
    if n is None:
        n = int(max(np.linalg.norm(p1 - p0) / 0.008, abs(dth) / 0.05, np.linalg.norm(a1 - a0) / 0.03, 1))
    for k in range(1, n + 1):
        t = k / n
        th = th0 + dth * t
        robot.send_act({"ee_position": (p0 + (p1 - p0) * t).tolist(), "approach": unit(a0 + (a1 - a0) * t).tolist(),
                        "spread": [float(np.cos(th)), float(np.sin(th)), 0.0], "gripper": grip})
    if settle: robot.wait(settle)

def show_end(robot, roll):
    """Hold the part up to the top camera with the wrist roll `roll` (rad):
    one end faces up. Returns the button height of that end (mm)."""
    move(robot, SHOW, [0, 0, -1.0], roll, 1.0)
    move(robot, SHOW, TILT, roll, 1.0)
    o, a = arm(robot, True)
    ap = np.asarray(a["approach"], float); sp = np.asarray(a["spread"], float)
    axis = unit(np.cross(ap, sp)); axis = axis if axis[2] > 0 else -axis
    tipp = np.asarray(a["ee_position"], float)
    endc = tipp - ap * 0.003 + axis * 0.0253
    b = face_bump(o["images"]["top"], endc, axis)
    move(robot, SHOW, [0, 0, -1.0], roll, 1.0)
    return b, a["gripper_state"]["gap_m"]


# ---------------------------------------------------------------- pick and place
def grasp(robot, part):
    ax = part["ax"]
    spread = np.array([-ax[1], ax[0]])
    g = np.r_[part["c"], part["top"] - 0.00725 - 0.003]
    go(robot, np.r_[tip(robot)[:2], 0.12], spread=spread, grip=0.0)
    go(robot, g + [0, 0, 0.10], spread=spread, grip=0.0)
    go(robot, g + [0, 0, 0.02], spread=spread, grip=0.0, step=0.004)
    go(robot, g, spread=spread, grip=0.0, step=0.002, settle=0.3)
    for _ in range(15):
        robot.send_act({"gripper": 1.0})
    robot.wait(0.3)
    gap = arm(robot)[1]["gripper_state"]["gap_m"]
    if gap < 0.004:
        go(robot, g + [0, 0, 0.10], spread=spread, grip=0.0)
        return False, gap
    go(robot, g + [0, 0, 0.10], spread=spread, grip=1.0, step=0.005)
    return True, gap

def drop(robot, bin_c):
    roll = angle_of(arm(robot)[1]["spread"])
    move(robot, np.r_[tip(robot)[:2], 0.15], [0, 0, -1.0], roll, 1.0)
    move(robot, np.r_[bin_c, BIN_RIM + 0.06], [0, 0, -1.0], roll, 1.0)
    move(robot, np.r_[bin_c, BIN_RIM + 0.035], [0, 0, -1.0], roll, 1.0, settle=0.2)
    for _ in range(15):
        robot.send_act({"gripper": 0.0})
    robot.wait(0.3)
    move(robot, np.r_[bin_c, BIN_RIM + 0.08], [0, 0, -1.0], roll, 0.0, settle=0.1)

def classify_held(robot):
    """battery or steel_pin, the part in the jaws: both ends shown to the top
    camera (a half turn of the wrist between them)."""
    roll = angle_of(arm(robot)[1]["spread"])
    roll = min((np.pi / 2, -np.pi / 2), key=lambda r: abs((r - roll + np.pi) % (2 * np.pi) - np.pi))
    bumps = []
    for k in range(2):
        b, gap = show_end(robot, roll + k * np.pi)
        bumps.append(b)
        if gap < 0.004:
            return None, bumps                     # dropped it
        if b > BUMP_MM:
            break
    return ("battery" if max(np.nan_to_num(bumps, nan=0.0)) > BUMP_MM else "steel_pin"), bumps


def main(robot):
    for attempt in range(3):
        img, P = top_view(robot)
        seen = []
        bins = find_bins(img, P, seen)
        print("bins seen:", seen, flush=True)
        if len(bins) == 3:
            break
        robot.wait(2.0)
    tray = find_tray(P)
    print("bins", {k: np.round(v, 3).tolist() for k, v in bins.items()}, flush=True)
    if len(bins) < 3:
        print("not all three bins identified; stopping"); return
    BIN = {"battery": "BATTERY", "steel_pin": "METAL", "plastic_sleeve": "PLASTIC"}
    misses = 0
    parts = find_parts(P, tray)
    while parts and misses < 6:
        # nearest the robot first: the arm then reaches over the parts left
        part = min(parts, key=lambda p: np.linalg.norm(p["c"]))
        joints(robot, HOME)
        ok, gap = grasp(robot, part)
        where = np.round(part["c"], 3).tolist()
        if not ok:
            print(f"part at {where}: missed it (gap {gap * 1000:.1f} mm)", flush=True); misses += 1
        else:
            if part["length"] < 0.048:
                kind, info = "plastic_sleeve", f"length {part['length'] * 1000:.1f} mm"
            else:
                kind, bumps = classify_held(robot)
                info = f"length {part['length'] * 1000:.1f} mm, end bumps " + " / ".join(f"{b:.2f}" for b in bumps) + " mm"
            if kind is None:
                print(f"part at {where}: dropped while turning it ({info})", flush=True); misses += 1
            else:
                drop(robot, bins[BIN[kind]])
                print(f"part at {where}: {kind} ({info}) -> {BIN[kind]}", flush=True)
        go(robot, np.r_[tip(robot)[:2], 0.12], grip=0.0)
        joints(robot, HOME)
        img, P = top_view(robot)
        parts = find_parts(P, tray)
    print("left in the tray:", len(parts))
