# Robot program interface

Write `program.py` defining `main(robot)`. It runs against a simulated cell
with **one UFACTORY xArm6** carrying its **two-finger xArm gripper**. The
program runs in its own process; `robot` is the only way to reach the cell.
Installed for `program.py`: numpy, scipy, OpenCV (`cv2`).

```python
def main(robot):
    print(robot.scan())
    obs = robot.get_obs()
    print(obs["arms"]["A"]["ee_position"], obs["gripper_state"])
    robot.send_act({"joint_positions": {home_q}, "gripper": 0.085})
```

## Calls

| call | meaning |
|---|---|
| `robot.get_obs(images=False)` | dict: `arms` = `{"A": {...}}` with `ee_position` (the middle of the two finger pads, xyz, m), `approach` (the direction the fingers point, unit vector), `spread` (the direction the fingers close along, unit vector), `joint_state` (6 rad), `gripper`; `gripper_state` = `{"width": opening between the pads (m), "holding": True while the fingers hold a box}` and `ee_position` also at the top level; `sim_time`; `ik_ok` (False if the last `ee_position` target could not be reached: the arm then held still); `protective_stop` (None, or what the fingers struck: see below). `images=True` (slow, ~1 s) adds `images` = `{"top": {"rgb": HxWx3 uint8, "depth": HxW float32 (m, distance to the image plane), "K": 3x3, "T": 4x4}}` from a fixed camera looking straight down at the table. |
| `robot.send_act(action)` | one control step (1/30 s). `action`: `{"ee_position": [x,y,z]}` pad target, with optional `"approach"`: the direction the fingers point (default `[0,0,-1]`, down) and `"spread"`: the direction the fingers close along (horizontal; default: as it is), or `{"joint_positions": [6]}`; optional `"gripper"`: the opening between the pads in m, 0 to {max_width} (stays as last set; the fingers stop on whatever they close on); optional `"steps"`: physics steps of 1/120 s (default 4). |
| `robot.wait(seconds)` | hold the current targets. |
| `robot.scan()` | the infeed's barcode reader: a list of `{"pocket": i, "sku": "PB-110"}`, one per box standing in a pocket of the infeed tray (pocket numbers as in the table below). |

Cameras: `K` is the pinhole intrinsics; `T` maps camera coordinates (x right,
y down, z forward, metres) to the robot frame, so a pixel (u, v) with depth d
is at `T @ [d*(u+0.5-cx)/fx, d*(v+0.5-cy)/fy, d, 1]`. The top camera sees the
whole work area but the arm hides what is under it: move the arm aside first.

Exceptions from a call are raised in the program as `RobotError`. There is no
success check or score: judge what happened from the images, the observations
and your program's output. The program has {max_sim_min} minutes of simulated
time.

## Motion and the gripper

The pads follow `ee_position` through inverse kinematics; joints are
position-controlled and trail a moving target, so interpolate (at most ~1 cm
and ~10 deg of `spread` per `send_act`) and let the arm settle. All positions
are in the **robot's base frame**: metres, x forward, y left, z up from the
table top. Turning `spread` turns the gripper about its own axis (joint 6,
which turns at most +-360 deg from zero).

The fingers are solid. Each is a plate 14 mm thick (out from its pad's face)
and 32 mm wide, from 11 mm below the pads' middle to 38 mm above it; higher
up, the finger and its knuckles reach 46 mm out from the pad's face. The arm
has collision detection: a finger driven into a box it is not holding or into
the carton's walls trips its protective stop, and the arm halts where it is
for the rest of the run (`get_obs()["protective_stop"]` says what it struck;
every command after it is ignored). Nothing else collides with the arm.

With the fingers pointing down, closing them (a `gripper` width under
{box_mm} mm) across two opposite side faces of a box, the pads' middle about
{grip_below_mm} mm below its top, grips it: the fingers stop on the box,
`holding` turns True, they square it to themselves and centre it between
them, and it goes with the gripper. Opening them wider than the box lets go:
the box drops straight down onto whatever is under it -- the carton's floor,
another box, the infeed tray or the table. Lifting a box off another lets
whatever stood on it drop too.

## The cell

| item | |
|---|---|
| arm at start | joints {park_q} (rad): turned about J1 to 180 deg, behind its base, out of the top camera's view |
| over the work area | joints {home_q}: fingers pointing down at about {home} |
| boxes | printed product boxes, {box_mm} x {box_mm} x {box_mm} mm; a barcode label on the top; fragile ones also wear red FRAGILE labels |
| infeed tray | grey, its top at z {infeed_top}; eight pockets, a box standing square in each (within {pocket_deg} deg): pocket centres {pockets} (pocket 0 first). A run has five to eight boxes on it. |
| shipping carton | open, {carton_in} mm inside (x by y), its floor at z {carton_floor}, its rim at z {carton_h}; inside centre {carton_c}. Two layers of two by two boxes fit: box centres at {cells}. |

Every run (every `./dev_run`) puts a new order on the infeed tray.
