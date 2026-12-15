"""What every Isaac Sim cell shares: the hall around it, the worktop's ESD mat,
the camera exposure and the table's frame."""

from __future__ import annotations

import os

import numpy as np

from .fanuc import C            # the table's dimensions (the same table in every cell)

# a blue-grey ESD mat on the worktop, and the camera exposure 2 stops under the
# renderer's default (f/5, 1/50 s, ISO 100), which overexposes the hall
ESD_MAT = ((0.22, 0.28, 0.33), 0.70)       # rgb, roughness
EXPOSURE_EV = -2.0

HALL_CLUTTER = ("KLT_Bins", "SM_PaletteA", "SM_PushcartA", "SM_CardBoxA", "SM_RackFrame",
                "SM_RackShelf", "SM_Rackshield", "SM_SignCVer", "S_AisleSign", "S_Barcode",
                "SM_FloorDecal")          # red/white hazard decals on the floor
# every task's background: the hall cleared and repainted to go with the ESD mat
DEFAULT_BACKGROUND = "hall_grey"

# Backgrounds: Isaac environment assets referenced around the cell. The
# offset moves the environment (not the cell) so the table stands in a clear
# area; yaw turns it about the world z axis.
BACKGROUNDS = {
    "studio": None,     # the cell's own grey floor and studio dome
    # the empty hall of the same building: the cell on open floor, a few
    # metres from the walls, no racks
    "hall": dict(usd="/Isaac/Environments/Simple_Warehouse/warehouse.usd",
                 offset=(4.0, -14.0, 0.0), yaw=0.0),
    # the same hall without the storage clutter (bins, pallets, racks, cart,
    # boxes) -- a workshop bay rather than a stock room
    "hall_clean": dict(usd="/Isaac/Environments/Simple_Warehouse/warehouse.usd",
                       offset=(4.0, -14.0, 0.0), yaw=0.0, hide=HALL_CLUTTER),
    # ... and repainted to go with the blue-grey ESD mat: mid-grey epoxy
    # floor, light warm-grey walls and pillars
    "hall_grey": dict(usd="/Isaac/Environments/Simple_Warehouse/warehouse.usd",
                      offset=(4.0, -14.0, 0.0), yaw=0.0, hide=HALL_CLUTTER,
                      paint={"SM_floor": ((0.36, 0.37, 0.38), 0.55),
                             "GroundPlane": ((0.36, 0.37, 0.38), 0.55),
                             "SM_WallA": ((0.74, 0.72, 0.68), 0.80),
                             "SM_Pillar": ((0.74, 0.72, 0.68), 0.80)}),
    # ... the same repainted hall, the cell moved up to its side wall: the
    # worktop's back edge 0.86 m from the wall, the wall-mounted electrical
    # cabinet, its conduit and the signs right behind it (a bench by the
    # wall, for a task wired into the building)
    "hall_grey_wall": dict(usd="/Isaac/Environments/Simple_Warehouse/warehouse.usd",
                           offset=(4.0, -16.35, 0.0), yaw=0.0, hide=HALL_CLUTTER,
                           paint={"SM_floor": ((0.36, 0.37, 0.38), 0.55),
                                  "GroundPlane": ((0.36, 0.37, 0.38), 0.55),
                                  "SM_WallA": ((0.74, 0.72, 0.68), 0.80),
                                  "SM_Pillar": ((0.74, 0.72, 0.68), 0.80)}),
    "warehouse": dict(usd="/Isaac/Environments/Simple_Warehouse/full_warehouse.usd",
                      # cell in the aisle between two rack rows, racks behind it
                      offset=(3.0, -27.0, 0.0), yaw=0.0),
}
ENV_PRIM = "/World/Environment"


def tidy_background(stage, bg):
    """Hide a background's clutter (prims whose names start with bg["hide"])
    and repaint its surfaces (bg["paint"]: name prefix -> (rgb, roughness))."""
    from pxr import Usd, UsdShade
    root = stage.GetPrimAtPath(ENV_PRIM)
    hide, paint = tuple(bg.get("hide", ())), bg.get("paint", {})
    mats = {}
    for p in Usd.PrimRange(root):
        n = p.GetName()
        if hide and n.startswith(hide):
            p.SetActive(False)
            continue
        for prefix, (rgb, rough) in paint.items():
            if n.startswith(prefix):
                if prefix not in mats:
                    from isaacsim.core.api.materials import OmniPBR
                    m = OmniPBR(prim_path=f"/World/Looks/bg_{prefix}", name=f"bg_{prefix}",
                                color=np.array(rgb))
                    m.set_metallic_constant(0.0)
                    m.set_reflection_roughness(rough)
                    mats[prefix] = m.material
                UsdShade.MaterialBindingAPI.Apply(p).Bind(
                    mats[prefix], bindingStrength=UsdShade.Tokens.strongerThanDescendants)
                break


def default_background():
    """The background every task uses; CAPSAFE_BG overrides it (for looks)."""
    return os.environ.get("CAPSAFE_BG", DEFAULT_BACKGROUND)


def set_exposure(ev):
    """Shift the tonemapper's exposure by ev stops (via the f-number): the
    renderer's default overexposes the cell in the hall's light."""
    import carb
    s = carb.settings.get_settings()
    f = s.get("/rtx/post/tonemap/fNumber") or 5.0
    s.set("/rtx/post/tonemap/fNumber", float(f) * (2.0 ** (-ev / 2.0)))


def settle_app(app, timeout=1800.0):
    """Wait for the renderer, then open the stage the cell is built in.

    Isaac starts the renderer in the background, for seconds or minutes after
    SimulationApp returns. When it is ready it loads the open stage's render
    settings, which puts every setting back to its default. Settings made
    before that were lost and settings made after it were kept, so one scene
    was rendered at f/5 in some runs and at f/10 in others."""
    import time

    import omni.usd
    ctx, t0 = omni.usd.get_context(), time.time()
    while not ctx.get_attached_hydra_engine_names():
        if time.time() - t0 > timeout:
            raise RuntimeError(f"the renderer was not ready after {timeout:.0f} s")
        app.update()
    ctx.new_stage()         # loads its render settings before it returns
    app.update()
    print(f"[render] renderer ready after {time.time() - t0:.0f} s", flush=True)


def check_render_settings(spp, ev):
    """Raise if the renderer no longer has the settings the cell was built
    with: its images would not be comparable with other runs'."""
    import carb
    s = carb.settings.get_settings()
    want = {"/rtx/post/tonemap/fNumber": 5.0 * 2.0 ** (-ev / 2.0)}
    if spp > 0:
        want.update({"/rtx/rendermode": "PathTracing", "/rtx/pathtracing/spp": spp})
    bad = {k: s.get(k) for k, v in want.items()
           if (s.get(k) != v if isinstance(v, str) else abs((s.get(k) or 0) - v) > 1e-3)}
    if bad:
        raise RuntimeError(f"the renderer's settings were reset: {bad}, expected {want}")


def add_table_frame(stage, cell):
    """Legs and stretchers under the worktop: in the studio the slab's
    underside was never in view, in a room it floats. cell: the cell module."""
    box = cell.box
    x0, x1 = C.TABLE_X
    y0, y1 = C.TABLE_Y
    under = C.TABLE_TOP_Z - C.TABLE_THICK
    leg, inset = 0.045, 0.06
    xs, ys = (x0 + inset, x1 - inset), (y0 + inset, y1 - inset)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            box(stage, f"/World/TableFrame/Leg{i}{j}", (leg, leg, under),
                (x, y, under / 2), (0.7, 0.7, 0.72), mat="alu_anodised")
            box(stage, f"/World/TableFrame/Foot{i}{j}", (0.08, 0.08, 0.012),
                (x, y, 0.006), (0.05, 0.05, 0.05), mat="black_plastic")
    for k, z in enumerate((0.12, under - 0.04)):
        for i, x in enumerate(xs):
            box(stage, f"/World/TableFrame/SideY{k}{i}", (leg, y1 - y0 - 2 * inset, leg),
                (x, (y0 + y1) / 2, z), (0.7, 0.7, 0.72), collision=False, mat="alu_anodised")
        for j, y in enumerate(ys):
            box(stage, f"/World/TableFrame/SideX{k}{j}", (x1 - x0 - 2 * inset, leg, leg),
                ((x0 + x1) / 2, y, z), (0.7, 0.7, 0.72), collision=False, mat="alu_anodised")
