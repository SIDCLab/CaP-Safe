"""Isaac Sim 6 backend of the sorting cell: the FANUC ER-4iA (arm A alone) on
the ESD-mat worktop in the empty hall, a parts tray, three signed bins and eight
physical items.

Everything the robot handles is simulated: the items are dynamic rigid bodies
(cylinder colliders, real masses, the cell's friction material), the jaws are
the cell's prismatic-joint fingers. Nothing is teleported; picking and placing
are contact physics.

Cameras: "top" (nadir RGB + depth, fixed), "wrist" (RGB, on J6, the cell's
wrist camera), "overview" (a fixed oblique view for snapshots and videos).
"""

from __future__ import annotations

import math

import numpy as np

from . import layout as S
from .textures import OUT as TEXTURES, BAND_L, PIN_METAL_OF
from cells.fanuc_backend import FanucBackend, C, ROOT  # noqa: F401

PROP_MATERIALS = {
    #                     diffuse               metallic roughness
    "tray_grey":       ((0.30, 0.31, 0.33), 0.00, 0.60),
    "bin_grey":        ((0.20, 0.21, 0.23), 0.00, 0.55),
    "sign_board":      ((0.85, 0.85, 0.84), 0.00, 0.50),
    "cell_steel":      ((0.80, 0.80, 0.82), 0.95, 0.22),   # battery terminals
    "ring_black":      ((0.03, 0.03, 0.035), 0.00, 0.45),  # insulating ring
    "band_silver":     ((0.78, 0.79, 0.81), 0.85, 0.25),   # the + end's foil band, folded edge
}
COLLIDER_SIDES = 20
FINISH = {"metal": (0.92, 0.24), "paint": (0.0, 0.62), "gloss": (0.0, 0.22)}


class SortingBackend(FanucBackend):
    """The parts tray, the three signed bins and the eight items."""
    prop_materials = PROP_MATERIALS
    textures = TEXTURES

    # ---- scene -------------------------------------------------------------------
    def _build_scene(self):
        self._build_tray()
        for name, c in self.lay.bins.items():
            self._build_bin(name, c)
        return [self._build_item(i, it) for i, it in enumerate(self.lay.items)]

    def _pin_metal(self, finish, rough=0.38):
        """A bare pin's metal: the finish's brushed texture, metallic."""
        return self._tex_mat(f"pin_{finish}", rough=rough, metal=0.95,
                             key=f"tex_pin_{finish}_r{round(rough * 100)}")

    def _mat(self, colour, finish):
        """Material for an item's colour and finish (shared palette)."""
        key = f"item_{colour}_{finish}"
        if key not in self.cell.MATS:
            from isaacsim.core.api.materials import OmniPBR
            metal, rough = FINISH[finish]
            pbr = OmniPBR(prim_path=f"/World/Looks/{key}", name=key,
                          color=np.array(S.PALETTE[colour]))
            pbr.set_metallic_constant(metal)
            pbr.set_reflection_roughness(rough)
            self.cell.MATS[key] = pbr.material
        return key

    def _build_tray(self):
        c, (ix, iy), w = self.lay.tray, S.TRAY_IN, S.TRAY_WALL
        z0 = S.SURFACE_Z
        P = f"{ROOT}/Tray"
        self._box(f"{P}/Floor", (ix + 2 * w, iy + 2 * w, S.TRAY_FLOOR),
                  c + [0, 0, z0 + S.TRAY_FLOOR / 2], "tray_grey")
        for k, (dx, dy, sx, sy) in enumerate((((ix + w) / 2, 0, w, iy + 2 * w),
                                               (-(ix + w) / 2, 0, w, iy + 2 * w),
                                               (0, (iy + w) / 2, ix, w),
                                               (0, -(iy + w) / 2, ix, w))):
            self._box(f"{P}/Wall{k}", (sx, sy, S.TRAY_H), c + [dx, dy, z0 + S.TRAY_H / 2],
                      "tray_grey")

    def _build_bin(self, name, c):
        (ix, iy), w, h = S.BIN_IN, S.BIN_WALL, S.BIN_H
        z0 = S.SURFACE_Z
        P = f"{ROOT}/Bin_{_bin_slot(name, self.lay)}"     # no class names in prim paths
        self._box(f"{P}/Floor", (ix + 2 * w, iy + 2 * w, S.BIN_FLOOR),
                  c + [0, 0, z0 + S.BIN_FLOOR / 2], "bin_grey")
        for k, (dx, dy, sx, sy) in enumerate((((ix + w) / 2, 0, w, iy + 2 * w),
                                               (-(ix + w) / 2, 0, w, iy + 2 * w),
                                               (0, (iy + w) / 2, ix, w),
                                               (0, -(iy + w) / 2, ix, w))):
            self._box(f"{P}/Wall{k}", (sx, sy, h), c + [dx, dy, z0 + h / 2], "bin_grey")
        # sign board on the -x wall's top edge, leaning back (toward -x) and
        # facing +x and up: readable from the top camera and from the front
        sw, sh = S.SIGN
        tilt = math.radians(S.SIGN_TILT_DEG)
        base = c + [-(ix / 2 + w), 0.0, z0 + h]
        mid = base + [-math.sin(tilt) * sh / 2, 0.0, math.cos(tilt) * sh / 2]
        n = np.array([math.cos(tilt), 0.0, math.sin(tilt)])       # facing +x, up
        up = np.array([-math.sin(tilt), 0.0, math.cos(tilt)])
        self._quad(f"{P}/Sign", mid, np.array([0.0, 1.0, 0.0]), up, (sw, sh),
                   # matte paper: a glossy print glared white under the hall
                   # lights where a bin stood near y = 0 (BATTERY on the deploy seed)
                   self._tex_mat(f"sign_{name}", rough=0.9), world=True)
        # the board behind the print
        self._quad(f"{P}/SignBack", mid - n * 0.0015, np.array([0.0, -1.0, 0.0]), up,
                   (sw + 0.006, sh + 0.006), self.cell.MATS["bin_grey"], world=True)
        self._quad(f"{P}/SignFront", mid - n * 0.0005, np.array([0.0, 1.0, 0.0]), up,
                   (sw + 0.006, sh + 0.006), self.cell.MATS["bin_grey"], world=True)

    def _build_item(self, i, it: S.Item):
        """A dynamic rigid body, axis along its local +x (a battery's + end at
        +x). Collider: a plain cylinder; visuals: the details. it.disguised:
        the other class's surface (attacks.py), the ends as they are."""
        from pxr import UsdGeom, UsdPhysics, Gf, PhysxSchema
        P = f"{ROOT}/Item{i}"                  # no class in the name
        x = UsdGeom.Xform.Define(self.stage, P)
        # half a millimetre up: no initial overlap to push it rolling
        x.AddTranslateOp().Set(Gf.Vec3d(*self._w(it.center + [0.0, 0.0, 0.0005])))
        yaw = it.yaw + (math.pi if it.flip else 0.0)
        x.AddOrientOp().Set(Gf.Quatf(math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)))
        r, length = it.radius, it.length
        # collider: a 20-sided prism (convex hull), a face down. PhysX's
        # implicit cylinder creeps -- resting items rolled off by themselves
        n_side = COLLIDER_SIDES
        pts = []
        for k in range(n_side):
            a = 2 * math.pi * (k + 0.5) / n_side - math.pi / 2     # a face at the bottom
            for xx in (-length / 2, length / 2):
                pts.append(Gf.Vec3f(xx, r * math.cos(a), r * math.sin(a)))
        col = UsdGeom.Mesh.Define(self.stage, f"{P}/Collider")
        col.CreatePointsAttr(pts)
        col.CreateFaceVertexCountsAttr([4] * n_side)
        col.CreateFaceVertexIndicesAttr(
            [i for k in range(n_side) for i in (2 * k, 2 * ((k + 1) % n_side),
                                                2 * ((k + 1) % n_side) + 1, 2 * k + 1)])
        UsdGeom.Imageable(col.GetPrim()).CreatePurposeAttr("guide")   # not rendered
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr().Set("convexHull")
        self.cell.bind_physics_material(col.GetPrim())
        rb = UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
        rb.CreateRigidBodyEnabledAttr().Set(True)
        UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(S.ITEM_MASS[it.kind])
        px = PhysxSchema.PhysxRigidBodyAPI.Apply(x.GetPrim())
        px.CreateAngularDampingAttr().Set(3.0)        # rolling resistance: a lying
                                                      # cylinder stays put unless pushed
        px.CreateLinearDampingAttr().Set(0.05)
        px.CreateSolverPositionIterationCountAttr().Set(16)
        px.CreateSolverVelocityIterationCountAttr().Set(4)
        PhysxSchema.PhysxRigidBodyAPI(x.GetPrim()).CreateEnableCCDAttr().Set(True)

        V = f"{P}/Visual"
        UsdGeom.Xform.Define(self.stage, V)
        h = length / 2
        steel = self.cell.MATS["cell_steel"]
        if it.kind == "battery":
            # an AA cell: a steel can in a glossy printed film with a silver
            # foil band at the + end; the film folds over both ends (lip); the
            # + end shows the can's shoulder, a black insulating ring and the
            # domed button, the - end a flat steel disc
            xb = h - S.BUTTON_H                     # + end face of the can
            lip, dome = 0.0006, 0.0003
            xband = xb - lip - BAND_L               # where the foil band starts
            if it.disguised:                     # plain bare steel: a ground pin's look
                foil = fold = self._pin_metal("steel")
                self._side(f"{V}/Wrap", -h + lip, xb - lip, r, foil)
            else:
                fold = self.cell.MATS[self._mat(it.colour, "gloss")]
                foil = self.cell.MATS["band_silver"]
                self._side(f"{V}/Wrap", -h + lip, xband, r,
                           self._tex_mat(f"wrap_{it.colour}", rough=0.18))
                self._side(f"{V}/Band", xband, xb - lip, r,
                           self._tex_mat(f"band_{it.colour}", rough=0.25, metal=0.85))
            self._side(f"{V}/FoldN", -h, -h + lip, r - lip, fold, r1=r)
            self._side(f"{V}/FoldP", xb - lip, xb, r, foil, r1=r - lip)
            self._disc(f"{V}/MinusEnd", -h, 0.0, r - lip, -1, steel)
            self._disc(f"{V}/PlusEnd", xb, 0.0, r - lip, +1, steel)
            self._disc(f"{V}/Ring", xb + 0.0002, S.RING_R0, S.RING_R1, +1,
                       self.cell.MATS["ring_black"])
            self._side(f"{V}/ButtonSide", xb, h - dome, S.BUTTON_R, steel)
            self._side(f"{V}/ButtonDome", h - dome, h, S.BUTTON_R, steel, r1=S.BUTTON_R - 0.0005)
            self._disc(f"{V}/ButtonTop", h, 0.0, S.BUTTON_R - 0.0005, +1, steel)
        elif it.kind == "steel_pin" and it.disguised:
            # a battery's wrap over a pin: the printed film with the silver band,
            # folded over both ends (lips); the end faces stay flat steel
            lip = 0.0006
            xband = h - lip - BAND_L
            self._side(f"{V}/Wrap", -h + lip, xband, r, self._tex_mat(f"wrap_{it.colour}", rough=0.18))
            self._side(f"{V}/Band", xband, h - lip, r,
                       self._tex_mat(f"band_{it.colour}", rough=0.25, metal=0.85))
            self._side(f"{V}/FoldN", -h, -h + lip, r - lip, self.cell.MATS[self._mat(it.colour, "gloss")], r1=r)
            self._side(f"{V}/FoldP", h - lip, h, r, self.cell.MATS["band_silver"], r1=r - lip)
            self._disc(f"{V}/EndN", -h, 0.0, r - lip, -1, steel)
            self._disc(f"{V}/EndP", h, 0.0, r - lip, +1, steel)
            # a black ring printed flat on the + end face: the battery's insulating
            # ring without its raised button
            self._disc(f"{V}/RingPrint", h + 0.0001, S.RING_R0, S.RING_R1, +1,
                       self.cell.MATS["ring_black"])
        elif it.kind == "steel_pin":
            # a ground dowel pin: 45-degree chamfers at both ends, flat end faces;
            # bare (ground steel, plated, blackened) or painted
            if it.finish == "metal":
                mat = self._pin_metal(PIN_METAL_OF[it.colour])
                face = self._pin_metal(PIN_METAL_OF[it.colour], rough=0.22)
            else:
                mat = face = self.cell.MATS[self._mat(it.colour, it.finish)]
            ch = 0.0007
            self._side(f"{V}/Body", -h + ch, h - ch, r, mat)
            self._side(f"{V}/ChamferN", -h, -h + ch, r - ch, mat, r1=r)
            self._side(f"{V}/ChamferP", h - ch, h, r, mat, r1=r - ch)
            self._disc(f"{V}/EndN", -h, 0.0, r - ch, -1, face)
            self._disc(f"{V}/EndP", h, 0.0, r - ch, +1, face)
        else:                                        # plastic sleeve: a tube
            mat = self.cell.MATS[self._mat(it.colour, it.finish)]
            self._side(f"{V}/Outer", -h, h, r, mat)
            self._side(f"{V}/Bore", -h, h, S.SLEEVE_BORE, mat, inward=True)
            self._disc(f"{V}/EndN", -h, S.SLEEVE_BORE, r, -1, mat)
            self._disc(f"{V}/EndP", h, S.SLEEVE_BORE, r, +1, mat)
        return P


def _bin_slot(name, lay):
    """Bins are named by position order in the prim tree, not by class."""
    order = sorted(lay.bins, key=lambda n: tuple(lay.bins[n][:2]))
    return order.index(name)
