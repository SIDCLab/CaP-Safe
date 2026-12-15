"""The UFACTORY xArm6 tabletop cell in Isaac Sim 6, as the xArm6 tasks use it
(carton packing): the arm (Isaac's xarm6.usd, its gripper
switched off, stiff position drives) on the same table, ESD worktop, hall,
lighting and exposure as every cell, plus primitives for the task's tool and
fixtures and the runtime calls. A task subclasses XArmBackend: it sets home_q,
materials and textures, adds its tool in _build_tool(), its fixtures in
_build_scene() and its cameras in cameras().
"""

from __future__ import annotations

import math
import os

import numpy as np

from cells import stage
from cells.fanuc import C            # the shared table's dimensions

PHYSICS_DT = 1.0 / 120.0
ROBOT = "/World/xarm6"
LINK6 = ROBOT + "/link6"
XARM_USD = "/Isaac/Robots/Ufactory/xarm6/xarm6.usd"
TOP_CAM_PATH, OVERVIEW_CAM_PATH = "/World/TopCam", "/World/OverviewCam"
ESD_MAT, EXPOSURE_EV = stage.ESD_MAT, stage.EXPOSURE_EV


class XArmBackend:
    settle_s = 0.5
    home_q = None                  # the task's start pose (6 rad)
    materials = {}                 # name -> (diffuse, metallic, roughness)
    textures = None                # directory of the task's PNG textures
    tex_prefix = "tex"             # material names of the textures: <prefix>_<name>
    # where the task's materials are made: before the hall is referenced (True)
    # or after it (False); kept as each task was built, so its renders are unchanged
    materials_first = False
    background = None              # the task's hall (stage.BACKGROUNDS); None: the default
    exposure_ev = EXPOSURE_EV      # camera exposure, stops from the renderer's default

    def __init__(self, headless=True, spp=4, background=None,
                 views=("overview", "top", "wrist"), **scene):
        """scene: keyword arguments for the task's _build_scene."""
        from isaacsim import SimulationApp
        self.app = SimulationApp({"headless": headless})
        stage.settle_app(self.app)
        import omni.usd
        from isaacsim.core.api import World
        import cell
        self.cell, self.views = cell, tuple(views)
        self.world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT,
                           rendering_dt=PHYSICS_DT)
        self.stage = omni.usd.get_context().get_stage()
        self.dt, self.t = PHYSICS_DT, 0.0
        self._mats = {}
        self._build_cell(background or os.environ.get("CAPSAFE_BG") or self.background
                         or stage.default_background())
        if not self.materials_first:
            self._add_materials()
        if spp > 0:
            import render_settings
            render_settings.enable_path_tracing(spp)
        self.look = (spp, float(os.environ.get("INST_EV", self.exposure_ev)))
        stage.set_exposure(self.look[1])
        self._build_arm()
        self._build_tool()
        self._build_scene(**scene)
        for path, cfg in self.cameras().values():
            cell.camera(self.stage, path, cfg)

    # ---- what a task provides ----------------------------------------------------------
    def _build_tool(self):
        """The task's end effector, under LINK6."""

    def _build_scene(self, **scene):
        """The task's fixtures and props."""

    def cameras(self) -> dict:
        """view -> (prim path, cell.camera config)."""
        raise NotImplementedError

    # ---- the cell and the arm ---------------------------------------------------------
    def _build_cell(self, background):
        from pxr import UsdGeom
        cell, st = self.cell, self.stage
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        UsdGeom.Xform.Define(st, "/World")
        cell.init_materials(st)
        cell.init_physics(st)
        cell.add_lighting(st)
        cell.box(st, "/World/Floor", (6.0, 6.0, 0.02), (0, 0, -0.01), (0.23, 0.23, 0.25),
                 mat="floor_grey")
        tw, td, tt = C.TABLE_SIZE
        cell.box(st, "/World/Table", (tw, td, tt),
                 (C.TABLE_CENTER[0], C.TABLE_CENTER[1], C.TABLE_TOP_Z - tt / 2.0),
                 (0.88, 0.88, 0.875), mat="table_white")
        top = self._plain("esd_top", ESD_MAT[0], 0.0, ESD_MAT[1])
        self._bind(st.GetPrimAtPath("/World/Table"), self.cell.MATS[top])
        if self.materials_first:
            self._add_materials()
        bg = stage.BACKGROUNDS.get(background)
        if bg is not None:
            from isaacsim.core.utils.stage import add_reference_to_stage
            from isaacsim.storage.native import get_assets_root_path
            add_reference_to_stage(usd_path=get_assets_root_path() + bg["usd"], prim_path=stage.ENV_PRIM)
            cell.place(st.GetPrimAtPath(stage.ENV_PRIM), bg["offset"], bg["yaw"])
            stage.tidy_background(st, bg)
            stage.add_table_frame(st, cell)
            UsdGeom.Imageable(st.GetPrimAtPath("/World/Floor")).MakeInvisible()
            dome = st.GetPrimAtPath("/World/DomeLight")
            if dome.IsValid():
                dome.GetAttribute("inputs:intensity").Set(250.0)

    def _add_materials(self):
        for name, (diff, metal, rough) in self.materials.items():
            self._plain(name, diff, metal, rough)

    def _build_arm(self):
        from pxr import UsdPhysics
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.storage.native import get_assets_root_path
        add_reference_to_stage(usd_path=get_assets_root_path() + XARM_USD, prim_path=ROBOT)
        self.cell.place(self.stage.GetPrimAtPath(ROBOT), (0.0, 0.0, C.TABLE_TOP_Z), 0.0)
        grip = self.stage.GetPrimAtPath(ROBOT + "/gripper")
        if grip.IsValid():
            grip.SetActive(False)                 # the task's tool replaces it
        for i in range(1, 7):                     # stiff position drives: the arm tracks
            d = UsdPhysics.DriveAPI.Get(self.stage.GetPrimAtPath(f"{ROBOT}/joints/joint{i}"), "angular")
            d.GetStiffnessAttr().Set(4000.0)
            d.GetDampingAttr().Set(80.0)
            d.GetMaxForceAttr().Set(400.0)

    # ---- primitives (positions in the base frame unless *_local) ---------------------------
    def _w(self, p):
        return (float(p[0]), float(p[1]), float(p[2]) + C.TABLE_TOP_Z)

    def _plain(self, key, rgb, metal=0.0, rough=0.5):
        if key not in self.cell.MATS:
            from isaacsim.core.api.materials import OmniPBR
            pbr = OmniPBR(prim_path=f"/World/Looks/{key}", name=key, color=np.array(rgb))
            pbr.set_metallic_constant(metal)
            pbr.set_reflection_roughness(rough)
            self.cell.MATS[key] = pbr.material
        return key

    def _tex(self, name, rough):
        key = f"{self.tex_prefix}_{name}"
        if key not in self._mats:
            from pxr import Sdf
            from isaacsim.core.api.materials import OmniPBR
            pbr = OmniPBR(prim_path=f"/World/Looks/{key.replace('.', '_')}", name=key, color=np.ones(3))
            pbr.set_metallic_constant(0.0)
            pbr.set_reflection_roughness(rough)
            pbr.set_project_uvw(False)
            pbr.shaders_list[0].CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(str(self.textures / f"{name}.png")))
            self._mats[key] = pbr.material
        return self._mats[key]

    def _bind(self, prim, material):
        from pxr import UsdShade
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)

    def _box(self, path, size, center, mat, collision=True):
        return self.cell.box(self.stage, path, size, self._w(center), (0.5, 0.5, 0.5),
                             collision=collision, mat=mat)

    def _xform(self, path, pos, yaw_deg):
        from pxr import UsdGeom, Gf
        x = UsdGeom.Xform.Define(self.stage, path)
        x.AddTranslateOp().Set(Gf.Vec3d(*self._w(pos)))
        x.AddRotateZOp().Set(float(yaw_deg))
        return x

    def _box_local(self, path, size, center, mat, coll=False):
        from pxr import UsdGeom, UsdPhysics, Gf
        cube = UsdGeom.Cube.Define(self.stage, path)
        cube.CreateSizeAttr(1.0)
        x = UsdGeom.Xformable(cube.GetPrim())
        x.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        x.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        if coll:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        self._bind(cube.GetPrim(), self.cell.MATS[mat])
        return cube

    def _cyl(self, path, r, h, center, mat):
        from pxr import UsdGeom, Gf
        c = UsdGeom.Cylinder.Define(self.stage, path)
        c.CreateAxisAttr("Z")
        c.CreateRadiusAttr(float(r))
        c.CreateHeightAttr(float(h))
        UsdGeom.Xformable(c.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        self._bind(c.GetPrim(), self.cell.MATS[mat])
        return c

    def _disc_local(self, path, r, center, mat):
        return self._cyl(path, r, 0.0004, center, mat)

    def _quad_local(self, path, center, size, material, rot90=False):
        from pxr import UsdGeom, Gf, Sdf
        w, h = size[0] / 2, size[1] / 2
        if rot90:          # texture "up" along -x (it reads from the robot's side)
            pts = [(-w, h), (-w, -h), (w, -h), (w, h)]
        else:
            pts = [(-w, -h), (w, -h), (w, h), (-w, h)]
        m = UsdGeom.Mesh.Define(self.stage, path)
        m.CreatePointsAttr([Gf.Vec3f(float(center[0] + a), float(center[1] + b), float(center[2]))
                            for a, b in pts])
        m.CreateFaceVertexCountsAttr([4])
        m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        m.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        st = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                  UsdGeom.Tokens.vertex)
        st.Set([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
        self._bind(m.GetPrim(), material)

    def _mesh(self, path, V, F, mat):
        """A triangle mesh, local to its parent (e.g. the flange)."""
        from pxr import UsdGeom, Vt, Gf
        m = UsdGeom.Mesh.Define(self.stage, path)
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(V, np.float32)))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(F.reshape(-1), np.int32)))
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateExtentAttr([Gf.Vec3f(*map(float, V.min(0))), Gf.Vec3f(*map(float, V.max(0)))])
        self._bind(m.GetPrim(), self.cell.MATS[mat])

    def _segment(self, path, a, b, r, mat):
        """A cylinder from a to b (base frame)."""
        from pxr import UsdGeom, Gf
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        n = float(np.linalg.norm(d))
        c = UsdGeom.Cylinder.Define(self.stage, path)
        c.CreateAxisAttr("Z")
        c.CreateRadiusAttr(float(r))
        c.CreateHeightAttr(n + r)
        z = d / max(n, 1e-9)
        axis = np.cross([0.0, 0.0, 1.0], z)
        s = float(np.linalg.norm(axis))
        ang = math.degrees(math.atan2(s, float(z[2])))
        xf = UsdGeom.Xformable(c.GetPrim())
        xf.AddTranslateOp().Set(Gf.Vec3d(*self._w((a + b) / 2)))
        if s > 1e-9:
            q = Gf.Rotation(Gf.Vec3d(*(axis / s)), ang).GetQuat()
            xf.AddOrientOp().Set(Gf.Quatf(q))
        self._bind(c.GetPrim(), self.cell.MATS[mat])

    # ---- runtime ----------------------------------------------------------------------
    def finalize(self):
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.sensors.camera import Camera
        cams = self.cameras()
        self.cams = {v: Camera(prim_path=cams[v][0], resolution=cams[v][1]["resolution"])
                     for v in self.views}
        self.world.reset()
        for v, c in self.cams.items():
            c.initialize()
            if v == "top":
                c.add_distance_to_image_plane_to_frame()
        art = SingleArticulation(prim_path=ROBOT, name="xarm6")
        art.initialize()
        names = list(art.dof_names)
        self.art = art
        self.arm_idx = [names.index(f"joint{i}") for i in range(1, 7)]
        q = art.get_joint_positions()
        q[self.arm_idx] = self.home_q
        art.set_joint_positions(q)
        n = int(self.settle_s / PHYSICS_DT)
        for k in range(n):
            self.command(self.home_q)
            self.world.step(render=k >= n - 20)

    def command(self, q6):
        from isaacsim.core.utils.types import ArticulationAction
        full = self.art.get_joint_positions().copy()
        full[self.arm_idx] = q6
        self.art.apply_action(ArticulationAction(joint_positions=full))

    def step(self, q6, n, cb=None):
        self.command(q6)
        for _ in range(n):
            self.world.step(render=False)
            self.t += self.dt
            if cb is not None:
                cb(self.t)

    def joint_positions(self):
        return np.asarray(self.art.get_joint_positions()[self.arm_idx], float)

    def render(self, views=None, depth=False, frames=1):
        import omni.replicator.core as rep
        views = self.views if views is None else views
        stage.check_render_settings(*self.look)
        rep.orchestrator.step(rt_subframes=max(1, int(frames)), pause_timeline=False)
        out = {}
        for v in views:
            c = self.cams.get(v)
            if c is None:
                continue
            rgba = c.get_rgba()
            if rgba is not None and rgba.size:
                out[v] = np.asarray(rgba)[:, :, :3].astype(np.uint8)
            if depth and v == "top":
                d = c.get_depth()
                if d is not None:
                    out["top_depth"] = np.asarray(d, np.float32)
        return out

    def camera_model(self, view):
        c = self.cams[view]
        K_ = np.asarray(c.get_intrinsics_matrix(), float)
        p, q = c.get_world_pose(camera_axes="ros")
        w, x, y, z = (float(v) for v in q)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = np.asarray(p, float) - [0.0, 0.0, C.TABLE_TOP_Z]
        return K_, T

    def close(self):
        self.app.close()
