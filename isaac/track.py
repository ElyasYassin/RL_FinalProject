"""Author a course (from legocar.courses) as a USD asset: tile floor, walls, boxes.

The same Course object drives the 2D simulator, so a course is identical in both.
Floor: vinyl composition tile like the calibration surface (12 in tiles, speckled).
Walls: white foam board, 0.30 m tall, 6 mm thick. Obstacles: cardboard boxes.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageFilter
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics

from usd_helpers import bind, box, hex_color, mesh, physics_material, preview_material, set_xform

TILE = 0.3048            # m (12 in)
TILES_PER_TEX = 4
WALL_H, WALL_T = 0.30, 0.006


def make_tile_texture(path: str, px_per_tile: int = 512, seed: int = 0) -> str:
    """Speckled off-white VCT texture, TILES_PER_TEX x TILES_PER_TEX tiles."""
    rng = np.random.default_rng(seed)
    n = px_per_tile * TILES_PER_TEX
    base = np.array([214, 210, 199], dtype=np.float32)
    img = np.empty((n, n, 3), dtype=np.float32)
    for i in range(TILES_PER_TEX):
        for j in range(TILES_PER_TEX):
            tone = base + rng.normal(0, 3.0) + rng.normal(0, 1.5, 3)
            img[i * px_per_tile:(i + 1) * px_per_tile, j * px_per_tile:(j + 1) * px_per_tile] = tone
    # low-frequency mottling
    mott = rng.normal(0, 1, (n // 32, n // 32)).astype(np.float32)
    mott = np.asarray(Image.fromarray(mott).resize((n, n), Image.BICUBIC))
    img += 4.0 * mott[..., None]
    # chips: small darker / lighter flecks typical of VCT
    for color, count, rmax in (((120, 118, 112), 9000, 2), ((170, 165, 152), 14000, 2),
                               ((240, 238, 232), 9000, 2), ((80, 78, 74), 2500, 1)):
        ys, xs = rng.integers(0, n, count), rng.integers(0, n, count)
        rs = rng.integers(1, rmax + 1, count)
        for y, x, r in zip(ys, xs, rs):
            img[max(0, y - r):y + r, max(0, x - r):x + r] = color
    img = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7)), dtype=np.float32)
    # seams
    for k in range(TILES_PER_TEX + 1):
        p = min(k * px_per_tile, n - 1)
        img[max(0, p - 1):p + 1, :] *= 0.86
        img[:, max(0, p - 1):p + 1] *= 0.86
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)
    return path


def _wall_mesh(segs: np.ndarray, h: float, t: float):
    pts, quads = [], []
    for (p0, p1) in segs:
        d = p1 - p0
        L = np.linalg.norm(d)
        if L < 1e-6:
            continue
        u = d / L
        n = np.array([-u[1], u[0]]) * t / 2
        # extend slightly so neighbouring segments overlap at joints
        a, b = p0 - u * t / 2, p1 + u * t / 2
        base = len(pts)
        for q in (a - n, b - n, b + n, a + n):
            pts.append((q[0], q[1], 0.0))
        for q in (a - n, b - n, b + n, a + n):
            pts.append((q[0], q[1], h))
        for f in ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)):
            quads.append([base + i for i in f])
    return np.array(pts), np.array(quads)


def build_track(path: str, course, texture_rel: str = "textures/vct_tile.png", wall_h: float = WALL_H,
                floor_roughness: float = 0.35) -> str:
    """wall_h: 0.508 m for the real-car layouts (20 x 30 in boards on the long edge). The lidar
    plane is at 0.14 m, so wall height changes nothing the lidar or the car can touch."""
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Track").GetPrim()
    stage.SetDefaultPrim(root)

    tex_abs = os.path.join(os.path.dirname(path), texture_rel)
    os.makedirs(os.path.dirname(tex_abs), exist_ok=True)
    if not os.path.exists(tex_abs):
        make_tile_texture(tex_abs)

    floor_mat = preview_material(stage, "/Track/Looks/vct", (0.7, 0.7, 0.7), roughness=floor_roughness,
                                 texture="./" + texture_rel)
    wall_mat = preview_material(stage, "/Track/Looks/foam_board", hex_color("F4F4F1"), roughness=0.7)
    card_mat = preview_material(stage, "/Track/Looks/cardboard", hex_color("B08350"), roughness=0.85)
    tape_mat = preview_material(stage, "/Track/Looks/tape", hex_color("C9A36A"), roughness=0.3, clearcoat=0.4)
    tile_phys = physics_material(stage, "/Track/Looks/phys_tile", 0.8, 0.7)
    board_phys = physics_material(stage, "/Track/Looks/phys_board", 0.5, 0.4)

    # floor covering the course with a margin
    allp = course.walls.reshape(-1, 2)
    lo, hi = allp.min(0) - 1.5, allp.max(0) + 1.5
    lo = np.floor(lo / TILE) * TILE
    hi = np.ceil(hi / TILE) * TILE
    fp = np.array([[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]])
    st = fp[:, :2] / (TILE * TILES_PER_TEX)
    mesh(stage, "/Track/floor", fp, [4], [0, 1, 2, 3], normals=[(0, 0, 1)] * 4, st=st, mat=floor_mat)
    fc = box(stage, "/Track/floor_collision", ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, -0.05),
             (hi[0] - lo[0], hi[1] - lo[1], 0.1))
    UsdGeom.Imageable(fc.GetPrim()).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(fc.GetPrim())
    bind(fc.GetPrim(), tile_phys, "physics")

    # walls
    wp, wq = _wall_mesh(course.walls, wall_h, WALL_T)
    w = mesh(stage, "/Track/walls", wp, [4] * len(wq), wq.ravel(), mat=wall_mat)
    UsdPhysics.CollisionAPI.Apply(w.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(w.GetPrim()).CreateApproximationAttr("none")
    bind(w.GetPrim(), board_phys, "physics")

    # cardboard boxes, height 0.18-0.30 m
    rng = np.random.default_rng(len(course.boxes))
    UsdGeom.Xform.Define(stage, "/Track/boxes")
    for k, (cx, cy, th, sx, sy) in enumerate(course.boxes):
        h = float(rng.uniform(0.18, 0.30))
        bp = f"/Track/boxes/box_{k}"
        bx = UsdGeom.Xform.Define(stage, bp).GetPrim()
        set_xform(bx, (cx, cy, 0.0), rot_deg_xyz=(0, 0, np.rad2deg(th)))
        b = box(stage, bp + "/body", (0, 0, h / 2), (sx, sy, h), card_mat)
        box(stage, bp + "/tape", (0, 0, h + 0.0004), (sx + 0.001, 0.048, 0.0008), tape_mat)
        UsdPhysics.CollisionAPI.Apply(b.GetPrim())
        bind(b.GetPrim(), board_phys, "physics")

    # store the centerline for tools that read the asset
    root.CreateAttribute("legocar:centerline", __import__("pxr").Sdf.ValueTypeNames.Float2Array).Set(
        [Gf.Vec2f(*map(float, p)) for p in course.centerline])
    root.CreateAttribute("legocar:width", __import__("pxr").Sdf.ValueTypeNames.Float).Set(float(course.width))
    stage.GetRootLayer().Save()
    return path


def build_scene(path: str, car_rel: str, track_rel: str, start_pose, extra_refs=()) -> str:
    """Scene that references the car and track assets, with lights and a physics scene.

    extra_refs: (prim_path, asset_rel) pairs to reference too, e.g. the visual-only room."""
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)

    ps = UsdPhysics.Scene.Define(stage, "/physicsScene")
    ps.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    ps.CreateGravityMagnitudeAttr(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
    px.CreateTimeStepsPerSecondAttr(240)
    px.CreateSolverTypeAttr("TGS")
    px.CreateEnableGPUDynamicsAttr(False)
    px.CreateBroadphaseTypeAttr("MBP")

    track = stage.DefinePrim("/World/Track", "Xform")
    track.GetReferences().AddReference(track_rel)
    car = stage.DefinePrim("/World/LegoCar", "Xform")
    car.GetReferences().AddReference(car_rel)
    x, y, th = start_pose
    set_xform(car, (x, y, 0.002), rot_deg_xyz=(0, 0, np.rad2deg(th)))
    for prim_path, rel in extra_refs:
        stage.DefinePrim(prim_path, "Xform").GetReferences().AddReference(rel)

    # indoor lighting: soft dome plus overhead panels
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/dome")
    dome.CreateIntensityAttr(450.0)
    dome.CreateColorAttr(Gf.Vec3f(0.95, 0.97, 1.0))
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/key")
    sun.CreateIntensityAttr(1800.0)
    sun.CreateAngleAttr(8.0)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.97, 0.92))
    set_xform(sun.GetPrim(), (0, 0, 0), rot_deg_xyz=(35, 0, 30))
    stage.GetRootLayer().Save()
    return path
