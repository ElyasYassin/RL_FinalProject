"""Small USD authoring helpers: transforms, primitives, preview-surface materials."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def hex_color(h: str):
    h = h.lstrip("#")
    return srgb_to_linear([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def set_xform(prim, translate=(0, 0, 0), rot_deg_xyz=None, quat=None, scale=None):
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, translate)))
    if quat is not None:
        x.AddOrientOp().Set(Gf.Quatf(*map(float, quat)))
    elif rot_deg_xyz is not None:
        x.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot_deg_xyz)))
    if scale is not None:
        x.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def preview_material(stage, path: str, color, roughness=0.4, metallic=0.0, clearcoat=0.0,
                     emissive=None, opacity=1.0, texture: str | None = None):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    if clearcoat:
        sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(float(clearcoat))
        sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.1)
    if emissive is not None:
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    if opacity < 1.0:
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if texture:
        st = UsdShade.Shader.Define(stage, path + "/st")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/tex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, color)))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def physics_material(stage, path: str, static_friction: float, dynamic_friction: float, restitution: float = 0.0):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static_friction)
    api.CreateDynamicFrictionAttr(dynamic_friction)
    api.CreateRestitutionAttr(restitution)
    return mat


def bind(prim, mat, purpose: str | None = None):
    api = UsdShade.MaterialBindingAPI.Apply(prim)
    if purpose:
        api.Bind(mat, UsdShade.Tokens.weakerThanDescendants, purpose)
    else:
        api.Bind(mat)


def box(stage, path, center, size, mat=None, rot_deg_xyz=None):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    set_xform(c.GetPrim(), center, rot_deg_xyz=rot_deg_xyz, scale=size)
    h = np.asarray(size) / 2
    c.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    if mat is not None:
        bind(c.GetPrim(), mat)
    return c


def _cyl_mesh(radius: float, height: float, n: int):
    """Smooth cylinder along +z: side ring with radial normals, flat caps."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    h = height / 2
    ring = np.stack([radius * c, radius * s], 1)
    pts = np.concatenate([
        np.c_[ring, np.full(n, -h)], np.c_[ring, np.full(n, h)],      # side
        np.c_[ring, np.full(n, -h)], np.c_[ring, np.full(n, h)],      # caps
    ])
    nrm = np.concatenate([np.c_[c, s, np.zeros(n)]] * 2 + [np.tile([0, 0, -1.0], (n, 1)), np.tile([0, 0, 1.0], (n, 1))])
    counts, idx = [], []
    for i in range(n):
        j = (i + 1) % n
        counts.append(4)
        idx += [i, j, n + j, n + i]
    counts.append(n); idx += [2 * n + i for i in range(n)][::-1]
    counts.append(n); idx += [3 * n + i for i in range(n)]
    return pts, nrm, counts, idx


_AXIS_PERM = {"Z": (0, 1, 2), "X": (2, 0, 1), "Y": (1, 2, 0)}  # cyclic: keeps winding


def cylinder(stage, path, center, radius, height, axis="Z", mat=None, rot_deg_xyz=None, segments=None):
    """Cylinder as a finely tessellated mesh (RTX renders small UsdGeom.Cylinders as polygons)."""
    n = segments or int(np.clip(2 * np.pi * radius / 0.0012, 24, 96))
    pts, nrm, counts, idx = _cyl_mesh(float(radius), float(height), n)
    perm = _AXIS_PERM[axis]
    pts = pts[:, perm]
    nrm = nrm[:, perm]
    m = mesh(stage, path, pts, counts, idx, normals=nrm, mat=mat)
    set_xform(m.GetPrim(), center, rot_deg_xyz=rot_deg_xyz)
    return m


def annulus(stage, path, center, r_in, r_out, thickness, axis="Y", mat=None, segments=96):
    """Flat ring (both faces plus outer edge), e.g. a rim lip."""
    a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    h = thickness / 2
    pts, nrm, counts, idx = [], [], [], []
    for z, nz in ((h, 1.0), (-h, -1.0)):
        base = len(pts)
        for rr in (r_in, r_out):
            for k in range(segments):
                pts.append((rr * c[k], rr * s[k], z)); nrm.append((0, 0, nz))
        for k in range(segments):
            j = (k + 1) % segments
            q = [base + k, base + segments + k, base + segments + j, base + j]
            counts.append(4); idx += q if nz > 0 else q[::-1]
    base = len(pts)
    for z in (-h, h):
        for k in range(segments):
            pts.append((r_out * c[k], r_out * s[k], z)); nrm.append((c[k], s[k], 0))
    for k in range(segments):
        j = (k + 1) % segments
        counts.append(4); idx += [base + k, base + j, base + segments + j, base + segments + k]
    perm = _AXIS_PERM[axis]
    pts = np.asarray(pts)[:, perm]; nrm = np.asarray(nrm)[:, perm]
    m = mesh(stage, path, pts, counts, idx, normals=nrm, mat=mat)
    set_xform(m.GetPrim(), center)
    return m


def mesh(stage, path, points, counts, indices, normals=None, st=None, mat=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    m.CreateFaceVertexCountsAttr([int(c) for c in counts])
    m.CreateFaceVertexIndicesAttr([int(i) for i in indices])
    m.CreateSubdivisionSchemeAttr("none")
    pts = np.asarray(points)
    m.CreateExtentAttr([Gf.Vec3f(*map(float, pts.min(0))), Gf.Vec3f(*map(float, pts.max(0)))])
    if normals is not None:
        m.CreateNormalsAttr([Gf.Vec3f(*map(float, n)) for n in normals])
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    if st is not None:
        pv = UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set([Gf.Vec2f(*map(float, t)) for t in st])
    if mat is not None:
        bind(m.GetPrim(), mat)
    return m


def curve(stage, path, points, width, mat=None):
    c = UsdGeom.BasisCurves.Define(stage, path)
    c.CreateTypeAttr("cubic")
    c.CreateBasisAttr("bspline")
    c.CreateCurveVertexCountsAttr([len(points)])
    c.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    c.CreateWidthsAttr([float(width)])
    c.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    pts = np.asarray(points)
    c.CreateExtentAttr([Gf.Vec3f(*map(float, pts.min(0) - width)), Gf.Vec3f(*map(float, pts.max(0) + width))])
    if mat is not None:
        bind(c.GetPrim(), mat)
    return c


def vertex_normals(points: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Smooth per-vertex normals for a quad mesh (quads: (F, 4) indices)."""
    p = points
    n = np.cross(p[quads[:, 2]] - p[quads[:, 0]], p[quads[:, 3]] - p[quads[:, 1]])
    vn = np.zeros_like(p)
    for k in range(4):
        np.add.at(vn, quads[:, k], n)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return vn
