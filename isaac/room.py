"""A furnished lab room around a course, for renders and the --gui view.

Everything here is visual only: no prim gets a collider, so Isaac's lidar (PhysX
raycasts) and the car's physics are exactly what they are without the room. The room
shell (walls, ceiling) doesn't cast shadows either, so the scene's dome and key light
still light the course as before; ceiling panels and windows add their own light.

The room is sized to the course (walls MARGIN beyond it on every side) and furniture is
only placed where it keeps clear of the corridor, so it works for any course preset.
For the real-car layouts, dress_real_course() adds what the build sheet describes:
board joints every 0.762 m and painter's tape at the base.

  info = build_room(path, course, seed=0)      # writes room.usd (+ textures/room_*.png)
"""

from __future__ import annotations

import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

from track import TILE, TILES_PER_TEX, make_tile_texture
from usd_helpers import annulus, box, curve, cylinder, hex_color, mesh, preview_material, set_xform

MARGIN = 2.2            # m from the course's bounding box to the room walls
ROOM_H = 2.9            # m, drop ceiling height
BLOCK_W, BLOCK_H, JOINT = 0.4064, 0.2032, 0.010     # 16 x 8 in concrete block, 10 mm joints
CMU_TEX_M = 4 * BLOCK_W                             # texture covers 4 blocks x 8 courses
GRID_X, GRID_Y = 0.6096, 1.2192                     # 2 x 4 ft ceiling grid
BOARD_LEN, BOARD_H, BOARD_T = 0.762, 0.508, 0.005   # 20 x 30 in foam board on its long edge


# ------------------------------------------------------------------ small helpers
def _nm(name: str) -> str:
    """USD prim names allow only letters, digits and underscores."""
    return re.sub(r"[^A-Za-z0-9_]", "_", name.replace("+", "p").replace("-", "m"))   # keep +/- distinct


def _no_shadow(prim):
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)


def _quad(stage, path, corners, normal, st=None, mat=None, shadow=True):
    """One quad; corners counter-clockwise seen from the normal side."""
    m = mesh(stage, path, corners, [4], [0, 1, 2, 3], normals=[normal] * 4, st=st, mat=mat)
    m.CreateDoubleSidedAttr(True)
    if not shadow:
        _no_shadow(m.GetPrim())
    return m


def _font(size, hand=False):
    names = (["segoepr.ttf", "comic.ttf"] if hand else []) + ["arial.ttf", "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Frame:
    """Local frame on a room wall: x along the wall, y into the room, z up."""

    def __init__(self, origin, t, length):
        self.o = np.asarray(origin, float)
        self.t = np.asarray(t, float)
        self.n = np.array([-self.t[1], self.t[0]])      # inward (walls run counter-clockwise)
        self.length = float(length)
        self.yaw = float(np.degrees(np.arctan2(self.t[1], self.t[0])))

    def world(self, x, y):
        return self.o + x * self.t + y * self.n

    def xform(self, stage, path, x, y=0.0, z=0.0):
        p = self.world(x, y)
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        set_xform(prim, (p[0], p[1], z), rot_deg_xyz=(0, 0, self.yaw))
        return path


# ------------------------------------------------------------------ textures
def make_cmu_texture(path, px=1024, seed=1):
    """Painted concrete block, running bond; seamless over CMU_TEX_M x CMU_TEX_M."""
    rng = np.random.default_rng(seed)
    m = CMU_TEX_M / px
    yy, xx = (np.mgrid[0:px, 0:px] + 0.5) * m
    row = (yy // BLOCK_H).astype(int)
    xs = xx - np.where(row % 2 == 1, BLOCK_W / 2, 0.0)
    col = np.floor(xs / BLOCK_W).astype(int) % 4
    tone = rng.normal(0, 2.0, (8, 4))
    img = np.empty((px, px, 3), np.float32)
    img[:] = (228, 224, 214)
    img += tone[row % 8, col][..., None]
    pores = rng.normal(0, 1, (px // 2, px // 2)).astype(np.float32)
    pores = np.asarray(Image.fromarray(pores).resize((px, px), Image.BILINEAR))
    img += 2.5 * pores[..., None]
    n = 6000
    ys, xs_ = rng.integers(0, px, n), rng.integers(0, px, n)
    img[ys, xs_] *= 0.9
    uj, vj = np.mod(xs, BLOCK_W), np.mod(yy, BLOCK_H)
    d = np.minimum(np.minimum(uj, BLOCK_W - uj), np.minimum(vj, BLOCK_H - vj))
    img[d < JOINT / 2] *= 0.88
    img[(d >= JOINT / 2) & (d < JOINT / 2 + 0.003)] *= 0.95
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    out.save(path)
    return path


def make_whiteboard_texture(path, w=2048, h=1024):
    """Marker notes about the project, as they might be on the lab's whiteboard."""
    img = Image.new("RGB", (w, h), (247, 248, 246))
    d = ImageDraw.Draw(img)
    blue, black, red, green = (30, 60, 160), (35, 35, 40), (190, 40, 40), (30, 120, 60)
    big, mid = _font(64, hand=True), _font(46, hand=True)
    d.text((70, 40), "Sim-to-real: LEGO lidar car", font=big, fill=blue)
    d.line([(70, 125), (900, 125)], fill=blue, width=5)
    # car with lidar rays
    cx, cy = 360, 520
    d.rectangle([cx - 150, cy - 80, cx + 150, cy + 80], outline=black, width=6)
    for wx in (-100, 100):
        for wy in (-95, 95):
            d.rectangle([cx + wx - 40, cy + wy - 18, cx + wx + 40, cy + wy + 18], fill=black)
    d.ellipse([cx + 70, cy - 22, cx + 114, cy + 22], outline=red, width=6)
    for ang in np.linspace(-1.2, 1.2, 9):
        d.line([(cx + 92, cy), (cx + 92 + 330 * np.cos(ang), cy + 330 * np.sin(ang))], fill=red, width=3)
    d.text((40, cy + 125), "36 sectors, 10 Hz", font=mid, fill=red)
    d.text((1000, 180), "obs = lidar/3m + last 3 actions", font=mid, fill=black)
    d.text((1000, 260), "a = [steer, throttle 30-60%]", font=mid, fill=black)
    d.text((1000, 340), "r = +10/m progress - 10 crash", font=mid, fill=red)
    d.text((1000, 420), "DR: latency, motor lag, steer rate", font=mid, fill=green)
    # success-rate sketch
    x0, y0, x1, y1 = 1020, 960, 1900, 620
    d.line([(x0, y0), (x1, y0)], fill=black, width=4)
    d.line([(x0, y0), (x0, y1 - 20)], fill=black, width=4)
    xs = np.linspace(0, 1, 40)
    pts = [(x0 + 10 + v * (x1 - x0 - 20), y0 - 20 - (y0 - y1) * (0.72 * (1 - np.exp(-4 * v)))) for v in xs]
    d.line(pts, fill=green, width=6)
    d.line([(x0, y0 - 0.42 * (y0 - y1)), (x1, y0 - 0.42 * (y0 - y1))], fill=red, width=3)
    d.text((x1 - 260, y0 - 0.42 * (y0 - y1) + 8), "FTG 42%", font=mid, fill=red)
    d.text((x0 + 20, y1 - 60), "success vs steps", font=mid, fill=green)
    d.text((70, 880), "Sun: car tests!", font=big, fill=red)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    img.save(path)
    return path


def make_screen_texture(path, w=1024, h=640):
    """Laptop screen: a dark dashboard with a rising training curve."""
    img = Image.new("RGB", (w, h), (24, 26, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 44], fill=(40, 44, 52))
    f, fs = _font(26), _font(20)
    d.text((16, 9), "rollout/success_rate", font=f, fill=(220, 220, 225))
    x0, y0, x1, y1 = 70, 580, 980, 90
    for k in range(6):
        y = y0 - k * (y0 - y1) / 5
        d.line([(x0, y), (x1, y)], fill=(55, 58, 66), width=1)
        d.text((14, y - 12), f"{k / 5:.1f}", font=fs, fill=(150, 150, 160))
    rng = np.random.default_rng(3)
    v = np.linspace(0, 1, 200)
    yv = 0.74 * (1 - np.exp(-3.5 * v)) + rng.normal(0, 0.03, v.size)
    d.line([(x0 + t * (x1 - x0), y0 - y * (y0 - y1)) for t, y in zip(v, yv)], fill=(255, 140, 40), width=3)
    img.save(path)
    return path


def make_exit_texture(path):
    img = Image.new("RGB", (512, 200), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.text((256, 100), "EXIT", font=_font(150), fill=(220, 20, 20), anchor="mm")
    img.save(path)
    return path


# ------------------------------------------------------------------ keep-out test
class Clearance:
    """Is a footprint clear of the course (corridor and walls)?"""

    def __init__(self, course, margin=0.35):
        self.segs = np.concatenate([course.walls, course.obstacles]) if len(course.obstacles) else course.walls
        self.cl = course.centerline
        self.half = 0.5 * course.width
        self.margin = margin

    def _seg_dist(self, p):
        a, b = self.segs[:, 0], self.segs[:, 1]
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
        return np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1))

    def ok(self, pts):
        for p in pts:
            if self._seg_dist(p) < self.margin:
                return False
            if np.min(np.linalg.norm(self.cl - p, axis=1)) < self.half + self.margin:
                return False
        return True


def _footprint(frame, x0, x1, y0, y1, n=4):
    return [frame.world(x, y) for x in np.linspace(x0, x1, n) for y in np.linspace(y0, y1, max(2, n // 2))]


# ------------------------------------------------------------------ furniture
class Builder:
    def __init__(self, stage, root, course, rng):
        self.st, self.root, self.rng = stage, root, rng
        self.clear = Clearance(course)
        self.k = 0
        L = f"{root}/Looks"
        pm = lambda name, *a, **kw: preview_material(stage, f"{L}/{name}", *a, **kw)  # noqa: E731
        self.m = {
            "base": pm("cove_base", hex_color("3B3B3D"), roughness=0.55),
            "ceiling": pm("ceiling_tile", hex_color("EFEEE9"), roughness=0.95),
            "tbar": pm("tbar", hex_color("E4E4E0"), roughness=0.35, metallic=0.3),
            "panel": pm("led_panel", (1, 1, 1), roughness=0.5, emissive=(9.0, 8.8, 8.3)),
            "white": pm("white_metal", hex_color("F1F1EE"), roughness=0.4),
            "alu": pm("aluminum", hex_color("B9BDC1"), roughness=0.35, metallic=0.9),
            "chrome": pm("chrome", hex_color("D8DADC"), roughness=0.15, metallic=1.0),
            "steel": pm("brushed_steel", hex_color("A9ADB1"), roughness=0.35, metallic=1.0),
            "blind": pm("blind_slat", hex_color("ECECE6"), roughness=0.45),
            "sky": pm("window_sky", (1, 1, 1), roughness=1.0, emissive=(5.0, 5.6, 6.6)),
            "wood": pm("door_wood", hex_color("A26D3E"), roughness=0.45, clearcoat=0.3),
            "frame": pm("hollow_metal", hex_color("6E747B"), roughness=0.45, metallic=0.4),
            "laminate": pm("laminate", hex_color("CDBE9F"), roughness=0.5, clearcoat=0.1),
            "edge": pm("edge_band", hex_color("4A4036"), roughness=0.5),
            "black": pm("powder_black", hex_color("232325"), roughness=0.5),
            "seat": pm("chair_shell", hex_color("2D4A6B"), roughness=0.55),
            "uv": pm("unit_vent", hex_color("D6D0C2"), roughness=0.6),
            "grille": pm("grille", hex_color("8E8A80"), roughness=0.6),
            "red": pm("extinguisher_red", hex_color("C0151B"), roughness=0.3, clearcoat=0.5),
            "card": pm("cardboard", hex_color("B08350"), roughness=0.85),
            "foam": pm("foam_board", hex_color("F4F4F1"), roughness=0.7),
            "tape": pm("painters_tape", hex_color("3C7FD0"), roughness=0.6),
            "seam": pm("board_seam", hex_color("B9B9B4"), roughness=0.8),
            "bin_gray": pm("bin_gray", hex_color("5C6166"), roughness=0.6),
            "bin_blue": pm("bin_blue", hex_color("1F5FB0"), roughness=0.5),
            "clock_face": pm("clock_face", hex_color("FAFAF7"), roughness=0.3),
            "plastic": [pm(f"bin_{c}", hex_color(c), roughness=0.45) for c in ("D23B2F", "F2C230", "2F6FD2", "3C9A4B", "E0E0DC")],
        }

    def path(self, name):
        self.k += 1
        return f"{self.root}/items/{name}_{self.k}"

    def tex_mat(self, name, tex_rel, emissive=False, roughness=0.3):
        mat = preview_material(self.st, f"{self.root}/Looks/{name}", (1, 1, 1), roughness=roughness, texture=tex_rel)
        if emissive:   # route the texture into emission as well, so screens and signs glow
            sh = self.st.GetPrimAtPath(f"{self.root}/Looks/{name}/Shader")
            tex = self.st.GetPrimAtPath(f"{self.root}/Looks/{name}/tex")
            from pxr import UsdShade
            UsdShade.Shader(sh).CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                UsdShade.Shader(tex).ConnectableAPI(), "rgb")
        return mat

    # ----- floor items (return False if they would intrude on the course)
    def table(self, f, x, with_laptop=False, chairs=2):
        W, D, H = 1.52, 0.76, 0.74
        if not self.clear.ok(_footprint(f, x - W / 2, x + W / 2, 0.02, D + (0.55 if chairs else 0.0))):
            return False
        p = f.xform(self.st, self.path("table"), x, 0.02)
        box(self.st, p + "/top", (0, D / 2, H - 0.014), (W, D, 0.028), self.m["laminate"])
        box(self.st, p + "/edge", (0, D, H - 0.014), (W, 0.004, 0.028), self.m["edge"])
        for sx in (-W / 2 + 0.05, W / 2 - 0.05):
            for sy in (0.05, D - 0.05):
                box(self.st, p + "/" + _nm(f"leg_{sx:+.2f}_{sy:.2f}"), (sx, sy, (H - 0.028) / 2), (0.04, 0.04, H - 0.028), self.m["black"])
        box(self.st, p + "/rail", (0, 0.05, H - 0.09), (W - 0.1, 0.02, 0.06), self.m["black"])
        if with_laptop:
            self.laptop(p + "/laptop", (0.1 * self.rng.uniform(-1, 1), D * 0.45, H))
        if self.rng.random() < 0.7:     # water bottle
            cylinder(self.st, p + "/bottle", (-W / 2 + 0.25, D * 0.35, H + 0.11), 0.035, 0.22, mat=self.m["steel"])
        for k in range(chairs):
            cx = (k + 0.5) / chairs * W - W / 2 + self.rng.uniform(-0.08, 0.08)
            # chair back is local +y: yaw ~0 puts the back away from the table, seat facing it
            self.chair(p + "/" + _nm(f"chair_{k}"), (cx, D + 0.28 + self.rng.uniform(-0.05, 0.08), 0.0), self.rng.uniform(-15, 15))
        return True

    def chair(self, p, pos, yaw):
        UsdGeom.Xform.Define(self.st, p)
        set_xform(self.st.GetPrimAtPath(p), pos, rot_deg_xyz=(0, 0, yaw))
        box(self.st, p + "/seat", (0, 0, 0.45), (0.44, 0.42, 0.03), self.m["seat"])
        box(self.st, p + "/back", (0, 0.205, 0.68), (0.42, 0.025, 0.30), self.m["seat"], rot_deg_xyz=(-8, 0, 0))
        for sx in (-0.19, 0.19):
            for sy in (-0.18, 0.18):
                cylinder(self.st, p + "/" + _nm(f"leg_{sx:+.2f}_{sy:+.2f}"), (sx, sy, 0.22), 0.011, 0.44, mat=self.m["chrome"])
        for sx in (-0.19, 0.19):
            cylinder(self.st, p + "/" + _nm(f"post_{sx:+.2f}"), (sx, 0.2, 0.56), 0.009, 0.22, mat=self.m["chrome"])

    def laptop(self, p, pos):
        UsdGeom.Xform.Define(self.st, p)
        set_xform(self.st.GetPrimAtPath(p), pos, rot_deg_xyz=(0, 0, 180 + self.rng.uniform(-10, 10)))
        box(self.st, p + "/base", (0, 0, 0.008), (0.32, 0.22, 0.016), self.m["alu"])
        lid = UsdGeom.Xform.Define(self.st, p + "/lid").GetPrim()
        set_xform(lid, (0, 0.11, 0.016), rot_deg_xyz=(-15, 0, 0))   # opened to about 105 degrees
        box(self.st, p + "/lid/shell", (0, 0.003, 0.105), (0.32, 0.006, 0.21), self.m["alu"])
        sw, sh = 0.29, 0.18
        _quad(self.st, p + "/lid/screen", [(sw / 2, -0.0005, 0.015), (-sw / 2, -0.0005, 0.015),
                                           (-sw / 2, -0.0005, 0.015 + sh), (sw / 2, -0.0005, 0.015 + sh)],
              (0, -1, 0), st=[(1, 0), (0, 0), (0, 1), (1, 1)], mat=self.m["screen"])

    def shelf(self, f, x):
        W, D, H = 0.91, 0.46, 1.83
        if not self.clear.ok(_footprint(f, x - W / 2, x + W / 2, 0.02, D + 0.05)):
            return False
        p = f.xform(self.st, self.path("shelf"), x, 0.03)
        for sx in (-W / 2, W / 2):
            for sy in (0.0, D):
                cylinder(self.st, p + "/" + _nm(f"post_{sx:+.2f}_{sy:.2f}"), (sx, sy, H / 2), 0.0125, H, mat=self.m["chrome"])
        for i, z in enumerate((0.15, 0.68, 1.21, 1.74)):
            box(self.st, p + "/" + _nm(f"deck_{i}"), (0, D / 2, z), (W, D, 0.012), self.m["chrome"])
            for j in range(9):        # wire look: thin bars across the deck
                box(self.st, p + "/" + _nm(f"wire_{i}_{j}"), (-W / 2 + (j + 0.5) * W / 9, D / 2, z + 0.008), (0.004, D, 0.004), self.m["steel"])
            if z > 1.7:
                continue
            xcur = -W / 2 + 0.03
            while xcur < W / 2 - 0.2:
                kind = self.rng.random()
                if kind < 0.55:   # plastic parts bin
                    bw, bd, bh = self.rng.choice([0.2, 0.28, 0.38]), 0.38, self.rng.uniform(0.12, 0.2)
                    mat = self.m["plastic"][self.rng.integers(len(self.m["plastic"]))]
                else:             # cardboard box
                    bw, bd, bh = self.rng.uniform(0.2, 0.36), self.rng.uniform(0.25, 0.4), self.rng.uniform(0.15, 0.32)
                    mat = self.m["card"]
                if xcur + bw > W / 2 - 0.02:
                    break
                box(self.st, p + "/" + _nm(f"item_{i}_{xcur:.2f}"), (xcur + bw / 2, D / 2 + self.rng.uniform(-0.03, 0.03), z + 0.006 + bh / 2),
                    (bw, bd, bh), mat, rot_deg_xyz=(0, 0, self.rng.uniform(-4, 4)))
                xcur += bw + self.rng.uniform(0.02, 0.06)
        return True

    def bins(self, f, x):
        if not self.clear.ok(_footprint(f, x - 0.5, x + 0.5, 0.02, 0.5)):
            return False
        p = f.xform(self.st, self.path("bins"), x, 0.0)
        cylinder(self.st, p + "/trash", (-0.25, 0.24, 0.29), 0.19, 0.58, mat=self.m["bin_gray"])
        annulus(self.st, p + "/trash_rim", (-0.25, 0.24, 0.58), 0.17, 0.2, 0.012, axis="Z", mat=self.m["black"])
        box(self.st, p + "/recycle", (0.25, 0.2, 0.33), (0.42, 0.32, 0.66), self.m["bin_blue"])
        box(self.st, p + "/recycle_lid", (0.25, 0.2, 0.665), (0.43, 0.33, 0.015), self.m["bin_blue"])
        return True

    def spare_boards(self, f, x):
        n = 5
        if not self.clear.ok(_footprint(f, x - BOARD_LEN / 2, x + BOARD_LEN / 2, 0.0, 0.2)):
            return False
        p = f.xform(self.st, self.path("spare_boards"), x, 0.0)
        for k in range(n):
            tilt = 10 + 1.5 * k
            yb = 0.02 + 0.012 * k + BOARD_H * np.sin(np.radians(tilt))
            b = UsdGeom.Xform.Define(self.st, p + "/" + _nm(f"board_{k}")).GetPrim()
            set_xform(b, (self.rng.uniform(-0.03, 0.03), yb, 0.0), rot_deg_xyz=(-tilt, 0, 0))
            box(self.st, p + "/" + _nm(f"board_{k}/slab"), (0, 0, BOARD_H / 2), (BOARD_LEN, BOARD_T, BOARD_H), self.m["foam"])
        return True

    def box_stack(self, f, x):
        if not self.clear.ok(_footprint(f, x - 0.35, x + 0.35, 0.02, 0.6)):
            return False
        p = f.xform(self.st, self.path("box_stack"), x, 0.02)
        z = 0.0
        for k in range(self.rng.integers(2, 4)):
            w, d, h = self.rng.uniform(0.4, 0.6), self.rng.uniform(0.35, 0.5), self.rng.uniform(0.25, 0.4)
            box(self.st, p + "/" + _nm(f"box_{k}"), (self.rng.uniform(-0.04, 0.04), d / 2 + 0.01, z + h / 2), (w, d, h), self.m["card"],
                rot_deg_xyz=(0, 0, self.rng.uniform(-6, 6)))
            z += h
        return True

    def unit_ventilator(self, f, x0, x1):
        if not self.clear.ok(_footprint(f, x0, x1, 0.0, 0.35, n=8)):
            return False
        p = f.xform(self.st, self.path("unit_vent"), 0.5 * (x0 + x1), 0.0)
        L = x1 - x0
        box(self.st, p + "/body", (0, 0.16, 0.36), (L, 0.32, 0.72), self.m["uv"])
        box(self.st, p + "/grille", (0, 0.2, 0.721), (L - 0.1, 0.16, 0.004), self.m["grille"])
        for k in range(int(L / 0.6)):
            box(self.st, p + "/" + _nm(f"panel_seam_{k}"), (-L / 2 + (k + 1) * 0.6, 0.3205, 0.36), (0.004, 0.002, 0.68), self.m["grille"])
        return True

    # ----- wall-mounted items (no floor footprint)
    def window(self, f, x, w=1.22, h=1.42, sill=0.95):
        p = f.xform(self.st, self.path("window"), x, 0.0, sill)
        _quad(self.st, p + "/sky", [(-w / 2, 0.003, 0), (w / 2, 0.003, 0), (w / 2, 0.003, h), (-w / 2, 0.003, h)],
              (0, 1, 0), mat=self.m["sky"], shadow=False)
        fw = 0.05
        box(self.st, p + "/head", (0, 0.03, h + fw / 2), (w + 2 * fw, 0.06, fw), self.m["alu"])
        box(self.st, p + "/sill", (0, 0.07, -0.015), (w + 2 * fw + 0.06, 0.14, 0.03), self.m["alu"])
        for sx in (-1, 1):
            box(self.st, p + "/" + _nm(f"jamb_{sx}"), (sx * (w + fw) / 2, 0.03, h / 2), (fw, 0.06, h), self.m["alu"])
        box(self.st, p + "/mullion", (0, 0.03, h / 2), (0.03, 0.05, h), self.m["alu"])
        box(self.st, p + "/rail", (0, 0.075, h - 0.03), (w, 0.03, 0.04), self.m["blind"])
        n = int((h - 0.08) / 0.024)
        for k in range(n):
            box(self.st, p + "/" + _nm(f"slat_{k}"), (0, 0.075, 0.03 + k * 0.024), (w - 0.01, 0.025, 0.0012),
                self.m["blind"], rot_deg_xyz=(-35, 0, 0))
        light = UsdLux.RectLight.Define(self.st, p + "/light")
        light.CreateWidthAttr(w)
        light.CreateHeightAttr(h)
        light.CreateIntensityAttr(260.0)
        light.CreateColorAttr(Gf.Vec3f(0.86, 0.92, 1.0))
        set_xform(light.GetPrim(), (0, 0.11, h / 2), rot_deg_xyz=(90, 0, 0))   # emit along +y, into the room

    def whiteboard(self, f, x, w=2.44, h=1.22, z0=0.9):
        p = f.xform(self.st, self.path("whiteboard"), x, 0.0, z0)
        # facing the wall, the viewer's right is local -x, so u runs from +x to -x
        _quad(self.st, p + "/board", [(w / 2, 0.016, 0), (-w / 2, 0.016, 0), (-w / 2, 0.016, h), (w / 2, 0.016, h)],
              (0, 1, 0), st=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=self.m["whiteboard"])
        box(self.st, p + "/back", (0, 0.008, h / 2), (w, 0.014, h), self.m["white"])
        for sz in (0, h):
            box(self.st, p + "/" + _nm(f"frame_h_{sz:.1f}"), (0, 0.012, sz), (w + 0.04, 0.024, 0.02), self.m["alu"])
        for sx in (-1, 1):
            box(self.st, p + "/" + _nm(f"frame_v_{sx}"), (sx * w / 2, 0.012, h / 2), (0.02, 0.024, h + 0.04), self.m["alu"])
        box(self.st, p + "/tray", (0, 0.05, -0.02), (w * 0.6, 0.07, 0.02), self.m["alu"])
        for k, c in enumerate(("1E3CA0", "232328", "BE2828", "1E783C")):
            mat = preview_material(self.st, f"{self.root}/Looks/marker_{c}", hex_color(c), roughness=0.4)
            cylinder(self.st, p + "/" + _nm(f"marker_{k}"), (-0.3 + 0.1 * k, 0.05, -0.0), 0.009, 0.13, axis="X", mat=mat)

    def door(self, f, x):
        w, h = 0.91, 2.13
        p = f.xform(self.st, self.path("door"), x, 0.0)
        box(self.st, p + "/slab", (0, 0.012, h / 2), (w, 0.024, h), self.m["wood"])
        box(self.st, p + "/kick", (0, 0.0255, 0.13), (w - 0.06, 0.002, 0.25), self.m["steel"])
        box(self.st, p + "/lite", (0.0, 0.0255, 1.45), (0.12, 0.002, 0.7), self.m["sky"])
        fw = 0.06
        for sx in (-1, 1):
            box(self.st, p + "/" + _nm(f"jamb_{sx}"), (sx * (w + fw) / 2, 0.02, (h + fw) / 2), (fw, 0.04, h + fw), self.m["frame"])
        box(self.st, p + "/head", (0, 0.02, h + fw / 2), (w + 2 * fw, 0.04, fw), self.m["frame"])
        cylinder(self.st, p + "/rose", (w / 2 - 0.08, 0.03, 1.0), 0.03, 0.012, axis="Y", mat=self.m["steel"])
        box(self.st, p + "/lever", (w / 2 - 0.13, 0.065, 1.0), (0.12, 0.018, 0.018), self.m["steel"])
        # exit sign above the door
        box(self.st, p + "/exit_box", (0, 0.03, h + 0.28), (0.34, 0.06, 0.2), self.m["white"])
        _quad(self.st, p + "/exit_face", [(0.15, 0.0605, h + 0.2), (-0.15, 0.0605, h + 0.2),
                                          (-0.15, 0.0605, h + 0.36), (0.15, 0.0605, h + 0.36)],
              (0, 1, 0), st=[(0, 0), (1, 0), (1, 1), (0, 1)], mat=self.m["exit"])
        # light switch
        box(self.st, p + "/switch", (-w / 2 - 0.2, 0.004, 1.2), (0.07, 0.008, 0.115), self.m["white"])

    def extinguisher(self, f, x):
        p = f.xform(self.st, self.path("extinguisher"), x, 0.0)
        box(self.st, p + "/bracket", (0, 0.01, 1.05), (0.06, 0.02, 0.12), self.m["black"])
        cylinder(self.st, p + "/tank", (0, 0.09, 0.85), 0.065, 0.42, mat=self.m["red"])
        cylinder(self.st, p + "/valve", (0, 0.09, 1.09), 0.02, 0.06, mat=self.m["black"])
        curve(self.st, p + "/hose", [(0.02, 0.09, 1.1), (0.07, 0.12, 1.05), (0.08, 0.15, 0.9), (0.07, 0.15, 0.75)], 0.014, self.m["black"])
        box(self.st, p + "/sign", (0, 0.003, 1.45), (0.2, 0.006, 0.25), self.m["red"])

    def clock(self, f, x, z=2.25):
        p = f.xform(self.st, self.path("clock"), x, 0.0, z)
        cylinder(self.st, p + "/face", (0, 0.02, 0), 0.15, 0.03, axis="Y", mat=self.m["clock_face"])
        annulus(self.st, p + "/rim", (0, 0.03, 0), 0.145, 0.165, 0.045, axis="Y", mat=self.m["black"])
        for k in range(12):
            a = np.radians(30 * k)
            box(self.st, p + "/" + _nm(f"tick_{k}"), (0.125 * np.sin(a), 0.036, 0.125 * np.cos(a)), (0.006, 0.002, 0.022),
                self.m["black"], rot_deg_xyz=(0, np.degrees(a), 0))
        for name, ang, L in (("hour", 300, 0.07), ("minute", 60, 0.11)):   # 4:10, about now
            a = np.radians(ang)
            box(self.st, p + "/" + _nm(f"{name}"), (0.5 * L * np.sin(a), 0.039, 0.5 * L * np.cos(a)), (0.008, 0.002, L),
                self.m["black"], rot_deg_xyz=(0, ang, 0))

    def outlet(self, f, x):
        p = f.xform(self.st, self.path("outlet"), x, 0.0)
        box(self.st, p + "/plate", (0, 0.004, 0.4), (0.07, 0.008, 0.115), self.m["white"])


# ------------------------------------------------------------------ the room
def build_room(path: str, course, seed: int = 0, floor_tex: str = "./textures/vct_tile.png",
               floor_roughness: float = 0.35) -> dict:
    """Write room.usd (visual only) around `course`. Returns the room's bounds and prim paths.
    floor_tex / floor_roughness must match the track's floor (floors.ensure_floor) so they line up."""
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = "/Room"
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    rng = np.random.default_rng(seed)

    tex_dir = os.path.join(os.path.dirname(path), "textures")
    os.makedirs(tex_dir, exist_ok=True)
    tile = os.path.join(tex_dir, "vct_tile.png")
    if not os.path.exists(tile):
        make_tile_texture(tile)
    make_cmu_texture(os.path.join(tex_dir, "room_cmu.png"))
    make_whiteboard_texture(os.path.join(tex_dir, "room_whiteboard.png"))
    make_screen_texture(os.path.join(tex_dir, "room_screen.png"))
    make_exit_texture(os.path.join(tex_dir, "room_exit.png"))

    b = Builder(stage, root, course, rng)
    b.m["floor"] = preview_material(stage, f"{root}/Looks/floor", (0.7, 0.7, 0.7), roughness=floor_roughness, texture=floor_tex)
    b.m["cmu"] = preview_material(stage, f"{root}/Looks/cmu", (0.9, 0.9, 0.9), roughness=0.85, texture="./textures/room_cmu.png")
    b.m["whiteboard"] = b.tex_mat("whiteboard", "./textures/room_whiteboard.png", roughness=0.12)
    b.m["screen"] = b.tex_mat("screen", "./textures/room_screen.png", emissive=True, roughness=0.2)
    b.m["exit"] = b.tex_mat("exit", "./textures/room_exit.png", emissive=True, roughness=0.4)

    allp = course.walls.reshape(-1, 2)
    lo = np.floor((allp.min(0) - MARGIN) / TILE) * TILE
    hi = np.ceil((allp.max(0) + MARGIN) / TILE) * TILE
    (x0, y0), (x1, y1) = lo, hi

    # floor: same tile texture and mapping as the track's floor, 1 mm below it, so they line up
    corners = [(x0, y0, -0.001), (x1, y0, -0.001), (x1, y1, -0.001), (x0, y1, -0.001)]
    _quad(stage, f"{root}/floor", corners, (0, 0, 1), st=[(c[0] / (TILE * TILES_PER_TEX), c[1] / (TILE * TILES_PER_TEX)) for c in corners],
          mat=b.m["floor"])

    # walls, counter-clockwise so each Frame's +y points into the room
    frames = [Frame((x0, y0), (1, 0), x1 - x0), Frame((x1, y0), (0, 1), y1 - y0),
              Frame((x1, y1), (-1, 0), x1 - x0), Frame((x0, y1), (0, -1), y1 - y0)]
    UsdGeom.Xform.Define(stage, f"{root}/shell")
    for k, f in enumerate(frames):
        a, c = f.world(0, 0), f.world(f.length, 0)
        q = [(a[0], a[1], 0), (c[0], c[1], 0), (c[0], c[1], ROOM_H), (a[0], a[1], ROOM_H)]
        _quad(stage, f"{root}/shell/wall_{k}", q, (f.n[0], f.n[1], 0),
              st=[(0, 0), (f.length / CMU_TEX_M, 0), (f.length / CMU_TEX_M, ROOM_H / CMU_TEX_M), (0, ROOM_H / CMU_TEX_M)],
              mat=b.m["cmu"], shadow=False)
        mid = f.world(f.length / 2, 0.002)
        bb = box(stage, f"{root}/shell/base_{k}", (mid[0], mid[1], 0.05), (f.length, 0.004, 0.1), b.m["base"],
                 rot_deg_xyz=(0, 0, f.yaw))
        _no_shadow(bb.GetPrim())

    # drop ceiling: tiles, T-bar grid, LED panels with area lights, one supply diffuser
    cz = ROOM_H
    UsdGeom.Xform.Define(stage, f"{root}/ceiling")
    _quad(stage, f"{root}/ceiling/tiles", [(x0, y0, cz), (x0, y1, cz), (x1, y1, cz), (x1, y0, cz)], (0, 0, -1),
          mat=b.m["ceiling"], shadow=False)
    gx = np.arange(x0 + ((x1 - x0) % GRID_X) / 2, x1 + 1e-6, GRID_X)
    gy = np.arange(y0 + ((y1 - y0) % GRID_Y) / 2, y1 + 1e-6, GRID_Y)
    for i, yv in enumerate(gy):
        t = box(stage, f"{root}/ceiling/main_tee_{i}", ((x0 + x1) / 2, yv, cz - 0.006), (x1 - x0, 0.024, 0.012), b.m["tbar"])
        _no_shadow(t.GetPrim())
    for i, xv in enumerate(gx):
        t = box(stage, f"{root}/ceiling/cross_tee_{i}", (xv, (y0 + y1) / 2, cz - 0.005), (0.024, y1 - y0, 0.01), b.m["tbar"])
        _no_shadow(t.GetPrim())
    cells_x = [0.5 * (gx[i] + gx[i + 1]) for i in range(len(gx) - 1)]
    cells_y = [0.5 * (gy[i] + gy[i + 1]) for i in range(len(gy) - 1)]
    n_panels = 0
    for ix in range(1, len(cells_x) - 1, 4):
        for iy in range(0, len(cells_y), 2):
            cxv, cyv = cells_x[ix], cells_y[iy]
            pp = f"{root}/ceiling/panel_{n_panels}"
            fr = box(stage, pp + "_frame", (cxv, cyv, cz - 0.012), (GRID_X - 0.03, GRID_Y - 0.03, 0.02), b.m["white"])
            _no_shadow(fr.GetPrim())
            pw, ph = GRID_X - 0.08, GRID_Y - 0.08
            _quad(stage, pp + "_diffuser", [(cxv - pw / 2, cyv - ph / 2, cz - 0.023), (cxv - pw / 2, cyv + ph / 2, cz - 0.023),
                                           (cxv + pw / 2, cyv + ph / 2, cz - 0.023), (cxv + pw / 2, cyv - ph / 2, cz - 0.023)],
                  (0, 0, -1), mat=b.m["panel"], shadow=False)
            light = UsdLux.RectLight.Define(stage, pp + "_light")
            light.CreateWidthAttr(pw)
            light.CreateHeightAttr(ph)
            light.CreateIntensityAttr(1800.0)
            light.CreateColorAttr(Gf.Vec3f(1.0, 0.96, 0.9))
            set_xform(light.GetPrim(), (cxv, cyv, cz - 0.03))      # RectLight emits along -z: down
            n_panels += 1
    if len(cells_x) > 3 and len(cells_y) > 1:
        dx, dy = cells_x[len(cells_x) // 2 + 2], cells_y[1]
        for k, s in enumerate((0.56, 0.42, 0.28)):
            d = box(stage, f"{root}/ceiling/diffuser_{k}", (dx, dy, cz - 0.01 - 0.008 * k), (s, s, 0.008),
                    b.m["white"] if k % 2 == 0 else b.m["tbar"])
            _no_shadow(d.GetPrim())
    sd = cylinder(stage, f"{root}/ceiling/smoke_detector", ((x0 + x1) / 2 + 0.3, (y0 + y1) / 2, cz - 0.02), 0.07, 0.035,
                  mat=b.m["white"])
    _no_shadow(sd.GetPrim())

    # furniture and fittings along each wall
    UsdGeom.Xform.Define(stage, f"{root}/items")
    south, east, north, west = frames
    # east: windows over a unit ventilator
    n_win = max(1, int((east.length - 1.2) / 1.9))
    xs = np.linspace(0, east.length, n_win + 2)[1:-1]
    b.unit_ventilator(east, max(0.3, xs[0] - 0.8), min(east.length - 0.3, xs[-1] + 0.8))
    for xv in xs:
        b.window(east, xv)
    # north: whiteboard in the middle, tables either side (clear of the board's 2.44 m)
    b.whiteboard(north, north.length / 2)
    for xv in np.arange(0.95, north.length / 2 - 2.0 + 1e-6, 1.75):
        b.table(north, xv, with_laptop=(xv < 1.0))
    for xv in np.arange(north.length - 0.95, north.length / 2 + 2.0 - 1e-6, -1.75):
        b.table(north, xv)
    b.outlet(north, 0.6)
    b.outlet(north, north.length - 0.6)
    # west: door near the south end (clear of the north tables), extinguisher, clock, a work table
    b.door(west, west.length - 1.0)
    b.extinguisher(west, west.length - 1.9)
    b.clock(west, west.length / 2)
    b.table(west, west.length / 2 - 0.4, with_laptop=True, chairs=1)
    b.outlet(west, west.length / 2 + 0.8)
    # south: shelving, bins, spare foam boards, boxes
    xcur, plan = 0.6, ["shelf", "shelf", "bins", "spare_boards", "box_stack", "shelf", "table", "box_stack"]
    widths = {"shelf": 0.95, "bins": 1.0, "spare_boards": 0.8, "box_stack": 0.7, "table": 1.55}
    k = 0
    while xcur < south.length - 0.6 and k < 40:
        item = plan[k % len(plan)]
        w = widths[item]
        if xcur + w > south.length - 0.4:
            break
        getattr(b, item)(south, xcur + w / 2)
        xcur += w + rng.uniform(0.1, 0.35)
        k += 1
    for xv in np.arange(1.5, south.length, 3.0):
        b.outlet(south, xv)

    # visual only: make sure nothing here can collide
    from pxr import UsdPhysics
    assert not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse()), "room must have no colliders"
    stage.GetRootLayer().Save()
    return {"lo": (float(x0), float(y0)), "hi": (float(x1), float(y1)), "height": ROOM_H,
            "ceiling": f"{root}/ceiling", "panels": n_panels}


def indoor_lighting(scene_stage) -> None:
    """Retune the scene's dome and key light (track.build_scene) for a room lit from the ceiling:
    the key light goes nearly overhead and much softer, so shadows read like panel light."""
    dome = UsdLux.DomeLight(scene_stage.GetPrimAtPath("/World/Lights/dome"))
    key = UsdLux.DistantLight(scene_stage.GetPrimAtPath("/World/Lights/key"))
    if dome:
        dome.GetIntensityAttr().Set(330.0)
    if key:
        key.GetIntensityAttr().Set(700.0)
        key.GetAngleAttr().Set(28.0)
        set_xform(key.GetPrim(), (0, 0, 0), rot_deg_xyz=(14, 0, 30))


def dress_real_course(stage, root: str, spec) -> None:
    """Board joints and painter's tape on a real-course layout, per data/courses/README.md (visual only)."""
    from legocar.courses import real_course_walls
    from track import WALL_T
    UsdGeom.Xform.Define(stage, f"{root}/dress")
    seam = preview_material(stage, f"{root}/Looks/board_seam", hex_color("B5B5B0"), roughness=0.8)
    tape = preview_material(stage, f"{root}/Looks/painters_tape", hex_color("3C7FD0"), roughness=0.6)
    k = 0
    for poly in real_course_walls(spec):
        for a, c in zip(poly[:-1], poly[1:]):
            d = c - a
            L = float(np.linalg.norm(d))
            u = d / L
            n = np.array([-u[1], u[0]])
            yaw = float(np.degrees(np.arctan2(u[1], u[0])))
            joints = np.arange(BOARD_LEN, L - 0.05, BOARD_LEN)
            for s in joints:
                for side in (-1, 1):
                    p = a + s * u + side * n * (WALL_T / 2 + 0.0004)
                    box(stage, f"{root}/dress/seam_{k}", (p[0], p[1], BOARD_H / 2), (0.003, 0.0008, BOARD_H), seam,
                        rot_deg_xyz=(0, 0, yaw))
                    k += 1
            for s in np.arange(BOARD_LEN / 2, L, BOARD_LEN):   # one tape strip per board, both faces
                for side in (-1, 1):
                    p = a + s * u + side * n * (WALL_T / 2 + 0.0004)
                    box(stage, f"{root}/dress/tape_v_{k}", (p[0], p[1], 0.03), (0.048, 0.0008, 0.06), tape, rot_deg_xyz=(0, 0, yaw))
                    q = a + s * u + side * n * (WALL_T / 2 + 0.03)
                    box(stage, f"{root}/dress/tape_h_{k}", (q[0], q[1], 0.0004), (0.048, 0.06, 0.0008), tape, rot_deg_xyz=(0, 0, yaw))
                    k += 1
