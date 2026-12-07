"""Moving obstacles for Isaac runs: carts that cross the corridor. A stress test only:
the policies never saw anything move in training.

Each mover is a cardboard box on a wheeled dolly that slides back and forth across the
corridor at one point along the course:

    center(t) = c + n * A * sin(2 pi t / T + phase),    peak speed = 2 pi A / T

Positions are a pure function of time, so the Isaac run and the 2D reference run see the
same motion. The cart is 0.36 m tall, so it crosses the lidar plane (0.14 m) and the
policies can see it. In Isaac it is a kinematic rigid body with a collider: the PhysX
lidar rays hit it, and touching it counts as a collision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legocar.geometry import box_segments

CART = (0.30, 0.30, 0.36)      # along the corridor, across, height (m)
WALL_GAP = 0.04                # closest the cart gets to a wall (m)


@dataclass
class Mover:
    s: float                    # where it crosses, as distance along the centerline (m)
    c: np.ndarray               # crossing center (x, y)
    n: np.ndarray               # unit vector across the corridor
    heading: float              # corridor direction (rad)
    amp: float                  # half the travel (m)
    period: float               # s
    phase: float                # rad

    def center(self, t: float) -> np.ndarray:
        return self.c + self.n * self.amp * np.sin(2 * np.pi * t / self.period + self.phase)

    def segments(self, t: float) -> np.ndarray:
        cx, cy = self.center(t)
        return box_segments(float(cx), float(cy), self.heading, CART[0], CART[1])

    def info(self) -> dict:
        return {"s": round(self.s, 2), "amp_m": round(self.amp, 3), "period_s": round(self.period, 2),
                "peak_speed_mps": round(2 * np.pi * self.amp / self.period, 3), "phase": round(self.phase, 3)}


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _seg_dist(p, segs):
    if len(segs) == 0:
        return np.inf
    a, b = segs[:, 0], segs[:, 1]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))


def place_movers(course, n: int, speed: float, rng: np.random.Generator) -> list[Mover]:
    """n crossing points on straight stretches, away from the start, the finish and the static boxes."""
    if n <= 0:
        return []
    L = course.length
    cands = []
    for s in np.arange(1.2, L - 0.8, 0.05):
        i, i0, i1 = (int(np.clip(np.searchsorted(course.s, v), 0, len(course.s) - 1)) for v in (s, s - 0.5, s + 0.5))
        if abs(_wrap(course.tangent[i1] - course.tangent[i0])) > 0.15:
            continue                                    # not straight here
        if _seg_dist(course.centerline[i], course.obstacles) < 0.9:
            continue                                    # too close to a static box
        cands.append((s, i))
    if not cands:
        return []
    picked = []
    for k in range(n):                                  # spread out: nearest candidate to evenly spaced targets
        target = 1.2 + (L - 2.0) * (k + 1) / (n + 1)
        free = [c for c in cands if all(abs(c[0] - p[0]) > 1.0 for p in picked)]
        if not free:
            break
        picked.append(min(free, key=lambda c: abs(c[0] - target)))
    amp = max(0.05, 0.5 * course.width - 0.5 * CART[1] - WALL_GAP)
    movers = []
    for s, i in sorted(picked):
        th = float(course.tangent[i])
        movers.append(Mover(s=float(s), c=course.centerline[i].astype(float), n=np.array([-np.sin(th), np.cos(th)]),
                            heading=th, amp=amp, period=2 * np.pi * amp / speed, phase=float(rng.uniform(0, 2 * np.pi))))
    return movers


def all_segments(movers: list[Mover], t: float) -> np.ndarray:
    return np.concatenate([m.segments(t) for m in movers]) if movers else np.zeros((0, 2, 2))


def author_movers(stage, movers: list[Mover], root: str = "/World/Movers") -> list:
    """Kinematic carts in the Isaac stage. Returns each cart's translate op, to move it every physics step."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    from usd_helpers import box, cylinder, hex_color, preview_material, set_xform
    if not movers:
        return []
    UsdGeom.Xform.Define(stage, root)
    card = preview_material(stage, f"{root}/Looks/cardboard", hex_color("B08350"), roughness=0.85)
    tape = preview_material(stage, f"{root}/Looks/tape", hex_color("C9A36A"), roughness=0.3, clearcoat=0.4)
    deck = preview_material(stage, f"{root}/Looks/dolly", hex_color("2B6CB0"), roughness=0.5)
    rubber = preview_material(stage, f"{root}/Looks/caster", hex_color("1E1E20"), roughness=0.7)
    stripe = preview_material(stage, f"{root}/Looks/hazard", hex_color("F2C230"), roughness=0.4)
    ops = []
    sx, sy, h = CART
    for k, m in enumerate(movers):
        p = f"{root}/cart_{k}"
        prim = UsdGeom.Xform.Define(stage, p).GetPrim()
        c = m.center(0.0)
        set_xform(prim, (c[0], c[1], 0.0), rot_deg_xyz=(0, 0, np.degrees(m.heading)))
        rb = UsdPhysics.RigidBodyAPI.Apply(prim)
        rb.CreateKinematicEnabledAttr(True)
        # visuals: dolly with casters, box on top with tape and a hazard stripe so it reads as "moving"
        box(stage, p + "/deck", (0, 0, 0.055), (sx + 0.02, sy + 0.02, 0.02), deck)
        for ix in (-1, 1):
            for iy in (-1, 1):
                cylinder(stage, p + f"/caster_{k}_{ix + 1}{iy + 1}", (ix * sx * 0.38, iy * sy * 0.38, 0.0225),
                         0.0225, 0.018, axis="Y", mat=rubber)
        box(stage, p + "/box", (0, 0, 0.065 + (h - 0.065) / 2), (sx, sy, h - 0.065), card)
        box(stage, p + "/tape", (0, 0, h + 0.0004), (sx + 0.001, 0.048, 0.0008), tape)
        box(stage, p + "/stripe", (0, 0, 0.065 + 0.6 * (h - 0.065)), (sx + 0.002, sy + 0.002, 0.04), stripe)
        col = box(stage, p + "/collision", (0, 0, 0.045 + (h - 0.045) / 2), (sx, sy, h - 0.045))
        UsdGeom.Imageable(col.GetPrim()).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        PhysxSchema.PhysxCollisionAPI.Apply(col.GetPrim()).CreateContactOffsetAttr(0.003)
        ops.append(UsdGeom.Xformable(prim).GetOrderedXformOps()[0])   # the translate op set_xform added first
    return ops
