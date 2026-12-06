"""Moving obstacles for Isaac runs: carts that cross the corridor. The tier-A policies never
saw anything move in training; T19 policies were trained with the same carts in the 2D env
(legocar/movers.py, LegoCarEnv(movers=...)).

Each mover is a cardboard box on a wheeled dolly that slides back and forth across the
corridor at one point along the course:

    center(t) = c + n * A * sin(2 pi t / T + phase),    peak speed = 2 pi A / T

Positions are a pure function of time, so the Isaac run and the 2D reference run see the
same motion. The cart is 0.36 m tall, so it crosses the lidar plane (0.14 m) and the
policies can see it. In Isaac it is a kinematic rigid body with a collider: the PhysX
lidar rays hit it, and touching it counts as a collision.
"""

from __future__ import annotations

import numpy as np

# The cart model and its placement live in legocar/movers.py, shared with the 2D training env.
from legocar.movers import CART, WALL_GAP, Mover, Walker, all_segments, place_movers, place_walkers  # noqa: F401


def author_movers(stage, movers: list[Mover], root: str = "/World/Movers") -> list:
    """Kinematic carts in the Isaac stage (crossing Movers and hallway Walkers). Returns each cart's
    (translate op, rotateXYZ op), to move and turn it every physics step."""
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
        set_xform(prim, (c[0], c[1], 0.0), rot_deg_xyz=(0, 0, np.degrees(m.heading_at(0.0))))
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
        xops = UsdGeom.Xformable(prim).GetOrderedXformOps()           # set_xform: translate, then rotateXYZ
        ops.append((xops[0], xops[1]))
    return ops
