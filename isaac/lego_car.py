"""Author the LEGO 42160 lidar car as a self-contained USD asset with PhysX physics.

Geometry follows the measured dimensions (legocar.params / measurement checklist) and
the team's photos. Visuals are built from primitives plus procedural tire meshes;
physics is an articulation: chassis, two steering knuckles, four driven wheels
(all-wheel drive; spheres as wheel colliders for stable rolling contact).

Frame: x forward, y left, z up, meters. The asset's origin is on the ground under the
midpoint between the axles. Joint names (used by the controller):
  steer_fl, steer_fr          revolute about z, position drive
  wheel_fl, wheel_fr,         revolute about y, velocity drive
  wheel_rl, wheel_rr
"""

from __future__ import annotations

import numpy as np
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

from usd_helpers import (annulus, bind, box, curve, cylinder, hex_color, mesh, physics_material,
                         preview_material, set_xform, vertex_normals)

# ---------------------------------------------------------------- dimensions (m)
WHEELBASE = 0.240
TRACK = 0.170
WHEEL_R = 0.08150 / 2
WHEEL_W = 0.029
LENGTH, WIDTH, HEIGHT = 0.350, 0.190, 0.145
CLEARANCE = 0.043
LIDAR_X, LIDAR_Y, LIDAR_Z = 0.135, 0.0, 0.140   # y from photos (the 85 mm entry looks mis-measured)
MASS_TOTAL = 1.93
MASS_WHEEL = 0.06
MASS_KNUCKLE = 0.02
MAX_STEER_DEG = 35.0

JOINTS = {
    "steer": ["steer_fl", "steer_fr"],
    "wheel": ["wheel_fl", "wheel_fr", "wheel_rl", "wheel_rr"],
}
WHEEL_POS = {
    "fl": (+WHEELBASE / 2, +TRACK / 2),
    "fr": (+WHEELBASE / 2, -TRACK / 2),
    "rl": (-WHEELBASE / 2, +TRACK / 2),
    "rr": (-WHEELBASE / 2, -TRACK / 2),
}


# ---------------------------------------------------------------- tire mesh
def _hex_groove(u: np.ndarray, v: np.ndarray, size: float) -> np.ndarray:
    """0 inside a honeycomb cell, 1 in the groove between cells."""
    q = (np.sqrt(3) / 3 * u - v / 3) / size
    r = (2 / 3 * v) / size
    x, z = q, r
    y = -x - z
    rx, ry, rz = np.round(x), np.round(y), np.round(z)
    dx, dy, dz = np.abs(rx - x), np.abs(ry - y), np.abs(rz - z)
    m1 = (dx > dy) & (dx > dz)
    m2 = ~m1 & (dy > dz)
    rx = np.where(m1, -ry - rz, rx)
    rz = np.where(~m1 & ~m2, -rx - ry, rz)
    cu = size * np.sqrt(3) * (rx + rz / 2)
    cv = size * 1.5 * rz
    du, dv = np.abs(u - cu), np.abs(v - cv)
    d = np.maximum(du, 0.5 * du + np.sqrt(3) / 2 * dv) / (size * np.sqrt(3) / 2)
    return np.clip((d - 0.72) / 0.14, 0.0, 1.0)


def tire_mesh(n_theta: int = 300):
    """Tire surface (points, quads) around the y axis with a honeycomb tread."""
    R, W = WHEEL_R, WHEEL_W
    r_bead, sh = 0.0262, 0.0045
    # profile (w, r) from the inner bead around the tread to the outer bead
    prof = []
    for t in np.linspace(0, 1, 6):                      # sidewall, slightly bulged
        prof.append((-W / 2 + 0.002 * (1 - t) - 0.0008 * np.sin(np.pi * t), r_bead + t * (R - sh - r_bead)))
    for a in np.linspace(np.pi, np.pi / 2, 6)[1:]:      # shoulder
        prof.append((-W / 2 + sh + sh * np.cos(a), R - sh + sh * np.sin(a)))
    for w in np.linspace(-W / 2 + sh, W / 2 - sh, 30)[1:-1]:
        prof.append((w, R))
    for a in np.linspace(np.pi / 2, 0, 6)[:-1]:
        prof.append((W / 2 - sh + sh * np.cos(a), R - sh + sh * np.sin(a)))
    for t in np.linspace(1, 0, 6):
        prof.append((W / 2 - 0.002 * (1 - t) + 0.0008 * np.sin(np.pi * t), r_bead + t * (R - sh - r_bead)))
    prof = np.array(prof)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    T, Wp = np.meshgrid(th, prof[:, 0], indexing="ij")
    _, Rp = np.meshgrid(th, prof[:, 1], indexing="ij")
    tread = np.abs(Wp) < W / 2 - 0.5 * sh
    groove = _hex_groove(T * R, Wp, 0.0042) * tread
    Rp = Rp - 0.0016 * groove
    pts = np.stack([Rp * np.cos(T), Wp, Rp * np.sin(T)], axis=-1).reshape(-1, 3)
    nk = len(prof)
    quads = []
    for i in range(n_theta):
        i2 = (i + 1) % n_theta
        for k in range(nk - 1):
            quads.append([i * nk + k, i * nk + k + 1, i2 * nk + k + 1, i2 * nk + k])
    quads = np.array(quads)
    return pts, quads


# ---------------------------------------------------------------- builder
class _Car:
    def __init__(self, stage, root="/LegoCar"):
        self.stage = stage
        self.root = root
        self.m = {}

    def mat(self, name, color, **kw):
        if name not in self.m:
            self.m[name] = preview_material(self.stage, f"{self.root}/Looks/{name}", color, **kw)
        return self.m[name]

    # LEGO-ish materials
    def materials(self):
        abs_ = dict(roughness=0.32, clearcoat=0.25)
        self.mat("black", hex_color("1A1A1A"), **abs_)
        self.mat("dark_gray", hex_color("6C6E68"), **abs_)
        self.mat("light_gray", hex_color("A0A5A9"), **abs_)
        self.mat("red", hex_color("C91A09"), **abs_)
        self.mat("orange", hex_color("FE8A18"), **abs_)
        self.mat("white", hex_color("F2F3F2"), **abs_)
        self.mat("blue", hex_color("0055BF"), **abs_)
        self.mat("hole", hex_color("0A0A0A"), roughness=0.8)
        self.mat("rubber", hex_color("1E1E1E"), roughness=0.85)
        self.mat("pcb_green", hex_color("1F6F3A"), roughness=0.45)
        self.mat("pcb_blue", hex_color("1D3F9A"), roughness=0.45)
        self.mat("silver", hex_color("C8C8C8"), roughness=0.25, metallic=1.0)
        self.mat("copper", hex_color("D08A5A"), roughness=0.3, metallic=1.0)
        self.mat("lidar_black", hex_color("161616"), roughness=0.55)
        self.mat("lidar_window", hex_color("050505"), roughness=0.05, clearcoat=1.0)
        self.mat("cable_gray", hex_color("3A3A3A"), roughness=0.6)
        self.mat("cable_purple", hex_color("7A3FA0"), roughness=0.5)
        self.mat("cable_white", hex_color("E8E8E8"), roughness=0.5)
        self.mat("led_green", (0.02, 0.6, 0.05), roughness=0.3, emissive=(0.0, 6.0, 0.5))
        self.mat("led_blue", (0.02, 0.1, 0.8), roughness=0.3, emissive=(0.2, 1.0, 8.0))

    # helpers in chassis frame; z given as height above the ground
    def cz(self, z):
        return z - WHEEL_R

    def part(self, name, center, size, mat, rot=None):
        x, y, z = center
        return box(self.stage, f"{self.root}/chassis/visual/{name}", (x, y, self.cz(z)), size, self.m[mat], rot)

    def cyl(self, name, center, r, h, axis, mat, rot=None):
        x, y, z = center
        return cylinder(self.stage, f"{self.root}/chassis/visual/{name}", (x, y, self.cz(z)), r, h, axis, self.m[mat], rot)

    def beam(self, name, center, n_holes, along="X", hole_axis="Y", mat="black", t=0.0072, h=0.0076):
        """Technic liftarm: n_holes at 8 mm pitch, holes through `hole_axis`."""
        L = 0.008 * n_holes
        size = {"X": (L, t, h), "Y": (t, L, h), "Z": (t, h, L)}[along]
        if along == "Z":
            size = (t, t, L) if hole_axis == "Y" else (t, t, L)
        self.part(name, center, size, mat)
        x, y, z = center
        for i in range(n_holes):
            o = (i - (n_holes - 1) / 2) * 0.008
            p = {"X": (x + o, y, z), "Y": (x, y + o, z), "Z": (x, y, z + o)}[along]
            thick = {"X": t, "Y": t, "Z": t}[hole_axis] + 0.0006
            self.cyl(f"{name}_h{i}", p, 0.0024, thick, hole_axis, "hole")

    # ------------------------------------------------------------ body visuals
    def body(self):
        P, C = self.part, self.cyl
        # ladder frame
        for s, nm in ((1, "l"), (-1, "r")):
            self.beam(f"rail_lo_{nm}", (0.0, s * 0.040, 0.052), 40)
            self.beam(f"rail_hi_{nm}", (0.0, s * 0.040, 0.060), 30)
            self.beam(f"side_gray_{nm}", (-0.01, s * 0.054, 0.075), 15, mat="light_gray")
        P("floor", (0.0, 0.0, 0.049), (0.25, 0.072, 0.005), "black")
        for x, nm in ((0.12, "f"), (-0.12, "r"), (0.165, "ff"), (-0.165, "rr")):
            self.beam(f"cross_{nm}", (x, 0.0, 0.058), 11, along="Y", hole_axis="X")
        # diagonal light-gray liftarm seen in the side photos
        P("diag_l", (0.02, 0.050, 0.092), (0.12, 0.0072, 0.0076), "light_gray", rot=(0, -18, 0))
        # front tower under the lidar
        P("tower", (LIDAR_X - 0.003, 0.0, 0.088), (0.046, 0.056, 0.044), "black")
        for i, z in enumerate((0.075, 0.091)):
            for j, x in enumerate((LIDAR_X - 0.015, LIDAR_X + 0.009)):
                C(f"tower_h{i}{j}", (x, 0.0, z), 0.0024, 0.057, "Y", "hole")
        P("lidar_plate", (LIDAR_X, LIDAR_Y, 0.112), (0.052, 0.052, 0.004), "black")
        # STL-19P
        P("lidar_base", (LIDAR_X, LIDAR_Y, 0.119), (0.040, 0.038, 0.010), "lidar_black")
        C("lidar_body", (LIDAR_X, LIDAR_Y, 0.135), 0.0192, 0.022, "Z", "lidar_black")
        C("lidar_window", (LIDAR_X, LIDAR_Y, 0.138), 0.0194, 0.008, "Z", "lidar_window")
        C("lidar_cap", (LIDAR_X, LIDAR_Y, 0.1465), 0.0175, 0.001, "Z", "lidar_black")
        P("lidar_label", (LIDAR_X + 0.0201, LIDAR_Y, 0.119), (0.0006, 0.018, 0.006), "white")
        # front bumper, orange uprights, red corner pieces
        self.beam("bumper", (0.172, 0.0, 0.086), 17, along="Y", hole_axis="X")
        for s in (1, -1):
            sn = 'l' if s > 0 else 'r'
            P(f"bumper_red_{sn}", (0.163, s * 0.066, 0.080), (0.016, 0.014, 0.020), "red")
            P(f"orange_up_{sn}", (0.170, s * 0.034, 0.058), (0.007, 0.010, 0.036), "orange")
        # HC-SR04 ultrasonic sensor
        P("sr04_pcb", (0.176, 0.0, 0.056), (0.0016, 0.045, 0.020), "pcb_blue")
        P("sr04_back", (0.174, 0.0, 0.056), (0.003, 0.030, 0.012), "white")
        for s in (1, -1):
            sn = 'l' if s > 0 else 'r'
            C(f"sr04_can_{sn}", (0.1830, s * 0.0130, 0.056), 0.0081, 0.012, "X", "silver")
            C(f"sr04_mesh_{sn}", (0.1892, s * 0.0130, 0.056), 0.0066, 0.0005, "X", "hole")
        # LEGO Technic hub (light gray) with button and status LEDs
        P("hub", (-0.045, 0.0, 0.084), (0.088, 0.056, 0.032), "light_gray")
        P("hub_top", (-0.045, 0.0, 0.1005), (0.080, 0.048, 0.001), "dark_gray")
        C("hub_button", (-0.012, 0.0, 0.1015), 0.006, 0.002, "Z", "light_gray")
        C("hub_led", (-0.012, 0.0, 0.1013), 0.0072, 0.0012, "Z", "led_green")
        P("hub_led_blue", (-0.004, 0.012, 0.1012), (0.004, 0.004, 0.001), "led_blue")
        for i, x in enumerate((-0.085, -0.068, -0.051, -0.034)):  # motor ports
            P(f"hub_port_{i}", (x, 0.0285, 0.078), (0.010, 0.001, 0.006), "dark_gray")
        # motors: steering (front), drive (center, rear)
        P("motor_steer", (0.080, 0.0, 0.074), (0.040, 0.034, 0.026), "dark_gray")
        P("motor_drive_f", (0.025, 0.0, 0.078), (0.048, 0.034, 0.028), "light_gray")
        P("motor_drive_r", (-0.125, 0.0, 0.074), (0.040, 0.040, 0.030), "dark_gray")
        self.beam("orange_arm", (0.030, 0.010, 0.096), 7, mat="orange")
        # Raspberry Pi 4, standing on the right side, components facing outward (-y)
        y_pi = -0.070
        P("pi_board", (0.045, y_pi, 0.104), (0.085, 0.0016, 0.056), "pcb_green")
        P("pi_usb_a", (0.012, y_pi - 0.008, 0.118), (0.017, 0.014, 0.015), "silver")
        P("pi_usb_b", (0.012, y_pi - 0.008, 0.099), (0.017, 0.014, 0.015), "silver")
        P("pi_eth", (0.012, y_pi - 0.008, 0.081), (0.021, 0.014, 0.016), "silver")
        P("pi_soc", (0.055, y_pi - 0.0025, 0.104), (0.015, 0.003, 0.015), "copper")
        P("pi_ram", (0.072, y_pi - 0.002, 0.104), (0.010, 0.003, 0.014), "copper")
        P("pi_usbc", (0.075, y_pi - 0.003, 0.0775), (0.009, 0.004, 0.003), "silver")
        P("pi_gpio", (0.050, y_pi - 0.003, 0.130), (0.051, 0.005, 0.005), "black")
        P("pi_mount", (0.045, y_pi + 0.006, 0.072), (0.06, 0.008, 0.008), "light_gray")
        # rear: vertical beams and bar
        for s in (1, -1):
            self.beam(f"rear_post_{'l' if s > 0 else 'r'}", (-0.150, s * 0.045, 0.092), 10, along="Z", hole_axis="Y")
        self.beam("rear_bar", (-0.150, 0.0, 0.134), 13, along="Y", hole_axis="X")
        self.beam("rear_bumper", (-0.170, 0.0, 0.068), 15, along="Y", hole_axis="X")
        # red shock absorbers and gray suspension arms
        for nm, (x, y) in WHEEL_POS.items():
            s = np.sign(y)
            xs = x - np.sign(x) * 0.018
            C(f"shock_{nm}", (xs, s * 0.058, 0.072), 0.0042, 0.040, "Z", "red", rot=(s * 12, 0, 0))
            C(f"shock_rod_{nm}", (xs, s * 0.055, 0.098), 0.0016, 0.016, "Z", "silver", rot=(s * 12, 0, 0))
            for z in (0.034, 0.050):
                P(f"arm_{nm}_{int(z*1000)}", (x, s * 0.056, z), (0.012, 0.034, 0.006), "light_gray")
        # cables (ribbon cables to motors, lidar wires, Pi power)
        cz = self.cz
        curve(self.stage, f"{self.root}/chassis/visual/cable_steer",
              [(-0.01, 0.02, cz(0.101)), (0.02, 0.03, cz(0.112)), (0.06, 0.02, cz(0.100)), (0.08, 0.0, cz(0.088))], 0.004, self.m["cable_gray"])
        curve(self.stage, f"{self.root}/chassis/visual/cable_rear",
              [(-0.06, 0.029, cz(0.080)), (-0.09, 0.04, cz(0.104)), (-0.12, 0.02, cz(0.098)), (-0.125, 0.0, cz(0.090))], 0.004, self.m["cable_gray"])
        curve(self.stage, f"{self.root}/chassis/visual/cable_drive",
              [(-0.03, 0.029, cz(0.080)), (-0.02, 0.04, cz(0.106)), (0.01, 0.025, cz(0.100)), (0.02, 0.0, cz(0.093))], 0.004, self.m["cable_gray"])
        for i, (mat, dy) in enumerate((("cable_purple", 0.0), ("cable_white", 0.003), ("cable_purple", 0.006))):
            curve(self.stage, f"{self.root}/chassis/visual/lidar_wire_{i}",
                  [(LIDAR_X - 0.02, -0.010 + dy, cz(0.118)), (0.10, -0.02 + dy, cz(0.112)), (0.08, -0.05, cz(0.125)), (0.06, y_pi + 0.004, cz(0.128))],
                  0.0014, self.m[mat])
        curve(self.stage, f"{self.root}/chassis/visual/pi_power",
              [(0.075, y_pi - 0.004, cz(0.0775)), (0.08, -0.08, cz(0.065)), (0.0, -0.05, cz(0.103)), (-0.04, -0.01, cz(0.104))], 0.003, self.m["black"])

    # ------------------------------------------------------------ wheels
    def wheel_visual(self, body_path):
        pts, quads = self._tire
        mesh(self.stage, f"{body_path}/tire", pts, [4] * len(quads), quads.ravel(),
             normals=self._tire_n, mat=self.m["rubber"])
        st = self.stage
        rim_w = WHEEL_W - 0.006
        cylinder(st, f"{body_path}/rim", (0, 0, 0), 0.0263, rim_w, "Y", self.m["red"])
        for side in (1, -1):
            sn = 'o' if side > 0 else 'i'
            yf = side * (rim_w / 2 + 0.0003)
            cylinder(st, f"{body_path}/hub_{sn}", (0, yf, 0), 0.0075, 0.0012, "Y", self.m["red"])
            cylinder(st, f"{body_path}/axle_{sn}", (0, yf + side * 0.0004, 0), 0.0025, 0.0010, "Y", self.m["hole"])
            for k in range(5):
                a = 2 * np.pi * k / 5 + np.pi / 2
                cylinder(st, f"{body_path}/pocket_{sn}_{k}", (0.0155 * np.cos(a), yf, 0.0155 * np.sin(a)),
                         0.0058, 0.0012, "Y", self.m["hole"])
            annulus(st, f"{body_path}/lip_{sn}", (0, yf + side * 0.0004, 0), 0.0228, 0.0264, 0.0010, "Y", self.m["red"])
            annulus(st, f"{body_path}/boss_{sn}", (0, yf + side * 0.0005, 0), 0.0034, 0.0078, 0.0012, "Y", self.m["red"])

    def build(self):
        st, root = self.stage, self.root
        rootp = UsdGeom.Xform.Define(st, root).GetPrim()
        st.SetDefaultPrim(rootp)
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        self.materials()
        rubber = physics_material(st, f"{root}/Looks/phys_rubber", 0.9, 0.75)
        plastic = physics_material(st, f"{root}/Looks/phys_plastic", 0.4, 0.3)

        # articulation root
        UsdPhysics.ArticulationRootAPI.Apply(rootp)
        art = PhysxSchema.PhysxArticulationAPI.Apply(rootp)
        art.CreateEnabledSelfCollisionsAttr(False)
        art.CreateSolverPositionIterationCountAttr(32)
        art.CreateSolverVelocityIterationCountAttr(2)
        art.CreateSleepThresholdAttr(0.0)

        # chassis body
        ch = UsdGeom.Xform.Define(st, f"{root}/chassis").GetPrim()
        set_xform(ch, (0, 0, WHEEL_R))
        UsdPhysics.RigidBodyAPI.Apply(ch)
        mass = UsdPhysics.MassAPI.Apply(ch)
        mass.CreateMassAttr(MASS_TOTAL - 4 * MASS_WHEEL - 2 * MASS_KNUCKLE)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.035))
        UsdGeom.Xform.Define(st, f"{root}/chassis/visual")
        self.body()
        col = box(st, f"{root}/chassis/collision", (0.0, 0.0, self.cz((CLEARANCE + 0.125) / 2)),
                  (LENGTH, 0.12, 0.125 - CLEARANCE))
        UsdGeom.Imageable(col.GetPrim()).MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(col.GetPrim())
        PhysxSchema.PhysxCollisionAPI.Apply(col.GetPrim()).CreateContactOffsetAttr(0.003)
        bind(col.GetPrim(), plastic, "physics")

        self._tire = tire_mesh()
        self._tire_n = vertex_normals(*self._tire)
        UsdGeom.Scope.Define(st, f"{root}/joints")

        for nm, (x, y) in WHEEL_POS.items():
            parent = f"{root}/chassis"
            if nm in ("fl", "fr"):
                kn = UsdGeom.Xform.Define(st, f"{root}/knuckle_{nm}").GetPrim()
                set_xform(kn, (x, y, WHEEL_R))
                UsdPhysics.RigidBodyAPI.Apply(kn)
                km = UsdPhysics.MassAPI.Apply(kn)
                km.CreateMassAttr(MASS_KNUCKLE)
                km.CreateDiagonalInertiaAttr(Gf.Vec3f(2e-6, 2e-6, 2e-6))
                # red steering knuckle visible inside the wheel
                s = np.sign(y)
                box(st, f"{root}/knuckle_{nm}/visual", (0.0, -s * 0.024, 0.006), (0.014, 0.010, 0.030), self.m["red"])
                j = UsdPhysics.RevoluteJoint.Define(st, f"{root}/joints/steer_{nm}")
                j.CreateBody0Rel().SetTargets([parent])
                j.CreateBody1Rel().SetTargets([kn.GetPath()])
                j.CreateAxisAttr("Z")
                j.CreateLocalPos0Attr(Gf.Vec3f(x, y, 0.0))
                j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
                j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
                j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
                j.CreateLowerLimitAttr(-MAX_STEER_DEG)
                j.CreateUpperLimitAttr(MAX_STEER_DEG)
                d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
                d.CreateTypeAttr("force")
                d.CreateStiffnessAttr(0.1)      # N*m/deg
                d.CreateDampingAttr(0.002)      # N*m*s/deg
                d.CreateMaxForceAttr(3.0)
                d.CreateTargetPositionAttr(0.0)
                parent = str(kn.GetPath())
                lp0 = Gf.Vec3f(0, 0, 0)
            else:
                lp0 = Gf.Vec3f(x, y, 0.0)
            wb = UsdGeom.Xform.Define(st, f"{root}/wheel_{nm}").GetPrim()
            set_xform(wb, (x, y, WHEEL_R))
            UsdPhysics.RigidBodyAPI.Apply(wb)
            UsdPhysics.MassAPI.Apply(wb).CreateMassAttr(MASS_WHEEL)
            self.wheel_visual(str(wb.GetPath()))
            sph = UsdGeom.Sphere.Define(st, f"{root}/wheel_{nm}/collision")
            sph.CreateRadiusAttr(WHEEL_R)
            sph.CreateExtentAttr([Gf.Vec3f(-WHEEL_R, -WHEEL_R, -WHEEL_R), Gf.Vec3f(WHEEL_R, WHEEL_R, WHEEL_R)])
            UsdGeom.Imageable(sph.GetPrim()).MakeInvisible()
            UsdPhysics.CollisionAPI.Apply(sph.GetPrim())
            pc = PhysxSchema.PhysxCollisionAPI.Apply(sph.GetPrim())
            pc.CreateContactOffsetAttr(0.002)
            pc.CreateRestOffsetAttr(0.0)
            bind(sph.GetPrim(), rubber, "physics")
            j = UsdPhysics.RevoluteJoint.Define(st, f"{root}/joints/wheel_{nm}")
            j.CreateBody0Rel().SetTargets([parent])
            j.CreateBody1Rel().SetTargets([wb.GetPath()])
            j.CreateAxisAttr("Y")
            j.CreateLocalPos0Attr(lp0)
            j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
            d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
            d.CreateTypeAttr("force")
            d.CreateStiffnessAttr(0.0)
            d.CreateDampingAttr(0.003)          # N*m*s/deg
            d.CreateMaxForceAttr(0.6)           # N*m
            d.CreateTargetVelocityAttr(0.0)

        # lidar frame marker (no geometry): where the scan originates
        lf = UsdGeom.Xform.Define(st, f"{root}/chassis/lidar_frame").GetPrim()
        set_xform(lf, (LIDAR_X, LIDAR_Y, self.cz(LIDAR_Z)))
        return rootp


def build_car(path: str) -> str:
    """Create the car asset at `path` (.usd/.usda) and save it."""
    stage = Usd.Stage.CreateNew(path)
    _Car(stage).build()
    stage.GetRootLayer().Save()
    return path
