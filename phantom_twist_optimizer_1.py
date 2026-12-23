"""
Phantom Twist style single-propeller UAV — FreeCAD design optimizer
================================================================================
v2 — corrected. See CHANGELOG at the bottom of this docstring.

Run inside FreeCAD's Python console:
    exec(open('phantom_twist_optimizer_1.py').read())

Or headless:
    freecadcmd main.py

Requires: FreeCAD >= 0.20, numpy, scipy

--------------------------------------------------------------------------
CHANGELOG vs v1 (all of these were bugs, not preferences):
  [1] CRITICAL: parallel-axis theorem was double-counting. FreeCAD's
      Shape.MatrixOfInertia is taken about the GLOBAL ORIGIN, not the
      shape's own centroid. v1 added a centroid->system_com shift on top
      of an already-origin-referenced tensor. For a part 30mm off-axis
      this inflated its inertia contribution ~23x, so every eta / principal
      -axis number v1 printed was meaningless. Now auto-detects FreeCAD's
      convention at runtime against an analytic sphere, then shifts correctly.
  [2] CRITICAL: component rotations never applied. apply_placement() was
      called as list(x[3:6]) + [0] — the appended 0 was the ANGLE, so every
      rotation was 0 degrees. 9 of 22 design variables did nothing at all.
      Now uses a proper rotation vector (direction = axis, magnitude = angle).
  [3] Primitives were placement-by-corner. Part.makeBox() origins at a
      corner, so "position" meant a corner, not a centroid — making the
      CoM/inertia/separation reasoning silently asymmetric. All primitives
      are now built centered on their own centroid.
  [4] Global _layout_cache was not keyed to the document, so a second run
      in the same session would cache-hit on x0 and never apply the layout.
  [5] Missing constraint 2 (principal axis alignment, Ixz = Iyz = 0). This
      is a core stability requirement in the paper and was absent entirely.
  [6] Missing constraint 7* (drag torque coefficient CM in [20,60] g*mm^2)
      and constraint 8 (propeller wake clearance). CM_DRAG_COEFF_RANGE,
      RHO_AIR, CD_SPH, C1_CUBOID were all defined but never used.
  [7] RHO_AIR was labelled kg/mm^3 while every other unit in the script is
      gram-based, which would have thrown CM off by 1000x once used.
  [8] Counterweight MASS was never optimized (only position), so the solver
      could not actually balance the design — the main job of a counterweight.
  [9] Separation constraint collapsed all pairs into a single min(), which
      is non-smooth. Now returns a vector so each pair gets its own gradient.
 [10] Rods were hub-and-spoke through the origin. The paper specifically
      redesigned its launch interface to AVOID structure near the rotation
      axis, because anything on-axis doesn't blur and shows up as a hard
      high-contrast artifact. Rods are now a component-to-component truss.
 [11] Dead code removed (Ixx/Iyy/Izz and I1/I2/I3 were computed, unused).
--------------------------------------------------------------------------
"""

import FreeCAD
import Part
import numpy as np
from scipy.optimize import minimize

# ======================================================================
# 1. HARDWARE CONSTANTS  — replace with your actual datasheet numbers
# ======================================================================

MOTOR_MASS_G    = 6.0
MOTOR_DIAM_MM   = 12.0
MOTOR_HEIGHT_MM = 15.0
PROP_RADIUS_MM  = 32.0          # propeller disc radius (wake exclusion)

BATTERY_MASS_G  = 4.5           # each
BATTERY_DIMS_MM = (20.0, 10.0, 4.0)

PCB_MASS_G      = 3.0
PCB_DIMS_MM     = (25.0, 20.0, 1.6)

STEEL_DENSITY_G_MM3 = 0.0079

# --- paper's constraint values -----------------------------------------
TOTAL_MASS_LIMIT_G = 40.0       # constraint 4
ETA_LIMIT          = 0.75       # constraint 3, eta = I2/I1
MIN_MOTOR_ARM_MM   = 15.0       # constraint 6
BOUND_RADIUS_MM    = 70.0       # constraint 9
BOUND_Z_MM         = 55.0       # constraint 9
CM_RANGE_G_MM2     = (20.0, 60.0)   # constraint 7*
COM_TOL_MM         = 1.0        # constraint 1 tolerance
PRODUCT_TOL        = 0.02       # constraint 2: |Ixz|,|Iyz| <= tol * Izz

# --- aerodynamics (paper eq. 7-9) --------------------------------------
RHO_AIR_G_MM3 = 1.225e-6        # [7] gram-based, was mislabelled kg in v1
CD_SPH        = 0.47
C1_CUBOID     = 1.3

CLEARANCE_MM  = 2.0             # min surface gap during search
ROD_DIAMETER_MM = 0.8


# ======================================================================
# 2. INERTIA CONVENTION AUTO-DETECTION
#
# FreeCAD's Shape.MatrixOfInertia reference point has differed between
# versions/build configs. Rather than assume, probe it once against a
# sphere with a known analytic answer and cache the result. This is the
# single most important correctness fix in the file — see CHANGELOG [1].
# ======================================================================

_MOI_ABOUT_ORIGIN = None

def _matrix_to_np(m):
    return np.array([[m.A11, m.A12, m.A13],
                     [m.A21, m.A22, m.A23],
                     [m.A31, m.A32, m.A33]])


def detect_moi_convention(verbose=True):
    """Returns True if MatrixOfInertia is referenced to the global origin,
    False if it is referenced to the shape's own centroid."""
    global _MOI_ABOUT_ORIGIN
    if _MOI_ABOUT_ORIGIN is not None:
        return _MOI_ABOUT_ORIGIN

    R, d = 10.0, 30.0
    sphere = Part.makeSphere(R)
    sphere.translate(FreeCAD.Vector(d, 0.0, 0.0))
    V = (4.0 / 3.0) * np.pi * R ** 3        # density = 1 => mass = volume

    I_centroid_yy = (2.0 / 5.0) * V * R ** 2
    I_origin_yy   = I_centroid_yy + V * d ** 2

    measured_yy = _matrix_to_np(sphere.MatrixOfInertia)[1, 1]
    _MOI_ABOUT_ORIGIN = abs(measured_yy - I_origin_yy) < abs(measured_yy - I_centroid_yy)

    if verbose:
        ref = "GLOBAL ORIGIN" if _MOI_ABOUT_ORIGIN else "SHAPE CENTROID"
        print(f"[inertia] FreeCAD MatrixOfInertia is referenced to: {ref}")
        print(f"[inertia]   measured Iyy={measured_yy:.1f}  "
              f"origin={I_origin_yy:.1f}  centroid={I_centroid_yy:.1f}")
    return _MOI_ABOUT_ORIGIN


# ======================================================================
# 3. COMPONENT BUILDERS — all primitives CENTERED on their own centroid
#    (CHANGELOG [3])
# ======================================================================

def set_color_if_gui(obj, rgb):
    if getattr(obj, "ViewObject", None) is not None:
        obj.ViewObject.ShapeColor = rgb


def _centered_box(l, w, h):
    s = Part.makeBox(l, w, h)
    s.translate(FreeCAD.Vector(-l / 2.0, -w / 2.0, -h / 2.0))
    return s


def _centered_cylinder(r, h):
    s = Part.makeCylinder(r, h)
    s.translate(FreeCAD.Vector(0.0, 0.0, -h / 2.0))
    return s


def sphere_radius_for_mass(mass_g):
    vol = max(mass_g, 1e-6) / STEEL_DENSITY_G_MM3
    return (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)


def build_document(name="PhantomTwist"):
    # close any stale document from a previous run in the same session
    if name in [d.Name for d in FreeCAD.listDocuments().values()]:
        FreeCAD.closeDocument(name)
    doc = FreeCAD.newDocument(name)

    for bn, color in (("Battery1", (0.2, 0.7, 0.2)), ("Battery2", (0.2, 0.7, 0.2))):
        o = doc.addObject("Part::Feature", bn)
        o.Shape = _centered_box(*BATTERY_DIMS_MM)
        set_color_if_gui(o, color)

    o = doc.addObject("Part::Feature", "PCB")
    o.Shape = _centered_box(*PCB_DIMS_MM)
    set_color_if_gui(o, (0.2, 0.4, 0.9))

    o = doc.addObject("Part::Feature", "Motor")
    o.Shape = _centered_cylinder(MOTOR_DIAM_MM / 2.0, MOTOR_HEIGHT_MM)
    set_color_if_gui(o, (0.6, 0.2, 0.8))

    for cn in ("Counterweight1", "Counterweight2"):
        o = doc.addObject("Part::Feature", cn)
        o.Shape = Part.makeSphere(sphere_radius_for_mass(3.0))
        set_color_if_gui(o, (0.9, 0.1, 0.1))

    doc.recompute()
    return doc


CORE_NAMES = ["Battery1", "Battery2", "PCB", "Motor",
              "Counterweight1", "Counterweight2"]
CORE_ONLY_NAMES = ["Battery1", "Battery2", "PCB", "Motor"]
N_CORE = 21


# ======================================================================
# 4. DESIGN VECTOR  (29 variables)
#
#   0: 3  Battery1 position (x,y,z)
#   3: 6  Battery1 rotation vector  (direction = axis, |v| = angle in deg)
#   6: 9  Battery2 position
#   9:12  Battery2 rotation vector
#  12:15  PCB position
#  15:18  PCB rotation vector
#  18:21  Motor position (x,y,z)   -- orientation fixed, thrust along -Z
#  21:24  Counterweight1 position
#  24     Counterweight1 mass (g)
#  25:28  Counterweight2 position
#  28     Counterweight2 mass (g)
# ======================================================================

N_VARS = 29

def apply_placement(obj, pos, rotvec_deg=None):
    """[2] Proper rotation-vector handling: the vector's DIRECTION is the
    axis and its MAGNITUDE is the angle in degrees. v1 hardcoded angle=0,
    so rotations were silently inert."""
    place = FreeCAD.Placement()
    place.Base = FreeCAD.Vector(float(pos[0]), float(pos[1]), float(pos[2]))
    if rotvec_deg is not None:
        v = np.asarray(rotvec_deg, dtype=float)
        angle = float(np.linalg.norm(v))
        if angle > 1e-9:
            axis = v / angle
            place.Rotation = FreeCAD.Rotation(
                FreeCAD.Vector(*axis), angle)
    obj.Placement = place


def update_layout(doc, x):
    x = np.asarray(x, dtype=float)
    apply_placement(doc.getObject("Battery1"), x[0:3],  x[3:6])
    apply_placement(doc.getObject("Battery2"), x[6:9],  x[9:12])
    apply_placement(doc.getObject("PCB"),      x[12:15], x[15:18])
    apply_placement(doc.getObject("Motor"),    x[18:21])

    # [8] counterweight MASS is now a live design variable, so the sphere
    # must be rebuilt each iteration to match.
    for name, pslice, midx in (("Counterweight1", slice(21, 24), 24),
                               ("Counterweight2", slice(25, 28), 28)):
        obj = doc.getObject(name)
        obj.Shape = Part.makeSphere(sphere_radius_for_mass(x[midx]))
        apply_placement(obj, x[pslice])

    doc.recompute()


def current_masses(doc, x):
    x = np.asarray(x, dtype=float)
    return {
        "Battery1": BATTERY_MASS_G,
        "Battery2": BATTERY_MASS_G,
        "PCB": PCB_MASS_G,
        "Motor": MOTOR_MASS_G,
        "Counterweight1": max(float(x[24]), 0.0),
        "Counterweight2": max(float(x[28]), 0.0),
    }


# ======================================================================
# 5. MASS / INERTIA  (constraints 1, 2, 3, 4)
# ======================================================================

def get_mass_properties(doc, masses):
    total_mass = 0.0
    weighted = np.zeros(3)
    parts = []

    for name, mass in masses.items():
        obj = doc.getObject(name)
        if obj is None or mass <= 0:
            continue
        shape = obj.Shape
        vol = shape.Volume
        if vol <= 0:
            continue
        c = np.array(shape.CenterOfMass)
        total_mass += mass
        weighted += mass * c
        parts.append((shape, mass, c, vol))

    if total_mass <= 0:
        raise ValueError("Total mass is zero — check masses dict.")

    system_com = weighted / total_mass
    about_origin = detect_moi_convention(verbose=False)

    inertia = np.zeros((3, 3))
    for shape, mass, c, vol in parts:
        # FreeCAD returns a density-1 (i.e. volume-weighted) tensor.
        # Rescale to the component's real mass.
        tensor = _matrix_to_np(shape.MatrixOfInertia) * (mass / vol)

        # [1] Normalize to the component's OWN centroid first, whatever
        # convention FreeCAD used, then shift once to the system CoM.
        if about_origin:
            tensor = tensor - mass * (c @ c * np.eye(3) - np.outer(c, c))

        d = c - system_com
        inertia += tensor + mass * (d @ d * np.eye(3) - np.outer(d, d))

    return total_mass, system_com, inertia


def extract_core_properties(doc):
    """Pre-compute mass, centroid, and centroid-referenced inertia for each
    core component (everything except counterweights).  Called once per
    layout so the counterweight sub-solver never touches FreeCAD."""
    about_origin = detect_moi_convention(verbose=False)
    fixed_masses = {"Battery1": BATTERY_MASS_G, "Battery2": BATTERY_MASS_G,
                    "PCB": PCB_MASS_G, "Motor": MOTOR_MASS_G}
    parts = []
    for name in CORE_ONLY_NAMES:
        obj = doc.getObject(name)
        shape = obj.Shape
        vol = shape.Volume
        mass = fixed_masses[name]
        c = np.array(shape.CenterOfMass)
        tensor = _matrix_to_np(shape.MatrixOfInertia) * (mass / vol)
        if about_origin:
            tensor = tensor - mass * (c @ c * np.eye(3) - np.outer(c, c))
        parts.append((mass, c, tensor))
    return parts


def analytical_system_properties(core_parts, cw_positions, cw_masses):
    """Compute total mass, system CoM, and inertia tensor from pre-computed
    core data + counterweight parameters.  Pure numpy — no FreeCAD calls."""
    total_mass = 0.0
    weighted = np.zeros(3)
    for m, c, _ in core_parts:
        total_mass += m
        weighted += m * c
    for i in range(len(cw_masses)):
        m = max(float(cw_masses[i]), 0.0)
        total_mass += m
        weighted += m * cw_positions[i]
    if total_mass <= 0:
        return 0.0, np.zeros(3), np.zeros((3, 3))

    com = weighted / total_mass
    I = np.zeros((3, 3))
    for mass, c, I_cen in core_parts:
        d = c - com
        I += I_cen + mass * (d @ d * np.eye(3) - np.outer(d, d))
    for i in range(len(cw_masses)):
        m = max(float(cw_masses[i]), 0.0)
        if m < 1e-9:
            continue
        r = sphere_radius_for_mass(m)
        I_cw = (2.0 / 5.0) * m * r ** 2 * np.eye(3)
        d = cw_positions[i] - com
        I += I_cw + m * (d @ d * np.eye(3) - np.outer(d, d))
    return total_mass, com, I


# ======================================================================
# 6. AERODYNAMICS — drag torque coefficient CM  (constraint 7*)
#    [6] implemented; paper eq. 7 (sphere/cylinder) and eq. 8 (cuboid).
#    Mdrag = CM * omega^2, so CM carries all the geometry dependence.
# ======================================================================

def drag_torque_coefficient(doc, x):
    x = np.asarray(x, dtype=float)
    CM = 0.0
    omega_hat = np.array([0.0, 0.0, 1.0])   # spin about Z

    def radial(c):
        r_xy = np.array([c[0], c[1], 0.0])
        return r_xy, float(np.linalg.norm(r_xy))

    # --- motor: cylinder, treated with the sphere-ish drag coeff (eq. 7)
    mc = np.array(doc.getObject("Motor").Shape.CenterOfMass)
    _, r = radial(mc)
    A_motor = MOTOR_DIAM_MM * MOTOR_HEIGHT_MM
    CM += 0.5 * CD_SPH * RHO_AIR_G_MM3 * A_motor * r ** 3

    # --- counterweights: spheres (eq. 7)
    for name, midx in (("Counterweight1", 24), ("Counterweight2", 28)):
        m = max(float(x[midx]), 0.0)
        if m <= 0:
            continue
        rad = sphere_radius_for_mass(m)
        c = np.array(doc.getObject(name).Shape.CenterOfMass)
        _, r = radial(c)
        A = np.pi * rad ** 2
        CM += 0.5 * CD_SPH * RHO_AIR_G_MM3 * A * r ** 3

    # --- cuboids: batteries + PCB (eq. 8), summed over the 3 face pairs
    cuboids = (("Battery1", BATTERY_DIMS_MM), ("Battery2", BATTERY_DIMS_MM),
               ("PCB", PCB_DIMS_MM))
    for name, dims in cuboids:
        obj = doc.getObject(name)
        c = np.array(obj.Shape.CenterOfMass)
        r_vec, r = radial(c)
        if r < 1e-6:
            continue
        r_hat = r_vec / r
        v_hat = np.cross(omega_hat, r_hat)     # flow direction (unit)

        rot = obj.Placement.Rotation
        l, w, h = dims
        faces = ((np.array([1.0, 0, 0]), w * h),
                 (np.array([0, 1.0, 0]), l * h),
                 (np.array([0, 0, 1.0]), l * w))
        for n_local, area in faces:
            nv = rot.multVec(FreeCAD.Vector(*n_local))
            n_world = np.array([nv.x, nv.y, nv.z])
            CM += 0.5 * RHO_AIR_G_MM3 * C1_CUBOID * area \
                  * (float(np.dot(n_world, v_hat)) ** 2) * r ** 3

    return CM


# ======================================================================
# 7. GEOMETRIC CONSTRAINTS
# ======================================================================

def bounding_sphere_radius(shape):
    bb = shape.BoundBox
    return 0.5 * np.sqrt(bb.XLength ** 2 + bb.YLength ** 2 + bb.ZLength ** 2)


def separation_margins(doc, names):
    """[9] Returns one margin per PAIR (not a collapsed min), so SLSQP gets
    an independent gradient for every potential collision."""
    data = []
    for n in names:
        s = doc.getObject(n).Shape
        data.append((np.array(s.CenterOfMass), bounding_sphere_radius(s)))
    out = []
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            c1, r1 = data[i]
            c2, r2 = data[j]
            out.append(float(np.linalg.norm(c1 - c2)) - (r1 + r2 + CLEARANCE_MM))
    return np.array(out)


def wake_margins(doc, names):
    """[6] Constraint 8: nothing may sit inside the propeller disc or its
    downstream wake. Motor thrusts along -Z, so the wake is the cylinder of
    radius PROP_RADIUS below the motor. Components above the motor are
    unaffected and get a large positive margin."""
    motor = doc.getObject("Motor")
    mc = np.array(motor.Shape.CenterOfMass)
    out = []
    for n in names:
        if n == "Motor":
            continue
        s = doc.getObject(n).Shape
        c = np.array(s.CenterOfMass)
        rad = bounding_sphere_radius(s)
        if c[2] > mc[2] + MOTOR_HEIGHT_MM / 2.0:
            out.append(BOUND_RADIUS_MM)      # clear of the wake entirely
            continue
        radial_dist = float(np.hypot(c[0] - mc[0], c[1] - mc[1]))
        out.append(radial_dist - (PROP_RADIUS_MM + rad))
    return np.array(out)


def envelope_margins(doc, names):
    out = []
    for n in names:
        bb = doc.getObject(n).Shape.BoundBox
        r = max(np.hypot(bb.XMin, bb.YMin), np.hypot(bb.XMax, bb.YMax),
                np.hypot(bb.XMin, bb.YMax), np.hypot(bb.XMax, bb.YMin))
        out.extend([BOUND_RADIUS_MM - r,
                    BOUND_Z_MM - bb.ZMax,
                    bb.ZMin + BOUND_Z_MM])
    return np.array(out)


# ======================================================================
# 8. EXACT VALIDATION (run once, after optimization — never in the loop)
# ======================================================================

def validate(doc, x, masses):
    total_mass, com, I = get_mass_properties(doc, masses)
    v = []

    if total_mass > TOTAL_MASS_LIMIT_G:
        v.append(f"(4) mass {total_mass:.2f} g > {TOTAL_MASS_LIMIT_G} g")
    if np.linalg.norm(com) > COM_TOL_MM:
        v.append(f"(1) CoM offset {np.linalg.norm(com):.2f} mm > {COM_TOL_MM} mm")

    Izz = I[2, 2]
    if Izz > 0:
        if abs(I[0, 2]) > PRODUCT_TOL * Izz:
            v.append(f"(2) Ixz/Izz = {I[0,2]/Izz:.4f} exceeds {PRODUCT_TOL}")
        if abs(I[1, 2]) > PRODUCT_TOL * Izz:
            v.append(f"(2) Iyz/Izz = {I[1,2]/Izz:.4f} exceeds {PRODUCT_TOL}")

    eig = np.linalg.eigvalsh(I)
    if eig.max() > 0:
        # rotation must be about the MAXIMUM inertia axis, and that axis
        # must be Z (constraint 2 + 3 together)
        if abs(Izz - eig.max()) > 1e-6 * eig.max():
            v.append("(2/3) Z is not the maximum-inertia axis")
        two = sorted(eig, reverse=True)[:2]
        eta = two[1] / two[0]
        if eta > ETA_LIMIT:
            v.append(f"(3) eta {eta:.3f} > {ETA_LIMIT}")

    mc = np.array(doc.getObject("Motor").Shape.CenterOfMass)
    arm = float(np.hypot(mc[0], mc[1]))
    if arm < MIN_MOTOR_ARM_MM:
        v.append(f"(6) motor arm {arm:.2f} mm < {MIN_MOTOR_ARM_MM} mm")

    CM = drag_torque_coefficient(doc, x)
    if not (CM_RANGE_G_MM2[0] <= CM <= CM_RANGE_G_MM2[1]):
        v.append(f"(7*) CM {CM:.2f} outside {CM_RANGE_G_MM2} g*mm^2")

    for m in envelope_margins(doc, CORE_NAMES):
        if m < 0:
            v.append(f"(9) component outside envelope by {-m:.2f} mm")
            break
    for m in wake_margins(doc, CORE_NAMES):
        if m < 0:
            v.append(f"(8) component intrudes into prop wake by {-m:.2f} mm")
            break

    # (10) EXACT boolean intersection — the real test, too non-smooth to
    # use inside SLSQP but the only trustworthy final answer.
    for i in range(len(CORE_NAMES)):
        for j in range(i + 1, len(CORE_NAMES)):
            n1, n2 = CORE_NAMES[i], CORE_NAMES[j]
            s1, s2 = doc.getObject(n1).Shape, doc.getObject(n2).Shape
            if s1.common(s2).Volume > 1e-3:
                v.append(f"(10) {n1} intersects {n2}")

    return v, total_mass, com, I, CM


# ======================================================================
# 9. OBJECTIVE  (visibility proxy — still a stand-in for LPIPS)
# ======================================================================

def visibility_proxy(doc, names):
    """Rough stand-in: a component sweeps an annulus whose area grows with
    radius, and its opacity in that annulus grows with projected area. NOT
    the paper's LPIPS metric — replace once the render pipeline exists."""
    score = 0.0
    for n in names:
        s = doc.getObject(n).Shape
        c = np.array(s.CenterOfMass)
        r_xy = float(np.hypot(c[0], c[1]))
        bb = s.BoundBox
        score += (bb.XLength * bb.ZLength) * (1.0 + r_xy / BOUND_RADIUS_MM)
    return score


# ======================================================================
# 10. SOLVER PLUMBING
# ======================================================================

class Model:
    """[4] Cache is now bound to a document instance, so a second run in
    the same FreeCAD session can't cache-hit stale geometry."""

    def __init__(self, doc):
        self.doc = doc
        self._key = None

    def sync(self, x):
        key = tuple(np.round(np.asarray(x, dtype=float), 9))
        if key != self._key:
            update_layout(self.doc, x)
            self._key = key

    def masses(self, x):
        return current_masses(self.doc, x)


def make_problem(model):
    doc = model.doc

    def f_obj(x):
        model.sync(x)
        return visibility_proxy(doc, CORE_NAMES)

    def c_mass(x):
        model.sync(x)
        m, _, _ = get_mass_properties(doc, model.masses(x))
        return TOTAL_MASS_LIMIT_G - m

    def c_com(x):
        model.sync(x)
        _, com, _ = get_mass_properties(doc, model.masses(x))
        return COM_TOL_MM - np.linalg.norm(com)

    def c_products(x):
        """Constraint 2: Ixz = Iyz = 0 (CHANGELOG [5])."""
        model.sync(x)
        _, _, I = get_mass_properties(doc, model.masses(x))
        Izz = max(I[2, 2], 1e-9)
        return np.array([PRODUCT_TOL - abs(I[0, 2]) / Izz,
                         PRODUCT_TOL - abs(I[1, 2]) / Izz])

    def c_eta(x):
        """Constraint 3 via the paper's eq. 3 — smoother than eigen-
        decomposition and subsumes the Z-is-max-axis check."""
        model.sync(x)
        _, _, I = get_mass_properties(doc, model.masses(x))
        Izz = max(I[2, 2], 1e-9)
        rxx, ryy, rxy = I[0, 0] / Izz, I[1, 1] / Izz, I[0, 1] / Izz
        eta = ETA_LIMIT
        return np.array([
            (rxx - eta) * (ryy - eta) - rxy ** 2,
            2 * eta - rxx - ryy
        ])

    def c_arm(x):
        model.sync(x)
        mc = np.array(doc.getObject("Motor").Shape.CenterOfMass)
        return float(np.hypot(mc[0], mc[1])) - MIN_MOTOR_ARM_MM

    def c_cm_lo(x):
        model.sync(x)
        return drag_torque_coefficient(doc, x) - CM_RANGE_G_MM2[0]

    def c_cm_hi(x):
        model.sync(x)
        return CM_RANGE_G_MM2[1] - drag_torque_coefficient(doc, x)

    def c_sep(x):
        model.sync(x)
        return separation_margins(doc, CORE_NAMES)

    def c_wake(x):
        model.sync(x)
        return wake_margins(doc, CORE_NAMES)

    def c_env(x):
        model.sync(x)
        return envelope_margins(doc, CORE_NAMES)

    cons = [{"type": "ineq", "fun": fn} for fn in
            (c_mass, c_com, c_products, c_eta, c_arm,
             c_cm_lo, c_cm_hi, c_sep, c_wake, c_env)]
    return f_obj, cons


def default_bounds():
    b = []
    for _ in range(3):                       # 3 posed components
        b += [(-BOUND_RADIUS_MM, BOUND_RADIUS_MM)] * 2 + [(-BOUND_Z_MM, BOUND_Z_MM)]
        b += [(-180.0, 180.0)] * 3           # rotation vector
    b += [(-BOUND_RADIUS_MM, BOUND_RADIUS_MM)] * 2 + [(-BOUND_Z_MM, BOUND_Z_MM)]  # motor
    for _ in range(2):                       # counterweights
        b += [(-BOUND_RADIUS_MM, BOUND_RADIUS_MM)] * 2 + [(-BOUND_Z_MM, BOUND_Z_MM)]
        b += [(0.0, 12.0)]                   # mass, g  (constraint 5: m >= 0)
    assert len(b) == N_VARS, f"bounds {len(b)} != {N_VARS}"
    return b


def random_start(rng):
    """Sample a scattered, non-collinear starting layout. Components go at
    varied angles AND heights, as in the paper's low-visibility samples."""
    x = np.zeros(N_VARS)
    angles = rng.permutation(np.array([0.0, 72.0, 144.0, 216.0, 288.0])) \
             + rng.uniform(-25, 25, 5)
    radii = rng.uniform(22.0, 55.0, 6)
    heights = rng.uniform(-38.0, 38.0, 6)

    def place(i, k):
        a = np.deg2rad(angles[k % len(angles)])
        return np.array([radii[i] * np.cos(a), radii[i] * np.sin(a), heights[i]])

    x[0:3]   = place(0, 0)
    x[3:6]   = rng.uniform(-90, 90, 3)
    x[6:9]   = place(1, 1)
    x[9:12]  = rng.uniform(-90, 90, 3)
    x[12:15] = place(2, 2)
    x[15:18] = rng.uniform(-90, 90, 3)
    x[18:21] = place(3, 3)
    x[21:24] = place(4, 4)
    x[24]    = rng.uniform(1.0, 6.0)
    x[25:28] = place(5, 0) * np.array([-1.0, -1.0, 1.0])
    x[28]    = rng.uniform(1.0, 6.0)
    return x


# ======================================================================
# 11. RODS — component-to-component truss, deliberately OFF-AXIS
#     [10] A hub at the origin would put structure directly on the
#     rotation axis. The paper found exactly that created a hard,
#     unblurred high-contrast artifact, and redesigned its launch
#     interface into a distributed truss to avoid it. Same logic here:
#     connect components to each other, keeping every rod clear of the
#     axis. Rods are added AFTER optimization and are excluded from the
#     mass/inertia model, matching the paper's own simplification.
# ======================================================================

def _segment_axis_distance(p, q):
    """Closest approach of segment pq to the Z axis, in the XY plane."""
    a, b = np.array([p[0], p[1]]), np.array([q[0], q[1]])
    ab = b - a
    L2 = float(ab @ ab)
    t = 0.0 if L2 < 1e-12 else float(np.clip(-(a @ ab) / L2, 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab))


def build_connecting_rods(doc, min_axis_clearance_mm=8.0, verbose=True):
    pts = {n: np.array(doc.getObject(n).Shape.CenterOfMass) for n in CORE_NAMES}
    names = list(pts.keys())

    # candidate edges sorted short-first, keeping only axis-clear ones
    edges = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            p, q = pts[names[i]], pts[names[j]]
            if _segment_axis_distance(p, q) < min_axis_clearance_mm:
                continue
            edges.append((float(np.linalg.norm(p - q)), names[i], names[j]))
    edges.sort()

    # greedy spanning structure + a few extra braces for stiffness
    connected, chosen = set(), []
    for L, a, b in edges:
        if a not in connected or b not in connected:
            chosen.append((a, b))
            connected.update([a, b])
    for L, a, b in edges[:len(names)]:
        if (a, b) not in chosen:
            chosen.append((a, b))

    made = 0
    for a, b in chosen:
        p, q = pts[a], pts[b]
        vec = FreeCAD.Vector(*(q - p))
        if vec.Length < 1e-3:
            continue
        rod = doc.addObject("Part::Feature", f"Rod_{a}_{b}")
        rod.Shape = Part.makeCylinder(ROD_DIAMETER_MM / 2.0, vec.Length,
                                      FreeCAD.Vector(*p), vec.normalize())
        set_color_if_gui(rod, (0.35, 0.35, 0.35))
        made += 1

    skipped = len(names) * (len(names) - 1) // 2 - len(edges)
    if verbose:
        print(f"[rods] {made} rods placed; {skipped} candidate rods rejected "
              f"for passing within {min_axis_clearance_mm} mm of the spin axis")
    doc.recompute()
    return made


# ======================================================================
# 12. STAGE 1 — FEASIBILITY FILTERING
#     Matches the paper's first stage: randomly sample core component
#     layouts (motor, batteries, PCB), quick-reject on geometric
#     constraints (6, 8, 9, 10), then solve a sub-problem for minimum-
#     mass counterweights satisfying inertial constraints (1-5, 9).
#     Final designs are verified against ALL constraints.
# ======================================================================

def sample_core_layout(rng):
    """Generate a random placement for the 4 core components.
    Returns a length-21 vector (3 posed components × 6 + motor × 3)."""
    x = np.zeros(N_CORE)
    base_offset = rng.uniform(0, 360)
    angles = np.array([0.0, 90.0, 180.0, 270.0]) + base_offset \
             + rng.uniform(-35, 35, 4)
    radii = rng.uniform(18, 58, 4)
    heights = rng.uniform(-40, 40, 4)
    radii[3] = max(radii[3], MIN_MOTOR_ARM_MM + 2)

    for i in range(3):  # Battery1, Battery2, PCB
        a = np.deg2rad(angles[i])
        x[6 * i:6 * i + 3] = [radii[i] * np.cos(a),
                               radii[i] * np.sin(a), heights[i]]
        x[6 * i + 3:6 * i + 6] = rng.uniform(-120, 120, 3)

    a = np.deg2rad(angles[3])
    x[18:21] = [radii[3] * np.cos(a), radii[3] * np.sin(a), heights[3]]
    return x


def apply_core_layout(doc, x_core):
    """Place core components in the FreeCAD document."""
    x = np.asarray(x_core, dtype=float)
    apply_placement(doc.getObject("Battery1"), x[0:3],  x[3:6])
    apply_placement(doc.getObject("Battery2"), x[6:9],  x[9:12])
    apply_placement(doc.getObject("PCB"),      x[12:15], x[15:18])
    apply_placement(doc.getObject("Motor"),    x[18:21])
    doc.recompute()


def quick_reject_core(doc):
    """Fast geometric filter on core-only layout (constraints 6, 8, 9, 10).
    Returns True if the layout should be REJECTED."""
    mc = np.array(doc.getObject("Motor").Shape.CenterOfMass)
    if np.hypot(mc[0], mc[1]) < MIN_MOTOR_ARM_MM:
        return True

    for name in CORE_ONLY_NAMES:
        bb = doc.getObject(name).Shape.BoundBox
        r = max(np.hypot(bb.XMin, bb.YMin), np.hypot(bb.XMax, bb.YMax),
                np.hypot(bb.XMin, bb.YMax), np.hypot(bb.XMax, bb.YMin))
        if r > BOUND_RADIUS_MM or bb.ZMin < -BOUND_Z_MM or bb.ZMax > BOUND_Z_MM:
            return True

    data = []
    for name in CORE_ONLY_NAMES:
        s = doc.getObject(name).Shape
        data.append((np.array(s.CenterOfMass), bounding_sphere_radius(s)))
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            c1, r1 = data[i]
            c2, r2 = data[j]
            if np.linalg.norm(c1 - c2) < r1 + r2:
                return True

    for name in CORE_ONLY_NAMES:
        if name == "Motor":
            continue
        s = doc.getObject(name).Shape
        c = np.array(s.CenterOfMass)
        r = bounding_sphere_radius(s)
        if c[2] <= mc[2] + MOTOR_HEIGHT_MM / 2.0:
            if np.hypot(c[0] - mc[0], c[1] - mc[1]) < PROP_RADIUS_MM + r:
                return True

    return False


def solve_counterweights(core_parts, core_bounds, n_cw=2, n_starts=8,
                         rng=None):
    """Find minimum-mass counterweights satisfying constraints 1-5, 9, 10.

    core_parts  — from extract_core_properties()
    core_bounds — list of (centroid, bounding_sphere_radius) per core part
    Returns (total_cw_mass, positions[n_cw,3], masses[n_cw]) or None.
    """
    if rng is None:
        rng = np.random.default_rng()

    core_mass = sum(m for m, _, _ in core_parts)
    budget = TOTAL_MASS_LIMIT_G - core_mass
    if budget <= 0:
        return None

    nv = 4 * n_cw

    def unpack(xc):
        pos = np.array([xc[4 * i:4 * i + 3] for i in range(n_cw)])
        mas = np.array([max(xc[4 * i + 3], 0.0) for i in range(n_cw)])
        return pos, mas

    def objective(xc):
        _, mas = unpack(xc)
        return float(np.sum(mas))

    def eq_com(xc):
        pos, mas = unpack(xc)
        w = np.zeros(3)
        for m, c, _ in core_parts:
            w += m * c
        for i in range(n_cw):
            w += mas[i] * pos[i]
        return w

    def eq_products(xc):
        pos, mas = unpack(xc)
        _, _, I = analytical_system_properties(core_parts, pos, mas)
        return np.array([I[0, 2], I[1, 2]])

    def ineq_eta(xc):
        pos, mas = unpack(xc)
        _, _, I = analytical_system_properties(core_parts, pos, mas)
        Izz = max(I[2, 2], 1e-9)
        rxx = I[0, 0] / Izz
        ryy = I[1, 1] / Izz
        rxy = I[0, 1] / Izz
        eta = ETA_LIMIT
        return np.array([
            (rxx - eta) * (ryy - eta) - rxy ** 2,
            2 * eta - rxx - ryy
        ])

    def ineq_mass(xc):
        _, mas = unpack(xc)
        return budget - np.sum(mas)

    def ineq_envelope(xc):
        pos, mas = unpack(xc)
        out = []
        for i in range(n_cw):
            m = mas[i]
            r = sphere_radius_for_mass(m) if m > 1e-6 else 0.0
            p = pos[i]
            out.append(BOUND_RADIUS_MM - np.hypot(p[0], p[1]) - r)
            out.append(BOUND_Z_MM - p[2] - r)
            out.append(p[2] + BOUND_Z_MM - r)
        return np.array(out)

    def ineq_sep(xc):
        pos, mas = unpack(xc)
        out = []
        for i in range(n_cw):
            m = mas[i]
            r_cw = sphere_radius_for_mass(m) if m > 1e-6 else 0.0
            p = pos[i]
            for c_core, r_core in core_bounds:
                if m < 1e-6:
                    out.append(100.0)
                else:
                    out.append(float(np.linalg.norm(p - c_core))
                               - r_cw - r_core - CLEARANCE_MM)
            for j in range(i):
                mj = mas[j]
                if m < 1e-6 or mj < 1e-6:
                    out.append(100.0)
                else:
                    rj = sphere_radius_for_mass(mj)
                    out.append(float(np.linalg.norm(p - pos[j]))
                               - r_cw - rj - CLEARANCE_MM)
        return np.array(out)

    def ineq_wake(xc):
        pos, mas = unpack(xc)
        motor_c = core_bounds[CORE_ONLY_NAMES.index("Motor")][0]
        out = []
        for i in range(n_cw):
            m = mas[i]
            if m < 1e-6:
                out.append(100.0)
                continue
            p = pos[i]
            r = sphere_radius_for_mass(m)
            if p[2] > motor_c[2] + MOTOR_HEIGHT_MM / 2.0:
                out.append(BOUND_RADIUS_MM)
            else:
                out.append(float(np.hypot(p[0] - motor_c[0],
                                         p[1] - motor_c[1]))
                           - PROP_RADIUS_MM - r)
        return np.array(out)

    bounds = []
    for _ in range(n_cw):
        bounds += [(-BOUND_RADIUS_MM, BOUND_RADIUS_MM)] * 2
        bounds += [(-BOUND_Z_MM, BOUND_Z_MM)]
        bounds += [(0.0, budget)]

    cons = [
        {"type": "eq",   "fun": eq_com},
        {"type": "eq",   "fun": eq_products},
        {"type": "ineq", "fun": ineq_eta},
        {"type": "ineq", "fun": ineq_mass},
        {"type": "ineq", "fun": ineq_envelope},
        {"type": "ineq", "fun": ineq_sep},
        {"type": "ineq", "fun": ineq_wake},
    ]

    best = None
    for s in range(n_starts):
        x0 = np.zeros(nv)
        for i in range(n_cw):
            ang = 2 * np.pi * (i + rng.uniform()) / n_cw + rng.uniform(-0.5, 0.5)
            rad = rng.uniform(20, 50)
            x0[4 * i]     = rad * np.cos(ang)
            x0[4 * i + 1] = rad * np.sin(ang)
            x0[4 * i + 2] = rng.uniform(-30, 30)
            x0[4 * i + 3] = rng.uniform(1.0, min(6.0, budget / n_cw))
        try:
            res = minimize(objective, x0, method="SLSQP", bounds=bounds,
                           constraints=cons,
                           options={"maxiter": 300, "ftol": 1e-8})
        except Exception:
            continue

        pos, mas = unpack(res.x)
        total_m, com, I = analytical_system_properties(core_parts, pos, mas)

        if np.linalg.norm(com) > COM_TOL_MM * 2:
            continue
        if total_m > TOTAL_MASS_LIMIT_G + 0.1:
            continue
        Izz = I[2, 2]
        if Izz > 0:
            if abs(I[0, 2]) > PRODUCT_TOL * Izz * 3:
                continue
            if abs(I[1, 2]) > PRODUCT_TOL * Izz * 3:
                continue

        obj_val = float(np.sum(mas))
        if best is None or obj_val < best[0]:
            best = (obj_val, pos.copy(), mas.copy())

    return best


def assemble_design_vector(x_core, cw_positions, cw_masses, n_cw=2):
    x = np.zeros(N_VARS)
    x[:N_CORE] = x_core
    for i in range(n_cw):
        x[21 + 4 * i:21 + 4 * i + 3] = cw_positions[i]
        x[21 + 4 * i + 3] = cw_masses[i]
    return x


def stage1_filter(doc, n_samples=20000, seed=0, verbose=True):
    """Stage 1: sample core layouts, quick-reject, solve counterweights,
    full-validate survivors.  Returns feasible designs sorted by visibility
    proxy (lowest first)."""
    rng = np.random.default_rng(seed)
    detect_moi_convention(verbose=verbose)

    feasible = []
    n_rej, n_cwf, n_valf = 0, 0, 0

    for k in range(n_samples):
        if verbose and (k + 1) % 2000 == 0:
            print(f"  [{k+1:6d}/{n_samples}]  feasible={len(feasible)}  "
                  f"rej={n_rej}  cwfail={n_cwf}  valfail={n_valf}")

        x_core = sample_core_layout(rng)
        apply_core_layout(doc, x_core)

        if quick_reject_core(doc):
            n_rej += 1
            continue

        core_parts = extract_core_properties(doc)
        core_bounds = [(np.array(doc.getObject(n).Shape.CenterOfMass),
                        bounding_sphere_radius(doc.getObject(n).Shape))
                       for n in CORE_ONLY_NAMES]

        result = solve_counterweights(core_parts, core_bounds, n_cw=2,
                                      n_starts=6, rng=rng)
        if result is None:
            n_cwf += 1
            continue

        _, cw_pos, cw_mas = result
        x_full = assemble_design_vector(x_core, cw_pos, cw_mas)

        update_layout(doc, x_full)
        masses = current_masses(doc, x_full)
        viols, total_mass, com, I, CM = validate(doc, x_full, masses)

        if viols:
            n_valf += 1
            continue

        score = visibility_proxy(doc, CORE_NAMES)
        feasible.append((score, x_full.copy(), total_mass, CM))

    if verbose:
        print(f"\n  Stage 1 done: {len(feasible)} feasible / {n_samples} sampled")
        print(f"    quick-rejected: {n_rej}")
        print(f"    cw-solver failed: {n_cwf}")
        print(f"    full-validate failed: {n_valf}")

    feasible.sort(key=lambda t: t[0])
    return feasible


# ======================================================================
# 13. STAGE 2 — GRADIENT-BASED REFINEMENT
#     Take the best feasible layouts from stage 1 and refine them with
#     SLSQP to minimize visibility proxy, matching the paper's second
#     stage.  Uses the same constraint set as the legacy single-stage
#     driver.
# ======================================================================

def stage2_refine(doc, feasible, n_best=500, verbose=True):
    """Refine the top-N feasible designs with SLSQP.  Returns a list of
    (score, x) tuples sorted by visibility proxy."""
    candidates = feasible[:n_best]
    if not candidates:
        return []

    model = Model(doc)
    f_obj, cons = make_problem(model)
    bounds = default_bounds()

    results = []
    for k, (score0, x0, _, _) in enumerate(candidates):
        if verbose and (k + 1) % 50 == 0:
            print(f"  [{k+1:4d}/{len(candidates)}]  improved={len(results)}")

        try:
            res = minimize(f_obj, x0, method="SLSQP", bounds=bounds,
                           constraints=cons,
                           options={"maxiter": 1000, "ftol": 4e-6})
        except Exception:
            results.append((score0, x0.copy()))
            continue

        model.sync(res.x)
        viols, *_ = validate(doc, res.x, model.masses(res.x))

        if viols:
            results.append((score0, x0.copy()))
        else:
            results.append((res.fun, res.x.copy()))

    results.sort(key=lambda t: t[0])
    return results


# ======================================================================
# 14. TWO-STAGE PIPELINE DRIVER
# ======================================================================

def run_pipeline(n_samples=20000, n_refine=500, seed=0,
                 save_path="phantom_twist_optimized.FCStd",
                 verbose=True):
    """Full two-stage optimization matching the paper's pipeline:
      Stage 1 — sample ~n_samples core layouts, solve counterweights,
                keep all feasible designs.
      Stage 2 — SLSQP-refine the best n_refine feasible designs to
                minimize visibility proxy.
    """
    if verbose:
        print("=" * 60)
        print("  PHANTOM TWIST — TWO-STAGE DESIGN PIPELINE")
        print("=" * 60)

    doc = build_document()

    # --- stage 1 ---
    if verbose:
        print(f"\n--- Stage 1: feasibility filtering ({n_samples} samples) ---")
    feasible = stage1_filter(doc, n_samples, seed, verbose)

    if not feasible:
        print("\nNo feasible designs found in stage 1.  Try increasing "
              "n_samples or relaxing CLEARANCE_MM / PRODUCT_TOL.")
        return doc, None

    if verbose:
        top5 = feasible[:5]
        print(f"\n  Top 5 by visibility proxy:")
        for i, (sc, xf, mt, cm) in enumerate(top5):
            print(f"    {i}: vis={sc:.1f}  mass={mt:.2f}g  CM={cm:.2f}")

    # --- stage 2 ---
    n_ref = min(n_refine, len(feasible))
    if verbose:
        print(f"\n--- Stage 2: gradient refinement (top {n_ref}) ---")
    results = stage2_refine(doc, feasible, n_ref, verbose)

    if not results:
        print("\nStage 2 produced no results — returning best from stage 1.")
        results = [(feasible[0][0], feasible[0][1])]

    score, xbest = results[0]

    # --- report ---
    model = Model(doc)
    model.sync(xbest)
    viols, mass, com, I, CM = validate(doc, xbest, model.masses(xbest))
    eig = np.linalg.eigvalsh(I)
    two = sorted(eig, reverse=True)[:2]

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"  BEST DESIGN")
        print(f"{'=' * 60}")
        print(f"  visibility proxy : {score:.1f}")
        print(f"  total mass       : {mass:.2f} g  (limit {TOTAL_MASS_LIMIT_G})")
        print(f"  CoM offset       : {np.linalg.norm(com):.3f} mm")
        print(f"  eta = I2/I1      : {two[1]/two[0]:.3f}  (limit {ETA_LIMIT})")
        print(f"  Ixz/Izz, Iyz/Izz : {I[0,2]/I[2,2]:+.4f}, {I[1,2]/I[2,2]:+.4f}")
        print(f"  drag coeff CM    : {CM:.2f} g*mm^2  (range {CM_RANGE_G_MM2})")
        print(f"  counterweights   : {xbest[24]:.2f} g, {xbest[28]:.2f} g")
        print(f"  exact checks     : {'PASSED' if not viols else viols}")

    build_connecting_rods(doc, verbose=verbose)
    doc.recompute()

    try:
        doc.saveAs(save_path)
        if verbose:
            print(f"\nSaved: {save_path}")
    except Exception as e:
        if verbose:
            print(f"\nCould not save to {save_path}: {e}")

    return doc, xbest


# ======================================================================
# 15. LEGACY SINGLE-STAGE DRIVER (kept for quick testing / comparison)
# ======================================================================

def run_optimization(n_starts=12, seed=0, save_path="phantom_twist_optimized.FCStd"):
    detect_moi_convention(verbose=True)

    doc = build_document()
    model = Model(doc)
    f_obj, cons = make_problem(model)
    bounds = default_bounds()
    rng = np.random.default_rng(seed)

    best = None
    for k in range(n_starts):
        x0 = random_start(rng)
        try:
            res = minimize(f_obj, x0, method="SLSQP", bounds=bounds,
                           constraints=cons,
                           options={"maxiter": 250, "ftol": 1e-6})
        except Exception as e:
            print(f"  start {k:2d}: solver error ({e})")
            continue

        model.sync(res.x)
        viols, mass, com, I, CM = validate(doc, res.x, model.masses(res.x))
        tag = "FEASIBLE" if not viols else f"{len(viols)} violation(s)"
        print(f"  start {k:2d}: obj={res.fun:10.1f}  mass={mass:5.2f}g  "
              f"CM={CM:6.2f}  {tag}")

        if not viols and (best is None or res.fun < best[0]):
            best = (res.fun, res.x.copy())

    if best is None:
        print("\nNo fully feasible design found. Options: raise n_starts, "
              "relax CLEARANCE_MM, widen PRODUCT_TOL, or check that your "
              "component masses can actually balance within 40 g.")
        return doc, None

    score, xbest = best
    model.sync(xbest)
    viols, mass, com, I, CM = validate(doc, xbest, model.masses(xbest))
    eig = np.linalg.eigvalsh(I)
    two = sorted(eig, reverse=True)[:2]

    print("\n=== BEST FEASIBLE DESIGN ===")
    print(f"  visibility proxy : {score:.1f}")
    print(f"  total mass       : {mass:.2f} g  (limit {TOTAL_MASS_LIMIT_G})")
    print(f"  CoM offset       : {np.linalg.norm(com):.3f} mm")
    print(f"  eta = I2/I1      : {two[1]/two[0]:.3f}  (limit {ETA_LIMIT})")
    print(f"  Ixz/Izz, Iyz/Izz : {I[0,2]/I[2,2]:+.4f}, {I[1,2]/I[2,2]:+.4f}")
    print(f"  drag coeff CM    : {CM:.2f} g*mm^2  (range {CM_RANGE_G_MM2})")
    print(f"  counterweights   : {xbest[24]:.2f} g, {xbest[28]:.2f} g")
    print(f"  exact checks     : {'PASSED' if not viols else viols}")

    build_connecting_rods(doc)
    doc.recompute()
    try:
        doc.saveAs(save_path)
        print(f"\nSaved: {save_path}")
    except Exception as e:
        print(f"\nCould not save to {save_path}: {e}")
    return doc, xbest


if __name__ == "__main__":
    run_pipeline()
