"""
Phantom Twist style single-propeller UAV — FreeCAD optimization starter script
================================================================================

Run this INSIDE FreeCAD's Python console, or launch FreeCAD in headless/console
mode and exec() this file:

    freecad -c phantom_twist_optimizer.py

It does three things:
  1. Builds parametric solids for the core components (motor, 2x battery,
     PCB, up to 2 counterweights) as simplified primitives.
  2. Extracts mass/inertia properties directly from the FreeCAD shapes so you
     don't have to hand-derive the inertia tensor.
  3. Wraps a constraint-checking + SLSQP optimization loop (scipy) around it,
     mirroring the constraint set described in the Phantom Twist paper
     (RSS 2026, Wang, Yu, Matthews, Alexander, Kriegman, Rubenstein).

The visibility/LPIPS objective is left as a stub — that part needs an
external rendering + perceptual-similarity pipeline (see notes at bottom).
This script gets you a *feasible, well-balanced geometric layout* first,
which is the harder mechanical-design half of the problem.

Requires: FreeCAD >= 0.20 (Part, FreeCAD modules), scipy, numpy
"""

import FreeCAD
import Part
import numpy as np
from scipy.optimize import minimize

# ----------------------------------------------------------------------
# 1. CONSTANTS — pulled from the published constraint set. Adjust these
#    to match your actual hardware (motor datasheet, battery dims, etc.)
# ----------------------------------------------------------------------

MOTOR_MASS_G      = 6.0     # placeholder — use your motor's actual mass
MOTOR_DIAM_MM     = 12.0
MOTOR_HEIGHT_MM   = 15.0

BATTERY_MASS_G    = 4.5     # each
BATTERY_DIMS_MM   = (20.0, 10.0, 4.0)   # L x W x H

PCB_MASS_G        = 3.0
PCB_DIMS_MM       = (25.0, 20.0, 1.6)

COUNTERWEIGHT_DENSITY_G_MM3 = 0.0079    # steel ~7.9 g/cm^3 -> g/mm^3

TOTAL_MASS_LIMIT_G   = 40.0
ETA_LIMIT            = 0.75             # I2/I1 <= 0.75
MIN_MOTOR_ARM_MM      = 15.0
BOUND_RADIUS_MM        = 70.0
BOUND_Z_MM              = 55.0
CM_DRAG_COEFF_RANGE_G_MM2 = (20.0, 60.0)  # CM must land in this band

RHO_AIR = 1.225e-9   # kg/mm^3 (air density, converted for mm-based units)
CD_SPH = 0.47
C1_CUBOID = 1.3

# ----------------------------------------------------------------------
# 2. DOCUMENT + COMPONENT BUILDERS
# ----------------------------------------------------------------------

def build_document():
    doc = FreeCAD.newDocument("PhantomTwist")
    return doc


def set_color_if_gui(obj, rgb):
    """ViewObject only exists when FreeCADGui is loaded (i.e. not in
    freecadcmd / headless console mode). Skip silently otherwise."""
    if getattr(obj, "ViewObject", None) is not None:
        obj.ViewObject.ShapeColor = rgb


def make_motor(doc):
    obj = doc.addObject("Part::Feature", "Motor")
    obj.Shape = Part.makeCylinder(MOTOR_DIAM_MM / 2.0, MOTOR_HEIGHT_MM)
    set_color_if_gui(obj, (0.6, 0.2, 0.8))  # purple, matches paper's color coding
    return obj


def make_battery(doc, name):
    l, w, h = BATTERY_DIMS_MM
    obj = doc.addObject("Part::Feature", name)
    obj.Shape = Part.makeBox(l, w, h)
    set_color_if_gui(obj, (0.2, 0.7, 0.2))  # green
    return obj


def make_pcb(doc):
    l, w, h = PCB_DIMS_MM
    obj = doc.addObject("Part::Feature", "PCB")
    obj.Shape = Part.makeBox(l, w, h)
    set_color_if_gui(obj, (0.2, 0.4, 0.9))  # blue
    return obj


def make_counterweight(doc, name, mass_g):
    # sphere volume from target mass and density
    vol_mm3 = mass_g / COUNTERWEIGHT_DENSITY_G_MM3
    radius = (3.0 * vol_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
    obj = doc.addObject("Part::Feature", name)
    obj.Shape = Part.makeSphere(radius)
    set_color_if_gui(obj, (0.9, 0.1, 0.1))  # red
    return obj, radius


# ----------------------------------------------------------------------
# 3. PLACEMENT FROM A PARAMETER VECTOR
#
#    x layout (mirrors paper's 23 + 4n variable structure, simplified):
#      x[0:3]   battery1 position (x,y,z)
#      x[3:6]   battery1 orientation (axis-angle, small-angle approx)
#      x[6:9]   battery2 position
#      x[9:12]  battery2 orientation
#      x[12:15] PCB position
#      x[15:18] PCB orientation
#      x[18:20] motor (x, y) position   -- motor z fixed by design
#      x[20:23] counterweight 1: (x, y, mass_g)   [optional, n=1 example]
# ----------------------------------------------------------------------

def apply_placement(obj, pos, rot_axis_angle=None):
    place = FreeCAD.Placement()
    place.Base = FreeCAD.Vector(*pos)
    if rot_axis_angle is not None:
        axis = FreeCAD.Vector(*rot_axis_angle[:3])
        angle_deg = rot_axis_angle[3] if len(rot_axis_angle) > 3 else 0.0
        if axis.Length > 1e-9:
            place.Rotation = FreeCAD.Rotation(axis, angle_deg)
    obj.Placement = place


def update_layout(doc, x):
    apply_placement(doc.Battery1, x[0:3], list(x[3:6]) + [0])
    apply_placement(doc.Battery2, x[6:9], list(x[9:12]) + [0])
    apply_placement(doc.PCB, x[12:15], list(x[15:18]) + [0])
    apply_placement(doc.Motor, (x[18], x[19], -30.0))  # motor z offset, adjust as needed
    if hasattr(doc, "Counterweight1"):
        apply_placement(doc.Counterweight1, (x[20], x[21], 0.0))
        # Note: resizing sphere radius per-iteration for mass x[22] requires
        # rebuilding the shape; for a first pass, keep counterweight mass fixed
        # and only optimize position, then do a second pass on mass.
    doc.recompute()


# ----------------------------------------------------------------------
# 4. MASS / INERTIA EXTRACTION (replaces hand-derived tensor math)
# ----------------------------------------------------------------------

def get_mass_properties(doc, densities_g_mm3):
    """
    densities_g_mm3: dict mapping object Name -> density (g/mm^3)
    Returns total_mass_g, center_of_mass (mm, np.array), inertia_tensor (g*mm^2, 3x3 np.array)
    computed about the assembly's own center of mass.
    """
    total_mass = 0.0
    weighted_com = np.zeros(3)
    component_data = []

    for obj in doc.Objects:
        if not hasattr(obj, "Shape") or obj.Name not in densities_g_mm3:
            continue
        shape = obj.Shape
        vol = shape.Volume  # mm^3
        rho = densities_g_mm3[obj.Name]
        mass = vol * rho
        com = np.array(shape.CenterOfMass)  # mm
        total_mass += mass
        weighted_com += mass * com
        component_data.append((obj.Name, shape, mass, com))

    if total_mass <= 0:
        raise ValueError("Total mass is zero — check densities dict / shapes.")

    system_com = weighted_com / total_mass

    # Parallel-axis-theorem inertia tensor about system_com
    inertia = np.zeros((3, 3))
    for name, shape, mass, com in component_data:
        # FreeCAD gives MatrixOfInertia about the shape's own placement origin;
        # for solids modeled as simple primitives centered at their own CoM,
        # we approximate using their own MatrixOfInertia (about shape origin)
        # then apply the parallel axis shift to system_com.
        moi = shape.MatrixOfInertia  # FreeCAD Base.Matrix, mass-normalized per unit density
        # Convert FreeCAD's per-unit-density matrix to actual mass units
        local_tensor = np.array([
            [moi.A11, moi.A12, moi.A13],
            [moi.A21, moi.A22, moi.A23],
            [moi.A31, moi.A32, moi.A33],
        ]) * densities_g_mm3[name]

        d = com - system_com
        shift = mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        inertia += local_tensor + shift

    return total_mass, system_com, inertia


# ----------------------------------------------------------------------
# 5. CONSTRAINT CHECKS (subset of the paper's constraints 1-10)
# ----------------------------------------------------------------------

def check_constraints(doc, x, densities):
    total_mass, com, I = get_mass_properties(doc, densities)
    violations = []

    # (4) total mass
    if total_mass > TOTAL_MASS_LIMIT_G:
        violations.append(f"mass {total_mass:.2f}g > {TOTAL_MASS_LIMIT_G}g")

    # (1) center of mass near origin (tolerance in mm)
    if np.linalg.norm(com) > 1.0:
        violations.append(f"CoM offset {np.linalg.norm(com):.2f}mm > 1.0mm")

    # eigen-decompose inertia tensor to get principal moments, check axis
    eigvals, eigvecs = np.linalg.eigh(I)
    Ixx, Iyy, Izz = sorted(eigvals)  # ascending; paper wants rotation about MAX inertia axis
    I1, I2, I3 = eigvals[np.argsort(eigvals)[::-1]]  # descending: I1 >= I2 >= I3... adjust to your convention

    # (3) rotational stability ratio eta = I2 / I1 (using the two largest)
    largest_two = sorted(eigvals, reverse=True)[:2]
    if largest_two[0] > 0:
        eta = largest_two[1] / largest_two[0]
        if eta > ETA_LIMIT:
            violations.append(f"eta {eta:.3f} > {ETA_LIMIT}")

    # (6) motor arm length
    motor_xy = np.array([x[18], x[19]])
    arm = np.linalg.norm(motor_xy)
    if arm < MIN_MOTOR_ARM_MM:
        violations.append(f"motor arm {arm:.2f}mm < {MIN_MOTOR_ARM_MM}mm")

    # (9) bounding cylinder — check each object's bounding box
    for obj in doc.Objects:
        if not hasattr(obj, "Shape"):
            continue
        bb = obj.Shape.BoundBox
        r = max(
            np.hypot(bb.XMin, bb.YMin), np.hypot(bb.XMax, bb.YMax),
            np.hypot(bb.XMin, bb.YMax), np.hypot(bb.XMax, bb.YMin),
        )
        if r > BOUND_RADIUS_MM:
            violations.append(f"{obj.Name} exceeds radius bound ({r:.1f}mm)")
        if bb.ZMin < -BOUND_Z_MM or bb.ZMax > BOUND_Z_MM:
            violations.append(f"{obj.Name} exceeds z bound")

    # (10) non-intersection — pairwise common-volume check
    shapes = [(o.Name, o.Shape) for o in doc.Objects if hasattr(o, "Shape")]
    for i in range(len(shapes)):
        for j in range(i + 1, len(shapes)):
            n1, s1 = shapes[i]
            n2, s2 = shapes[j]
            common = s1.common(s2)
            if common.Volume > 1e-3:
                violations.append(f"{n1} intersects {n2}")

    return violations, total_mass, com, I


# ----------------------------------------------------------------------
# 6. OBJECTIVE FUNCTION (visibility) — STUB
#
# The full pipeline needs: (a) rendering N_phi orthographic silhouettes
# across one revolution, (b) averaging + gamma-correcting into a motion-
# blurred image, (c) compositing onto sample backgrounds, (d) scoring
# with an LPIPS network (pip install lpips; use AlexNet backbone).
#
# FreeCAD can export orthographic renders via its offscreen renderer
# (see FreeCADGui.ActiveDocument.ActiveView.saveImage with an orthographic
# camera), but this is slow inside an optimization inner loop. A common
# strategy: use a fast analytic proxy (e.g., total projected silhouette
# area, weighted by distance from the rotation axis) during optimization,
# then verify final candidates with true LPIPS rendering only at the end.
# ----------------------------------------------------------------------

def visibility_proxy(doc, x):
    """Cheap stand-in objective: penalize large projected area far from
    the rotation (Z) axis, since components far from the axis sweep a
    larger, more visible annulus. Replace with real LPIPS pipeline later."""
    score = 0.0
    for obj in doc.Objects:
        if not hasattr(obj, "Shape"):
            continue
        com = np.array(obj.Shape.CenterOfMass)
        r_xy = np.hypot(com[0], com[1])
        # crude proxy: bounding-box footprint area * radial distance
        bb = obj.Shape.BoundBox
        footprint = (bb.XLength * bb.YLength)
        score += footprint * r_xy
    return score


# ----------------------------------------------------------------------
# 7. OPTIMIZATION DRIVER
# ----------------------------------------------------------------------

def penalty_objective(x, doc, densities):
    update_layout(doc, x)
    violations, total_mass, com, I = check_constraints(doc, x, densities)
    penalty = 1000.0 * len(violations)
    return visibility_proxy(doc, x) + penalty


def run_optimization():
    doc = build_document()

    make_battery(doc, "Battery1")
    make_battery(doc, "Battery2")
    make_pcb(doc)
    make_motor(doc)
    cw1_obj, cw1_radius = make_counterweight(doc, "Counterweight1", mass_g=5.0)
    doc.recompute()

    densities = {
        "Battery1": BATTERY_MASS_G / (np.prod(BATTERY_DIMS_MM)),
        "Battery2": BATTERY_MASS_G / (np.prod(BATTERY_DIMS_MM)),
        "PCB": PCB_MASS_G / (np.prod(PCB_DIMS_MM)),
        "Motor": MOTOR_MASS_G / (np.pi * (MOTOR_DIAM_MM / 2) ** 2 * MOTOR_HEIGHT_MM),
        "Counterweight1": COUNTERWEIGHT_DENSITY_G_MM3,
    }

    # initial guess: rough symmetric-ish placement
    x0 = np.array([
        30, 0, 20,     0, 1, 0,     # battery1 pos + rot axis
        -30, 0, -20,   0, 1, 0,     # battery2 pos + rot axis
        0, 30, 0,      1, 0, 0,     # PCB pos + rot axis
        20, 20,                     # motor xy
        -25, -10,                   # counterweight1 xy
    ], dtype=float)

    result = minimize(
        penalty_objective,
        x0,
        args=(doc, densities),
        method="SLSQP",
        options={"maxiter": 200, "ftol": 1e-6},
    )

    print("Optimization finished:", result.success, result.message)
    update_layout(doc, result.x)
    violations, mass, com, I = check_constraints(doc, result.x, densities)
    print(f"Final mass: {mass:.2f} g, CoM: {com}, violations: {violations}")

    doc.recompute()
    doc.saveAs("/tmp/phantom_twist_optimized.FCStd")
    return doc, result


if __name__ == "__main__":
    run_optimization()
