"""
Phantom Twist style single-propeller UAV — analytical optimizer
================================================================================
v3 — FreeCAD-free.  All geometry computed analytically with numpy/scipy.

Runs standalone:
    python phantom_twist_optimizer_2.py
    python phantom_twist_optimizer_2.py --samples 20000 --refine 500 --seed 0
    python phantom_twist_optimizer_2.py --resume stage1_checkpoint.npz

Requires: numpy, scipy  (no FreeCAD)

Same constraint set and two-stage pipeline as v2 (phantom_twist_optimizer_1.py).
Boxes, cylinders, and spheres have closed-form mass properties, so no CAD kernel
is needed during optimization.  A separate script can reconstruct the FreeCAD
model from the saved design vector.
"""

import numpy as np
from scipy.optimize import minimize
from pathlib import Path
import time
import argparse

# Render-based visibility surrogate.  Safe to import at module level: it pulls
# phantom_twist_lpips only lazily, and that module imports parse_layout from
# here lazily in turn, so there is no cycle.
from phantom_twist_visibility import contrast_score

# ======================================================================
# 1. HARDWARE CONSTANTS
# ======================================================================

MOTOR_MASS_G    = 6.0
MOTOR_DIAM_MM   = 12.0
MOTOR_HEIGHT_MM = 15.0
PROP_RADIUS_MM  = 32.0

BATTERY_MASS_G  = 4.5
BATTERY_DIMS_MM = (20.0, 10.0, 4.0)

PCB_MASS_G      = 3.0
PCB_DIMS_MM     = (25.0, 20.0, 1.6)

STEEL_DENSITY_G_MM3 = 0.0079

TOTAL_MASS_LIMIT_G = 40.0
ETA_LIMIT          = 0.75
MIN_MOTOR_ARM_MM   = 15.0
BOUND_RADIUS_MM    = 70.0
BOUND_Z_MM         = 55.0
CM_RANGE_G_MM2     = (20.0, 60.0)
COM_TOL_MM         = 1.0
PRODUCT_TOL        = 0.02

RHO_AIR_G_MM3 = 1.225e-6
CD_SPH        = 0.47
C1_CUBOID     = 1.3

CLEARANCE_MM    = 2.0
ROD_DIAMETER_MM = 0.8

CORE_NAMES      = ["Battery1", "Battery2", "PCB", "Motor",
                    "Counterweight1", "Counterweight2"]
CORE_ONLY_NAMES = ["Battery1", "Battery2", "PCB", "Motor"]
N_CORE = 21
N_VARS = 29


# ======================================================================
# 2. ANALYTICAL GEOMETRY
# ======================================================================

def rotvec_to_matrix(rotvec_deg):
    """Rotation vector -> 3x3 matrix (Rodrigues).
    Direction = axis, magnitude = angle in degrees."""
    v = np.asarray(rotvec_deg, dtype=float)
    angle_deg = float(np.linalg.norm(v))
    if angle_deg < 1e-9:
        return np.eye(3)
    axis = v / angle_deg
    a = np.deg2rad(angle_deg)
    K = np.array([[0.0, -axis[2], axis[1]],
                  [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(a) * K + (1.0 - np.cos(a)) * (K @ K)


def box_centroid_inertia(l, w, h, m):
    return (m / 12.0) * np.diag([w**2 + h**2, l**2 + h**2, l**2 + w**2])


def cylinder_centroid_inertia(r, h, m):
    return m * np.diag([(3.0 * r**2 + h**2) / 12.0,
                        (3.0 * r**2 + h**2) / 12.0,
                        r**2 / 2.0])


def sphere_centroid_inertia(r, m):
    return (2.0 / 5.0) * m * r**2 * np.eye(3)


def box_aabb_half(l, w, h, R):
    """AABB half-extents of a centered box rotated by R."""
    return np.abs(R) @ np.array([l / 2.0, w / 2.0, h / 2.0])


def cylinder_aabb_half(r, h, R):
    """AABB half-extents of a centered Z-axis cylinder rotated by R."""
    ax = R[:, 2]
    return np.array([
        h / 2.0 * abs(ax[0]) + r * np.sqrt(max(1.0 - ax[0]**2, 0.0)),
        h / 2.0 * abs(ax[1]) + r * np.sqrt(max(1.0 - ax[1]**2, 0.0)),
        h / 2.0 * abs(ax[2]) + r * np.sqrt(max(1.0 - ax[2]**2, 0.0)),
    ])


def sphere_radius_for_mass(mass_g):
    vol = max(mass_g, 1e-6) / STEEL_DENSITY_G_MM3
    return (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)


def aabb_bsphere(aabb_half):
    """Bounding sphere of an axis-aligned box with the given half-extents.

    NOTE: for a ROTATED component this bounds the rotated AABB, which is
    strictly larger than the shape itself.  Prefer bounding_sphere() below for
    collision / clearance tests.  Kept for callers that genuinely want the AABB.
    """
    return float(np.linalg.norm(aabb_half))


def box_bsphere(dims):
    """Exact bounding sphere of a box: half the space diagonal.

    Rotation-invariant, unlike norm(box_aabb_half(l, w, h, R)).
    """
    l, w, h = dims
    return 0.5 * float(np.sqrt(l * l + w * w + h * h))


def cylinder_bsphere(radius, height):
    """Exact bounding sphere of a cylinder about its centroid."""
    return float(np.hypot(radius, height / 2.0))


def bounding_sphere(comp):
    """Exact bounding sphere radius of a parsed component.

    This is NOT aabb_bsphere(comp['aabb_half']).  That value bounds the
    component's rotated axis-aligned box and is exact only for an unrotated
    box; it inflates a sphere by sqrt(3) (+73%), a cylinder by ~18% and a
    rotated box by ~32% on average (up to +46%).  Using it for collision,
    wake and separation tests shrank the feasible region at every stage of the
    pipeline -- measured over 200 samples at seed 7, correcting it doubled the
    stage-1 yield (2 -> 4) and cut false rejections at validate() from 23 to 1,
    at identical cost.  See docs/summary6.md.

    Still a conservative proxy for exact intersection (a sphere circumscribing
    the part), and still smooth -- it is a strictly tighter bound, not a
    weaker one.
    """
    shape = comp['shape']
    if shape == 'sphere':
        return float(comp['dims'][0])
    if shape == 'cylinder':
        return cylinder_bsphere(comp['dims'][0], comp['dims'][1])
    return box_bsphere(comp['dims'])


# ======================================================================
# 3. LAYOUT PARSING
#
#   Design vector (29 variables) — same layout as v2:
#     0: 3  Battery1 position       3: 6  Battery1 rotation vector
#     6: 9  Battery2 position       9:12  Battery2 rotation vector
#    12:15  PCB position           15:18  PCB rotation vector
#    18:21  Motor position (no rotation — thrust along -Z)
#    21:24  Counterweight1 pos     24     Counterweight1 mass (g)
#    25:28  Counterweight2 pos     28     Counterweight2 mass (g)
# ======================================================================

def parse_layout(x):
    """Parse 29-element design vector into component property dicts."""
    x = np.asarray(x, dtype=float)
    comps = []
    R_id = np.eye(3)

    # Battery1
    pos, R = x[0:3].copy(), rotvec_to_matrix(x[3:6])
    l, w, h = BATTERY_DIMS_MM
    I_bat = box_centroid_inertia(l, w, h, BATTERY_MASS_G)
    comps.append({'name': 'Battery1', 'pos': pos, 'R': R,
                  'mass': BATTERY_MASS_G, 'I_cen': R @ I_bat @ R.T,
                  'aabb_half': box_aabb_half(l, w, h, R),
                  'shape': 'box', 'dims': BATTERY_DIMS_MM})

    # Battery2
    pos, R = x[6:9].copy(), rotvec_to_matrix(x[9:12])
    comps.append({'name': 'Battery2', 'pos': pos, 'R': R,
                  'mass': BATTERY_MASS_G, 'I_cen': R @ I_bat @ R.T,
                  'aabb_half': box_aabb_half(l, w, h, R),
                  'shape': 'box', 'dims': BATTERY_DIMS_MM})

    # PCB
    pos, R = x[12:15].copy(), rotvec_to_matrix(x[15:18])
    l, w, h = PCB_DIMS_MM
    I_pcb = box_centroid_inertia(l, w, h, PCB_MASS_G)
    comps.append({'name': 'PCB', 'pos': pos, 'R': R,
                  'mass': PCB_MASS_G, 'I_cen': R @ I_pcb @ R.T,
                  'aabb_half': box_aabb_half(l, w, h, R),
                  'shape': 'box', 'dims': PCB_DIMS_MM})

    # Motor — orientation fixed, no rotation variable
    pos = x[18:21].copy()
    r_m, h_m = MOTOR_DIAM_MM / 2.0, MOTOR_HEIGHT_MM
    I_mot = cylinder_centroid_inertia(r_m, h_m, MOTOR_MASS_G)
    comps.append({'name': 'Motor', 'pos': pos, 'R': R_id,
                  'mass': MOTOR_MASS_G, 'I_cen': I_mot,
                  'aabb_half': np.array([r_m, r_m, h_m / 2.0]),
                  'shape': 'cylinder', 'dims': (r_m, h_m)})

    # Counterweight1
    pos = x[21:24].copy()
    m = max(float(x[24]), 0.0)
    rad = sphere_radius_for_mass(m) if m > 1e-9 else 0.0
    comps.append({'name': 'Counterweight1', 'pos': pos, 'R': R_id,
                  'mass': m, 'I_cen': sphere_centroid_inertia(rad, m),
                  'aabb_half': np.full(3, rad),
                  'shape': 'sphere', 'dims': (rad,)})

    # Counterweight2
    pos = x[25:28].copy()
    m = max(float(x[28]), 0.0)
    rad = sphere_radius_for_mass(m) if m > 1e-9 else 0.0
    comps.append({'name': 'Counterweight2', 'pos': pos, 'R': R_id,
                  'mass': m, 'I_cen': sphere_centroid_inertia(rad, m),
                  'aabb_half': np.full(3, rad),
                  'shape': 'sphere', 'dims': (rad,)})

    return comps


def comp_by_name(comps, name):
    for c in comps:
        if c['name'] == name:
            return c
    return None


# ======================================================================
# 4. MASS / INERTIA
# ======================================================================

def compute_system_properties(comps):
    """Total mass, system CoM, and inertia tensor about system CoM."""
    total_mass = 0.0
    weighted = np.zeros(3)
    for c in comps:
        if c['mass'] <= 0:
            continue
        total_mass += c['mass']
        weighted += c['mass'] * c['pos']
    if total_mass <= 0:
        return 0.0, np.zeros(3), np.zeros((3, 3))

    com = weighted / total_mass
    I = np.zeros((3, 3))
    for c in comps:
        if c['mass'] <= 0:
            continue
        d = c['pos'] - com
        I += c['I_cen'] + c['mass'] * (d @ d * np.eye(3) - np.outer(d, d))
    return total_mass, com, I


def analytical_system_properties(core_parts, cw_positions, cw_masses):
    """System properties from pre-computed core data + counterweight params.
    Pure numpy — used inside the counterweight sub-solver."""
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
# 5. AERODYNAMICS — drag torque coefficient CM
# ======================================================================

def drag_torque_coefficient(comps):
    CM = 0.0
    omega_hat = np.array([0.0, 0.0, 1.0])

    def radial(c):
        r_xy = np.array([c[0], c[1], 0.0])
        return r_xy, float(np.linalg.norm(r_xy))

    motor = comp_by_name(comps, 'Motor')
    _, r = radial(motor['pos'])
    CM += 0.5 * CD_SPH * RHO_AIR_G_MM3 * (MOTOR_DIAM_MM * MOTOR_HEIGHT_MM) * r ** 3

    for name in ('Counterweight1', 'Counterweight2'):
        cw = comp_by_name(comps, name)
        if cw['mass'] <= 0:
            continue
        rad = cw['dims'][0]
        _, r = radial(cw['pos'])
        CM += 0.5 * CD_SPH * RHO_AIR_G_MM3 * (np.pi * rad ** 2) * r ** 3

    for name, dims in (('Battery1', BATTERY_DIMS_MM),
                       ('Battery2', BATTERY_DIMS_MM),
                       ('PCB', PCB_DIMS_MM)):
        c = comp_by_name(comps, name)
        r_vec, r = radial(c['pos'])
        if r < 1e-6:
            continue
        r_hat = r_vec / r
        v_hat = np.cross(omega_hat, r_hat)
        R = c['R']
        l, w, h = dims
        for n_local, area in ((np.array([1.0, 0.0, 0.0]), w * h),
                              (np.array([0.0, 1.0, 0.0]), l * h),
                              (np.array([0.0, 0.0, 1.0]), l * w)):
            n_world = R @ n_local
            CM += 0.5 * RHO_AIR_G_MM3 * C1_CUBOID * area \
                  * float(np.dot(n_world, v_hat)) ** 2 * r ** 3

    return CM


# ======================================================================
# 6. GEOMETRIC CONSTRAINTS
# ======================================================================

def separation_margins(comps):
    data = [(c['pos'], bounding_sphere(c)) for c in comps]
    out = []
    for i in range(len(data)):
        for j in range(i + 1, len(data)):
            c1, r1 = data[i]
            c2, r2 = data[j]
            out.append(float(np.linalg.norm(c1 - c2)) - (r1 + r2 + CLEARANCE_MM))
    return np.array(out)


def wake_margins(comps):
    motor = comp_by_name(comps, 'Motor')
    mc = motor['pos']
    out = []
    for c in comps:
        if c['name'] == 'Motor':
            continue
        rad = bounding_sphere(c)
        if c['pos'][2] > mc[2] + MOTOR_HEIGHT_MM / 2.0:
            out.append(BOUND_RADIUS_MM)
            continue
        rdist = float(np.hypot(c['pos'][0] - mc[0], c['pos'][1] - mc[1]))
        out.append(rdist - (PROP_RADIUS_MM + rad))
    return np.array(out)


def envelope_margins(comps):
    out = []
    for c in comps:
        ah = c['aabb_half']
        p = c['pos']
        if c['shape'] == 'sphere':
            # A sphere's max radial extent is hypot(x, y) + r exactly.  The
            # AABB-corner formula below would use hypot(|x|+r, |y|+r), which
            # overstates it by up to r*(sqrt(2)-1) ~ 2.3 mm for a 5.5 mm
            # counterweight and needlessly shrinks the usable envelope.
            r = np.hypot(p[0], p[1]) + float(c['dims'][0])
        else:
            r = max(np.hypot(p[0] - ah[0], p[1] - ah[1]),
                    np.hypot(p[0] + ah[0], p[1] + ah[1]),
                    np.hypot(p[0] - ah[0], p[1] + ah[1]),
                    np.hypot(p[0] + ah[0], p[1] - ah[1]))
        out.extend([BOUND_RADIUS_MM - r,
                    BOUND_Z_MM - (p[2] + ah[2]),
                    (p[2] - ah[2]) + BOUND_Z_MM])
    return np.array(out)


# ======================================================================
# 7. OBJECTIVE
# ======================================================================

def visibility_proxy(comps):
    score = 0.0
    for c in comps:
        r_xy = float(np.hypot(c['pos'][0], c['pos'][1]))
        x_len = 2.0 * c['aabb_half'][0]
        z_len = 2.0 * c['aabb_half'][2]
        score += (x_len * z_len) * (1.0 + r_xy / BOUND_RADIUS_MM)
    return score


# ======================================================================
# 8. VALIDATION
# ======================================================================

# SLSQP converges ONTO active constraints, so a design that sits exactly on a
# limit is feasible, not a violation.  Without this, solve_counterweights -- which
# drives eta and the mass budget to their boundaries by construction -- produces
# designs that validate() then rejects.  Measured over 250 samples: 11 of the 26
# reaching validate() were rejected purely on solver-scale margins, i.e. the
# feasible pool was ~10x smaller than it should be.  See docs/summary5.md.
SOLVER_REL = 1e-5

# The largest amount the true maximum eigenvalue can exceed Izz while the
# product-of-inertia budget is still satisfied.  Perturbation of a near-diagonal
# tensor: shift ~ Ixz^2/(Izz-Ixx) + Iyz^2/(Izz-Iyy); with both products at
# PRODUCT_TOL*Izz and (1 - Ixx/Izz) >= 1 - ETA_LIMIT, that bounds the relative
# shift by 2*PRODUCT_TOL^2/(1-ETA_LIMIT).  Testing the axis more strictly than
# this contradicts the constraint set: designs legally using their product
# budget would be rejected as "Z is not the maximum-inertia axis".
AXIS_TOL = 2.0 * PRODUCT_TOL ** 2 / (1.0 - ETA_LIMIT)


def validate(comps):
    total_mass, com, I = compute_system_properties(comps)
    v = []

    if total_mass > TOTAL_MASS_LIMIT_G * (1 + SOLVER_REL):
        v.append(f"(4) mass {total_mass:.2f} g > {TOTAL_MASS_LIMIT_G} g")
    if np.linalg.norm(com) > COM_TOL_MM * (1 + SOLVER_REL):
        v.append(f"(1) CoM offset {np.linalg.norm(com):.2f} mm > {COM_TOL_MM} mm")

    Izz = I[2, 2]
    if Izz > 0:
        if abs(I[0, 2]) > PRODUCT_TOL * Izz * (1 + SOLVER_REL):
            v.append(f"(2) Ixz/Izz = {I[0,2]/Izz:.4f} exceeds {PRODUCT_TOL}")
        if abs(I[1, 2]) > PRODUCT_TOL * Izz * (1 + SOLVER_REL):
            v.append(f"(2) Iyz/Izz = {I[1,2]/Izz:.4f} exceeds {PRODUCT_TOL}")

    eig = np.linalg.eigvalsh(I)
    if eig.max() > 0:
        if abs(Izz - eig.max()) > AXIS_TOL * eig.max():
            v.append("(2/3) Z is not the maximum-inertia axis")
        two = sorted(eig, reverse=True)[:2]
        eta = two[1] / two[0]
        if eta > ETA_LIMIT * (1 + SOLVER_REL):
            v.append(f"(3) eta {eta:.5f} > {ETA_LIMIT}")

    motor = comp_by_name(comps, 'Motor')
    arm = float(np.hypot(motor['pos'][0], motor['pos'][1]))
    if arm < MIN_MOTOR_ARM_MM:
        v.append(f"(6) motor arm {arm:.2f} mm < {MIN_MOTOR_ARM_MM} mm")

    CM = drag_torque_coefficient(comps)
    if not (CM_RANGE_G_MM2[0] <= CM <= CM_RANGE_G_MM2[1]):
        v.append(f"(7*) CM {CM:.2f} outside {CM_RANGE_G_MM2} g*mm^2")

    for m in envelope_margins(comps):
        if m < 0:
            v.append(f"(9) component outside envelope by {-m:.2f} mm")
            break
    for m in wake_margins(comps):
        if m < 0:
            v.append(f"(8) component intrudes into prop wake by {-m:.2f} mm")
            break

    # Bounding-sphere collision check (conservative replacement for
    # FreeCAD's exact boolean intersection)
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            c1, c2 = comps[i], comps[j]
            r1 = bounding_sphere(c1)
            r2 = bounding_sphere(c2)
            if np.linalg.norm(c1['pos'] - c2['pos']) < r1 + r2:
                v.append(f"(10) {c1['name']} / {c2['name']} bounding spheres overlap")

    return v, total_mass, com, I, CM


# ======================================================================
# 9. SOLVER MODEL
# ======================================================================

class AnalyticalModel:
    def __init__(self):
        self._key = None
        self._comps = None

    def sync(self, x):
        key = tuple(np.round(np.asarray(x, dtype=float), 9))
        if key != self._key:
            self._comps = parse_layout(x)
            self._key = key

    @property
    def comps(self):
        return self._comps


def make_problem(model):
    def f_obj(x):
        model.sync(x)
        return visibility_proxy(model.comps)

    def c_mass(x):
        model.sync(x)
        m, _, _ = compute_system_properties(model.comps)
        return TOTAL_MASS_LIMIT_G - m

    def c_com(x):
        model.sync(x)
        _, com, _ = compute_system_properties(model.comps)
        return COM_TOL_MM - np.linalg.norm(com)

    def c_products(x):
        model.sync(x)
        _, _, I = compute_system_properties(model.comps)
        Izz = max(I[2, 2], 1e-9)
        return np.array([PRODUCT_TOL - abs(I[0, 2]) / Izz,
                         PRODUCT_TOL - abs(I[1, 2]) / Izz])

    def c_eta(x):
        model.sync(x)
        _, _, I = compute_system_properties(model.comps)
        Izz = max(I[2, 2], 1e-9)
        rxx, ryy, rxy = I[0, 0] / Izz, I[1, 1] / Izz, I[0, 1] / Izz
        eta = ETA_LIMIT
        return np.array([
            (rxx - eta) * (ryy - eta) - rxy ** 2,
            2 * eta - rxx - ryy
        ])

    def c_arm(x):
        model.sync(x)
        motor = comp_by_name(model.comps, 'Motor')
        return float(np.hypot(motor['pos'][0], motor['pos'][1])) - MIN_MOTOR_ARM_MM

    def c_cm_lo(x):
        model.sync(x)
        return drag_torque_coefficient(model.comps) - CM_RANGE_G_MM2[0]

    def c_cm_hi(x):
        model.sync(x)
        return CM_RANGE_G_MM2[1] - drag_torque_coefficient(model.comps)

    def c_sep(x):
        model.sync(x)
        return separation_margins(model.comps)

    def c_wake(x):
        model.sync(x)
        return wake_margins(model.comps)

    def c_env(x):
        model.sync(x)
        return envelope_margins(model.comps)

    cons = [{"type": "ineq", "fun": fn} for fn in
            (c_mass, c_com, c_products, c_eta, c_arm,
             c_cm_lo, c_cm_hi, c_sep, c_wake, c_env)]
    return f_obj, cons


def default_bounds():
    b = []
    for _ in range(3):
        b += [(-BOUND_RADIUS_MM, BOUND_RADIUS_MM)] * 2 + [(-BOUND_Z_MM, BOUND_Z_MM)]
        b += [(-180.0, 180.0)] * 3
    b += [(-BOUND_RADIUS_MM, BOUND_RADIUS_MM)] * 2 + [(-BOUND_Z_MM, BOUND_Z_MM)]
    for _ in range(2):
        b += [(-BOUND_RADIUS_MM, BOUND_RADIUS_MM)] * 2 + [(-BOUND_Z_MM, BOUND_Z_MM)]
        b += [(0.0, 12.0)]
    assert len(b) == N_VARS
    return b


def random_start(rng):
    x = np.zeros(N_VARS)
    angles = rng.permutation(np.array([0.0, 72.0, 144.0, 216.0, 288.0])) \
             + rng.uniform(-25, 25, 5)
    radii = rng.uniform(22.0, 55.0, 6)
    heights = rng.uniform(-38.0, 38.0, 6)

    def place(i, k):
        a = np.deg2rad(angles[k % len(angles)])
        return np.array([radii[i] * np.cos(a), radii[i] * np.sin(a), heights[i]])

    x[0:3]   = place(0, 0);  x[3:6]   = rng.uniform(-90, 90, 3)
    x[6:9]   = place(1, 1);  x[9:12]  = rng.uniform(-90, 90, 3)
    x[12:15] = place(2, 2);  x[15:18] = rng.uniform(-90, 90, 3)
    x[18:21] = place(3, 3)
    x[21:24] = place(4, 4);  x[24]    = rng.uniform(1.0, 6.0)
    x[25:28] = place(5, 0) * np.array([-1.0, -1.0, 1.0])
    x[28]    = rng.uniform(1.0, 6.0)
    return x


# ======================================================================
# 10. STAGE 1 — FEASIBILITY FILTERING
# ======================================================================

def sample_core_layout(rng):
    x = np.zeros(N_CORE)
    base_offset = rng.uniform(0, 360)
    angles = np.array([0.0, 90.0, 180.0, 270.0]) + base_offset \
             + rng.uniform(-35, 35, 4)
    radii = rng.uniform(18, 58, 4)
    heights = rng.uniform(-40, 40, 4)
    radii[3] = max(radii[3], MIN_MOTOR_ARM_MM + 2)

    for i in range(3):
        a = np.deg2rad(angles[i])
        x[6 * i:6 * i + 3] = [radii[i] * np.cos(a),
                               radii[i] * np.sin(a), heights[i]]
        x[6 * i + 3:6 * i + 6] = rng.uniform(-120, 120, 3)

    a = np.deg2rad(angles[3])
    x[18:21] = [radii[3] * np.cos(a), radii[3] * np.sin(a), heights[3]]
    return x


def quick_reject_core(x_core):
    """Geometric filter on core-only layout. Returns True -> reject."""
    x = np.asarray(x_core, dtype=float)
    mc = x[18:21]

    if np.hypot(mc[0], mc[1]) < MIN_MOTOR_ARM_MM:
        return True

    # Each entry is (name, pos, aabb_half, bounding_sphere).  The AABB is for
    # the envelope test (an axis-aligned extent question); the bounding sphere
    # is for collision and wake and must be the shape's own, not the AABB's.
    parts = []
    R = rotvec_to_matrix(x[3:6])
    l, w, h = BATTERY_DIMS_MM
    parts.append(('Battery1', x[0:3], box_aabb_half(l, w, h, R),
                  box_bsphere(BATTERY_DIMS_MM)))

    R = rotvec_to_matrix(x[9:12])
    parts.append(('Battery2', x[6:9], box_aabb_half(l, w, h, R),
                  box_bsphere(BATTERY_DIMS_MM)))

    R = rotvec_to_matrix(x[15:18])
    l, w, h = PCB_DIMS_MM
    parts.append(('PCB', x[12:15], box_aabb_half(l, w, h, R),
                  box_bsphere(PCB_DIMS_MM)))

    r_m, h_m = MOTOR_DIAM_MM / 2.0, MOTOR_HEIGHT_MM
    parts.append(('Motor', mc, np.array([r_m, r_m, h_m / 2.0]),
                  cylinder_bsphere(r_m, h_m)))

    for _, pos, ah, _bs in parts:
        r = max(np.hypot(pos[0] - ah[0], pos[1] - ah[1]),
                np.hypot(pos[0] + ah[0], pos[1] + ah[1]),
                np.hypot(pos[0] - ah[0], pos[1] + ah[1]),
                np.hypot(pos[0] + ah[0], pos[1] - ah[1]))
        if r > BOUND_RADIUS_MM:
            return True
        if pos[2] - ah[2] < -BOUND_Z_MM or pos[2] + ah[2] > BOUND_Z_MM:
            return True

    bdata = [(p.copy(), bs) for _, p, _ah, bs in parts]
    for i in range(len(bdata)):
        for j in range(i + 1, len(bdata)):
            c1, r1 = bdata[i]
            c2, r2 = bdata[j]
            if np.linalg.norm(c1 - c2) < r1 + r2:
                return True

    for name, pos, ah, r_bs in parts:
        if name == 'Motor':
            continue
        if pos[2] <= mc[2] + MOTOR_HEIGHT_MM / 2.0:
            if np.hypot(pos[0] - mc[0], pos[1] - mc[1]) < PROP_RADIUS_MM + r_bs:
                return True

    return False


def extract_core_data(x_core):
    """Compute (core_parts, core_bounds) from a 21-element core layout."""
    x = np.asarray(x_core, dtype=float)
    core_parts = []
    core_bounds = []

    for dims, mass, pi, ri in ((BATTERY_DIMS_MM, BATTERY_MASS_G, 0, 3),
                                (BATTERY_DIMS_MM, BATTERY_MASS_G, 6, 9),
                                (PCB_DIMS_MM, PCB_MASS_G, 12, 15)):
        pos = x[pi:pi + 3].copy()
        R = rotvec_to_matrix(x[ri:ri + 3])
        l, w, h = dims
        I_world = R @ box_centroid_inertia(l, w, h, mass) @ R.T
        core_parts.append((mass, pos, I_world))
        core_bounds.append((pos, box_bsphere(dims)))

    pos = x[18:21].copy()
    r_m, h_m = MOTOR_DIAM_MM / 2.0, MOTOR_HEIGHT_MM
    I_mot = cylinder_centroid_inertia(r_m, h_m, MOTOR_MASS_G)
    core_parts.append((MOTOR_MASS_G, pos, I_mot))
    core_bounds.append((pos, cylinder_bsphere(r_m, h_m)))

    return core_parts, core_bounds


def solve_counterweights(core_parts, core_bounds, n_cw=2, n_starts=8,
                         rng=None):
    """Minimum-mass counterweights satisfying constraints 1-5, 9, 10.
    Returns (total_cw_mass, positions[n_cw,3], masses[n_cw]) or None."""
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

        # Acceptance gate must match validate().  It used to admit CoM at 2x
        # tolerance, mass at +0.1 g and products at 3x, and never checked eta
        # at all -- so validate() then rejected what this returned.  Worse:
        # the objective is MINIMUM MASS and an under-balanced design is a
        # lighter one, so a loose gate does not merely admit invalid
        # candidates, it systematically PREFERS them over valid heavier ones
        # found by other starts.  See docs/summary6.md.
        if np.linalg.norm(com) > COM_TOL_MM * (1 + SOLVER_REL):
            continue
        if total_m > TOTAL_MASS_LIMIT_G * (1 + SOLVER_REL):
            continue
        Izz = I[2, 2]
        if Izz > 0:
            if abs(I[0, 2]) > PRODUCT_TOL * Izz * (1 + SOLVER_REL):
                continue
            if abs(I[1, 2]) > PRODUCT_TOL * Izz * (1 + SOLVER_REL):
                continue
            eig = np.linalg.eigvalsh(I)
            if eig.max() > 0:
                if abs(Izz - eig.max()) > AXIS_TOL * eig.max():
                    continue
                two = sorted(eig, reverse=True)[:2]
                if two[1] / two[0] > ETA_LIMIT * (1 + SOLVER_REL):
                    continue
        # SLSQP can return an iterate that misses its own inequalities.
        if float(np.min(ineq_envelope(res.x))) < 0.0:
            continue
        if float(np.min(ineq_sep(res.x))) < 0.0:
            continue
        if float(np.min(ineq_wake(res.x))) < 0.0:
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


def stage1_filter(n_samples=20000, seed=0, verbose=True,
                  checkpoint_path=None, checkpoint_interval=500):
    # 500, not 2000: a sample costs ~1.9 s (dominated by solve_counterweights
    # with n_starts=6), so 2000 samples is over an hour of work to lose on an
    # interrupted run.  500 is ~16 min.
    rng = np.random.default_rng(seed)
    feasible = []
    n_rej, n_cwf, n_valf = 0, 0, 0
    t_start = time.perf_counter()

    for k in range(n_samples):
        if verbose and (k + 1) % 500 == 0:
            el = time.perf_counter() - t_start
            eta = el / (k + 1) * (n_samples - k - 1)
            print(f"  [{k+1:6d}/{n_samples}]  feasible={len(feasible)}  "
                  f"rej={n_rej}  cwfail={n_cwf}  valfail={n_valf}  "
                  f"| {el/60:.0f} min elapsed, ETA {eta/60:.0f} min", flush=True)

        if checkpoint_path and (k + 1) % checkpoint_interval == 0 and feasible:
            save_feasible(checkpoint_path, feasible)

        x_core = sample_core_layout(rng)

        if quick_reject_core(x_core):
            n_rej += 1
            continue

        core_parts, core_bounds = extract_core_data(x_core)

        result = solve_counterweights(core_parts, core_bounds, n_cw=2,
                                      n_starts=6, rng=rng)
        if result is None:
            n_cwf += 1
            continue

        _, cw_pos, cw_mas = result
        x_full = assemble_design_vector(x_core, cw_pos, cw_mas)

        comps = parse_layout(x_full)
        viols, total_mass, com, I, CM = validate(comps)

        if viols:
            n_valf += 1
            continue

        # Ranking uses the render-based contrast surrogate, NOT visibility_proxy.
        # Measured over the 22 designs in stage1_checkpoint.npz, the geometric
        # proxy is anti-correlated with the LPIPS metric this design is judged
        # by (Spearman -0.362); contrast_score scores +0.912.  See
        # docs/summary5.md section 2.  Costs ~0.073 s/design.
        # NOTE: stored 'scores' are now contrast values (~0.05), not proxy
        # values (~2000).  Anything reading a checkpoint must not assume scale.
        score = contrast_score(comps)
        feasible.append((score, x_full.copy(), total_mass, CM))

    if verbose:
        print(f"\n  Stage 1 done: {len(feasible)} feasible / {n_samples} sampled")
        print(f"    quick-rejected: {n_rej}")
        print(f"    cw-solver failed: {n_cwf}")
        print(f"    full-validate failed: {n_valf}")

    if checkpoint_path and feasible:
        save_feasible(checkpoint_path, feasible)

    feasible.sort(key=lambda t: t[0])
    return feasible


# ======================================================================
# 11. STAGE 2 — GRADIENT REFINEMENT
# ======================================================================

def stage2_refine(feasible, n_best=500, verbose=True):
    candidates = feasible[:n_best]
    if not candidates:
        return []

    model = AnalyticalModel()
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
        viols, *_ = validate(model.comps)

        if viols:
            results.append((score0, x0.copy()))
        else:
            results.append((res.fun, res.x.copy()))

    results.sort(key=lambda t: t[0])
    return results


# ======================================================================
# 12. CHECKPOINTING
# ======================================================================

def save_feasible(path, feasible):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path,
             scores=np.array([f[0] for f in feasible]),
             vectors=np.array([f[1] for f in feasible]),
             masses=np.array([f[2] for f in feasible]),
             cms=np.array([f[3] for f in feasible]))


def load_feasible(path):
    data = np.load(path)
    feasible = []
    for i in range(len(data['scores'])):
        feasible.append((float(data['scores'][i]),
                         data['vectors'][i].copy(),
                         float(data['masses'][i]),
                         float(data['cms'][i])))
    feasible.sort(key=lambda t: t[0])
    return feasible


# ======================================================================
# 13. ROD CONNECTIONS (analytical — for reporting)
# ======================================================================

def _segment_axis_distance(p, q):
    a, b = np.array([p[0], p[1]]), np.array([q[0], q[1]])
    ab = b - a
    L2 = float(ab @ ab)
    t = 0.0 if L2 < 1e-12 else float(np.clip(-(a @ ab) / L2, 0.0, 1.0))
    return float(np.linalg.norm(a + t * ab))


def compute_rod_connections(comps, min_axis_clearance_mm=8.0, verbose=True):
    pts = {c['name']: c['pos'] for c in comps}
    names = list(pts.keys())

    edges = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            p, q = pts[names[i]], pts[names[j]]
            if _segment_axis_distance(p, q) < min_axis_clearance_mm:
                continue
            edges.append((float(np.linalg.norm(p - q)), names[i], names[j]))
    edges.sort()

    connected, chosen = set(), []
    for L, a, b in edges:
        if a not in connected or b not in connected:
            chosen.append((a, b))
            connected.update([a, b])
    for L, a, b in edges[:len(names)]:
        if (a, b) not in chosen:
            chosen.append((a, b))

    skipped = len(names) * (len(names) - 1) // 2 - len(edges)
    if verbose:
        print(f"[rods] {len(chosen)} rods;  {skipped} candidates rejected "
              f"(within {min_axis_clearance_mm} mm of spin axis)")
    return chosen


# ======================================================================
# 14. PIPELINE DRIVER
# ======================================================================

def run_pipeline(n_samples=20000, n_refine=500, seed=0,
                 checkpoint_path=None, resume_from=None,
                 save_path="best_design.npz", verbose=True):
    if verbose:
        print("=" * 60)
        print("  PHANTOM TWIST — ANALYTICAL TWO-STAGE PIPELINE")
        print("=" * 60)
        t0 = time.perf_counter()

    # --- stage 1 ---
    if resume_from and Path(resume_from).exists():
        feasible = load_feasible(resume_from)
        if verbose:
            print(f"\nResumed {len(feasible)} feasible designs from {resume_from}")
    else:
        if verbose:
            print(f"\n--- Stage 1: feasibility filtering "
                  f"({n_samples} samples) ---")
        cp = checkpoint_path or (
            save_path and str(Path(save_path).with_name("stage1_checkpoint.npz")))
        feasible = stage1_filter(n_samples, seed, verbose, cp)

    if not feasible:
        print("\nNo feasible designs found.  Try increasing n_samples or "
              "relaxing CLEARANCE_MM / PRODUCT_TOL.")
        return None, {}

    if verbose:
        print(f"\n  Top 5 by contrast surrogate (lower = less visible):")
        for i, (sc, xf, mt, cm) in enumerate(feasible[:5]):
            print(f"    {i}: vis={sc:.1f}  mass={mt:.2f}g  CM={cm:.2f}")

    # --- stage 2 ---
    n_ref = min(n_refine, len(feasible))
    if verbose:
        print(f"\n--- Stage 2: gradient refinement (top {n_ref}) ---")
    results = stage2_refine(feasible, n_ref, verbose)

    if not results:
        print("\nStage 2 produced no results — returning best from stage 1.")
        results = [(feasible[0][0], feasible[0][1])]

    score, xbest = results[0]

    # --- report ---
    comps = parse_layout(xbest)
    viols, mass, com, I, CM = validate(comps)
    eig = np.linalg.eigvalsh(I)
    two = sorted(eig, reverse=True)[:2]

    info = {
        'score': score, 'mass': mass, 'com': com.copy(),
        'I': I.copy(), 'CM': CM, 'eta': two[1] / two[0],
        'violations': viols,
    }

    if verbose:
        dt = time.perf_counter() - t0
        print(f"\n{'=' * 60}")
        print(f"  BEST DESIGN  ({dt:.1f}s elapsed)")
        print(f"{'=' * 60}")
        print(f"  visibility proxy : {score:.1f}")
        print(f"  total mass       : {mass:.2f} g  (limit {TOTAL_MASS_LIMIT_G})")
        print(f"  CoM offset       : {np.linalg.norm(com):.3f} mm")
        print(f"  eta = I2/I1      : {two[1]/two[0]:.3f}  (limit {ETA_LIMIT})")
        print(f"  Ixz/Izz, Iyz/Izz : {I[0,2]/I[2,2]:+.4f}, {I[1,2]/I[2,2]:+.4f}")
        print(f"  drag coeff CM    : {CM:.2f} g*mm^2  (range {CM_RANGE_G_MM2})")
        print(f"  counterweights   : {xbest[24]:.2f} g, {xbest[28]:.2f} g")
        print(f"  exact checks     : {'PASSED' if not viols else viols}")

    rods = compute_rod_connections(comps, verbose=verbose)
    info['rods'] = rods

    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(p, x=xbest, score=score)
        if verbose:
            print(f"\nDesign vector saved: {p}")

    return xbest, info


# ======================================================================
# 15. LEGACY SINGLE-STAGE DRIVER
# ======================================================================

def run_optimization(n_starts=12, seed=0, save_path="best_design.npz"):
    model = AnalyticalModel()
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
        viols, mass, com, I, CM = validate(model.comps)
        tag = "FEASIBLE" if not viols else f"{len(viols)} violation(s)"
        print(f"  start {k:2d}: obj={res.fun:10.1f}  mass={mass:5.2f}g  "
              f"CM={CM:6.2f}  {tag}")

        if not viols and (best is None or res.fun < best[0]):
            best = (res.fun, res.x.copy())

    if best is None:
        print("\nNo fully feasible design found.")
        return None, {}

    score, xbest = best
    comps = parse_layout(xbest)
    viols, mass, com, I, CM = validate(comps)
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

    rods = compute_rod_connections(comps)

    if save_path:
        np.savez(save_path, x=xbest, score=score)
        print(f"\nSaved: {save_path}")

    return xbest, {'score': score, 'mass': mass, 'com': com, 'I': I,
                   'CM': CM, 'eta': two[1] / two[0], 'violations': viols,
                   'rods': rods}


# ======================================================================
# 16. CLI
# ======================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phantom Twist UAV layout optimizer (FreeCAD-free)")
    parser.add_argument("--samples", type=int, default=20000,
                        help="Stage 1 sample count (default: 20000)")
    parser.add_argument("--refine", type=int, default=500,
                        help="Stage 2 refinement count (default: 500)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed (default: 0)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume stage 2 from a saved .npz checkpoint")
    parser.add_argument("--save", type=str, default="best_design.npz",
                        help="Output path for best design vector")
    parser.add_argument("--legacy", action="store_true",
                        help="Use legacy single-stage optimizer")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress progress output")
    args = parser.parse_args()

    if args.legacy:
        run_optimization(n_starts=12, seed=args.seed, save_path=args.save)
    else:
        run_pipeline(n_samples=args.samples, n_refine=args.refine,
                     seed=args.seed, resume_from=args.resume,
                     save_path=args.save, verbose=not args.quiet)
