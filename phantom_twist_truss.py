"""
Phantom Twist — structural truss resolution
================================================================================
Turns the centroid graph from `compute_rod_connections` into a fabricable rod
truss with real surface attachment points, and adds the launch interface.

Two things the optimizer does not model:

  1. Attachment points.  `compute_rod_connections` returns centroid-to-centroid
     pairs.  A rod cannot terminate inside a part, so each end is walked out to
     where the rod line exits the component surface (box slab / cylinder /
     sphere, in the component's own rotated frame).

  2. The launch interface.  The paper positions it directly above the centre of
     mass, and — after their first prototypes showed a hard high-contrast
     artifact in long-exposure photos — requires it to be a DISTRIBUTED truss
     with no member near the spin axis, since anything crossing the axis does
     not blur.  Modelled here as an N-node ring, phase-optimised so its
     down-rods are short and every member clears the axis.

Rod mass and drag are ignored, per the paper (validated: negligible).
Geometry only.

    python phantom_twist_truss.py --design stage1_checkpoint.npz --index 20
    python phantom_twist_truss.py --json truss.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from phantom_twist_optimizer_2 import (
    parse_layout,
    compute_rod_connections,
    extract_core_data,
    assemble_design_vector,
    solve_counterweights,
    analytical_system_properties,
    drag_torque_coefficient,
    _segment_axis_distance,
    aabb_bsphere,
    BOUND_RADIUS_MM,
    BOUND_Z_MM,
    ROD_DIAMETER_MM,
    ETA_LIMIT,
    COM_TOL_MM,
    PRODUCT_TOL,
    TOTAL_MASS_LIMIT_G,
    CM_RANGE_G_MM2,
    N_CORE,
)

MIN_AXIS_CLEARANCE_MM = 8.0     # same rule compute_rod_connections uses
MIN_COMPONENT_DEGREE = 2        # no part hangs off a single rod
LAUNCH_NODES = 3
LAUNCH_RADIUS_MM = 30.0
LAUNCH_HEIGHT_MM = 46.0

# Pultruded CFRP rod.  The paper treats rod mass as negligible, which is true
# for total mass and drag -- but NOT for the inertia ratio, where the solver
# rides the eta constraint boundary and has no margin to absorb anything.
CARBON_DENSITY_G_MM3 = 1.6e-3
ROD_AREA_MM2 = np.pi * (ROD_DIAMETER_MM / 2.0) ** 2


# ======================================================================
# Surface attachment
# ======================================================================

def surface_exit(comp, target):
    """Point where the ray centroid -> target leaves the component surface.

    Works in the component's own frame, so rotations are handled exactly.
    """
    d = np.asarray(target, float) - comp['pos']
    n = np.linalg.norm(d)
    if n < 1e-9:
        return comp['pos'].copy()
    d = d / n
    dl = comp['R'].T @ d                      # world -> local

    if comp['shape'] == 'box':
        half = np.asarray(comp['dims'], float) / 2.0
        ts = [half[i] / abs(dl[i]) for i in range(3) if abs(dl[i]) > 1e-12]
        t = min(ts)
    elif comp['shape'] == 'cylinder':
        r, h = comp['dims']
        radial = float(np.hypot(dl[0], dl[1]))
        cand = []
        if radial > 1e-12:
            cand.append(r / radial)
            if abs(dl[2]) > 1e-12:
                cand.append((h / 2.0) / abs(dl[2]))
        else:
            cand.append((h / 2.0) / abs(dl[2]))
        t = min(cand)
    else:                                      # sphere
        t = float(comp['dims'][0])

    return comp['pos'] + t * d


def segment_hits_component(p, q, comp, skip_names, pad_mm=0.4):
    """Conservative check: does segment p-q pass through comp's bounding sphere?"""
    if comp['name'] in skip_names:
        return False
    p, q = np.asarray(p, float), np.asarray(q, float)
    ab = q - p
    L2 = float(ab @ ab)
    if L2 < 1e-12:
        return False
    t = float(np.clip((comp['pos'] - p) @ ab / L2, 0.0, 1.0))
    dist = float(np.linalg.norm(p + t * ab - comp['pos']))
    return dist < aabb_bsphere(comp['aabb_half']) + pad_mm


# ======================================================================
# Structural rods
# ======================================================================

def structural_rods(comps, verbose=True):
    by_name = {c['name']: c for c in comps}
    pairs = compute_rod_connections(comps, MIN_AXIS_CLEARANCE_MM, verbose=verbose)

    rods = []
    for a, b in pairs:
        ca, cb = by_name[a], by_name[b]
        pa = surface_exit(ca, cb['pos'])
        pb = surface_exit(cb, ca['pos'])
        rods.append({
            'kind': 'structural',
            'a': a, 'b': b,
            'pa': pa.tolist(), 'pb': pb.tolist(),
            'free_len': float(np.linalg.norm(pb - pa)),
            'centroid_len': float(np.linalg.norm(cb['pos'] - ca['pos'])),
            'axis_clearance': _segment_axis_distance(pa, pb),
            'fouls': [c['name'] for c in comps
                      if segment_hits_component(pa, pb, c, {a, b})],
        })
    return rods


def candidate_edges(comps):
    """Every component pair a rod could actually join.

    Clearance is measured on the SURFACE points the rod really spans, which is
    stricter than the centroid test compute_rod_connections screens with.
    """
    out = []
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            a, b = comps[i], comps[j]
            pa = surface_exit(a, b['pos'])
            pb = surface_exit(b, a['pos'])
            if _segment_axis_distance(pa, pb) < MIN_AXIS_CLEARANCE_MM:
                continue
            if any(segment_hits_component(pa, pb, o, {a['name'], b['name']})
                   for o in comps):
                continue
            out.append((float(np.linalg.norm(pb - pa)),
                        a['name'], b['name'], pa, pb))
    out.sort(key=lambda e: e[0])
    return out


def augment_min_degree(comps, rods, min_degree=MIN_COMPONENT_DEGREE, verbose=True):
    """Add rods until no component hangs off fewer than `min_degree` of them.

    A degree-1 part is a cantilever: at a pin joint it carries no moment at
    all, and even bonded it is the softest way to restrain a mass pulling
    tens of newtons outward at 24 rps.  Only structural rods count -- the
    launch interface is not load path for flight.

    Greedy: prefer an edge that repairs TWO deficient parts at once, then the
    shortest, since a long 0.8 mm rod is the one that buckles.
    """
    deg = {c['name']: 0 for c in comps}
    used = set()
    for r in rods:
        if r['kind'] != 'structural':
            continue
        deg[r['a']] += 1
        deg[r['b']] += 1
        used.add(frozenset((r['a'], r['b'])))

    cands = [e for e in candidate_edges(comps)
             if frozenset((e[1], e[2])) not in used]

    added = []
    while True:
        short = {n for n, d in deg.items() if d < min_degree}
        if not short:
            break
        best = None
        for e in cands:
            key = frozenset((e[1], e[2]))
            if key in used:
                continue
            gain = (e[1] in short) + (e[2] in short)
            if gain == 0:
                continue
            rank = (-gain, e[0])
            if best is None or rank < best[0]:
                best = (rank, e)
        if best is None:
            raise RuntimeError(
                f"cannot raise {sorted(short)} to degree {min_degree}: every "
                f"remaining edge is blocked by the {MIN_AXIS_CLEARANCE_MM:.0f} mm "
                f"axis rule or fouls a component")

        L, a, b, pa, pb = best[1]
        used.add(frozenset((a, b)))
        deg[a] += 1
        deg[b] += 1
        rod = {
            'kind': 'structural',
            'a': a, 'b': b,
            'pa': pa.tolist(), 'pb': pb.tolist(),
            'free_len': float(L),
            'axis_clearance': _segment_axis_distance(pa, pb),
            'fouls': [],
            'added_for_degree': True,
        }
        rods.append(rod)
        added.append(rod)

    if verbose:
        if added:
            print(f"[degree] +{len(added)} rod(s) so every part has >= "
                  f"{min_degree}: " + ', '.join(f"{r['a']}-{r['b']}" for r in added))
        else:
            print(f"[degree] already >= {min_degree} everywhere")
    return rods, deg


# ======================================================================
# Launch interface
# ======================================================================

def launch_truss(comps, n_nodes=LAUNCH_NODES, radius=LAUNCH_RADIUS_MM,
                 height=LAUNCH_HEIGHT_MM, verbose=True):
    """Distributed launch ring above the CoM, phase-optimised.

    The launcher grips the ring, spins the drone up to operating speed and
    releases it.  The ring is centred on the spin axis but no member runs
    near it, so nothing shows up unblurred in a long exposure.
    """
    best = None
    for phase_deg in np.arange(0.0, 360.0 / n_nodes, 1.0):
        nodes = []
        for k in range(n_nodes):
            a = np.deg2rad(phase_deg + k * 360.0 / n_nodes)
            nodes.append(np.array([radius * np.cos(a), radius * np.sin(a), height]))

        # Each leg lands on a DISTINCT component, so the launcher's spin-up
        # torque is spread instead of being dumped into one part.
        legs, ok, total, taken = [], True, 0.0, set()
        for node in nodes:
            cand = []
            for c in comps:
                if c['name'] in taken:
                    continue
                pc = surface_exit(c, node)
                if _segment_axis_distance(pc, node) < MIN_AXIS_CLEARANCE_MM:
                    continue
                if any(segment_hits_component(pc, node, o, {c['name']}) for o in comps):
                    continue
                cand.append((float(np.linalg.norm(node - pc)), c['name'], pc))
            if not cand:
                ok = False
                break
            cand.sort(key=lambda t: t[0])
            legs.append(cand[0])
            taken.add(cand[0][1])
            total += cand[0][0]

        if not ok:
            continue
        # ring chords must clear the axis too
        if any(_segment_axis_distance(nodes[i], nodes[(i + 1) % n_nodes])
               < MIN_AXIS_CLEARANCE_MM for i in range(n_nodes)):
            continue
        if best is None or total < best[0]:
            best = (total, phase_deg, nodes, legs)

    if best is None:
        raise RuntimeError('no launch ring phase clears the spin axis; '
                           'raise --launch-radius')

    total, phase_deg, nodes, legs = best
    rods = []
    for i in range(n_nodes):
        p, q = nodes[i], nodes[(i + 1) % n_nodes]
        rods.append({
            'kind': 'launch_ring',
            'a': f'L{i}', 'b': f'L{(i + 1) % n_nodes}',
            'pa': p.tolist(), 'pb': q.tolist(),
            'free_len': float(np.linalg.norm(q - p)),
            'axis_clearance': _segment_axis_distance(p, q),
            'fouls': [],
        })
    for i, (L, name, pc) in enumerate(legs):
        rods.append({
            'kind': 'launch_leg',
            'a': f'L{i}', 'b': name,
            'pa': nodes[i].tolist(), 'pb': pc.tolist(),
            'free_len': float(L),
            'axis_clearance': _segment_axis_distance(nodes[i], pc),
            'fouls': [],
        })

    if verbose:
        print(f"[launch] {n_nodes}-node ring  r={radius:.1f} mm  z={height:.1f} mm  "
              f"phase={phase_deg:.0f} deg  legs to "
              f"{', '.join(sorted(set(l[1] for l in legs)))}")
    return rods, [n.tolist() for n in nodes]


# ======================================================================
# Rod mass properties
# ======================================================================

def rod_pseudo_parts(rods, density=CARBON_DENSITY_G_MM3):
    """Rods as (mass, centroid, I_about_own_centroid) triples.

    That is exactly the shape analytical_system_properties() already consumes
    for components, so the truss folds into the existing solver with no change
    to the optimizer: a rod is just another entry in `core_parts`.

    A thin rod of length L along unit vector u has I = (m L^2 / 12)(1 - u u^T)
    about its own centroid -- no moment about its own axis.
    """
    parts = []
    for r in rods:
        p, q = np.asarray(r['pa'], float), np.asarray(r['pb'], float)
        d = q - p
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            continue
        m = density * ROD_AREA_MM2 * L
        u = d / L
        parts.append((m, (p + q) / 2.0,
                      (m * L * L / 12.0) * (np.eye(3) - np.outer(u, u))))
    return parts


def truss_pseudo_parts(comps, min_degree=MIN_COMPONENT_DEGREE,
                       include_launch=True, density=CARBON_DENSITY_G_MM3):
    """Build the truss for `comps` and return (pseudo_parts, rods)."""
    rods = structural_rods(comps, verbose=False)
    try:
        rods, _ = augment_min_degree(comps, rods, min_degree, verbose=False)
    except RuntimeError:
        # A counterweight moved somewhere that blocks edges.  Fall back rather
        # than abort the outer solve; the final report re-checks honestly.
        rods, _ = augment_min_degree(comps, rods, 2, verbose=False)
    if include_launch:
        lrods, _ = launch_truss(comps, verbose=False)
        rods = rods + lrods
    return rod_pseudo_parts(rods, density), rods


def system_properties(comps, rods, density=CARBON_DENSITY_G_MM3):
    """Total mass, CoM and inertia about the CoM, INCLUDING the rods."""
    parts = [(c['mass'], np.asarray(c['pos'], float), c['I_cen'])
             for c in comps if c['mass'] > 0]
    parts += rod_pseudo_parts(rods, density)

    M = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / M
    I = np.zeros((3, 3))
    for m, c, I_cen in parts:
        d = c - com
        I += I_cen + m * ((d @ d) * np.eye(3) - np.outer(d, d))
    return M, com, I


def check(comps, rods, density=CARBON_DENSITY_G_MM3):
    """The constraints that rod mass can actually move.  Returns (ok, lines)."""
    M, com, I = system_properties(comps, rods, density)
    eig = np.sort(np.linalg.eigvalsh(I))[::-1]
    eta = eig[1] / eig[0]
    off = float(np.linalg.norm(com))
    CM = drag_torque_coefficient(comps)
    zmax = abs(I[2, 2] - eig[0]) <= 1e-6 * eig[0]

    # SLSQP converges ONTO an active constraint, so a few parts per million
    # over is the solver sitting on the boundary, not an infeasible design.
    # Say which it is rather than rounding the distinction away.
    SOLVER_TOL = 1e-5
    NEAR = 1e-3

    rows = [
        ('total mass', M, TOTAL_MASS_LIMIT_G, '%.2f / %.2f g'),
        ('eta = I2/I1', eta, ETA_LIMIT, '%.6f / %.6f'),
        ('CoM offset', off, COM_TOL_MM, '%.4f / %.3f mm'),
        ('|Ixz|/Izz', abs(I[0, 2] / I[2, 2]), PRODUCT_TOL, '%.6f / %.3f'),
        ('|Iyz|/Izz', abs(I[1, 2] / I[2, 2]), PRODUCT_TOL, '%.6f / %.3f'),
    ]
    lines, ok = [], True
    for n, v, lim, fmt in rows:
        rel = (v - lim) / lim
        if rel > SOLVER_TOL:
            verdict = 'VIOLATION'
            ok = False
        elif rel > -NEAR:
            verdict = 'ON LIMIT'
        else:
            verdict = f'OK  ({-100 * rel:.1f}% margin)'
        lines.append(f"  {n:<14} {fmt % (v, lim):<24} {verdict}")
    lines.append(f"  {'Z is max axis':<14} {str(zmax):<24} "
                 f"{'OK' if zmax else 'VIOLATION'}")
    lines.append(f"  {'CM drag':<14} "
                 f"{'%.2f in [%.0f, %.0f]' % (CM, *CM_RANGE_G_MM2):<24} "
                 f"{'OK' if CM_RANGE_G_MM2[0] <= CM <= CM_RANGE_G_MM2[1] else 'VIOLATION'}")
    ok = ok and zmax
    return ok, lines, {'mass': M, 'eta': eta, 'com': off, 'I': I}


# ======================================================================
# Rebalance: re-solve the counterweights with the truss in the model
# ======================================================================

def rebalance_with_rods(x, min_degree=MIN_COMPONENT_DEGREE, include_launch=True,
                        density=CARBON_DENSITY_G_MM3, max_passes=4,
                        n_starts=6, tol=2e-2, seed=0, verbose=True):
    """Fixed point: solve counterweights -> rebuild truss -> re-solve.

    The truss topology depends on where the counterweights end up, and the
    counterweights depend on the truss inertia -- so it cannot be one solve.
    Freezing the rod set within each pass keeps the inner SLSQP problem smooth;
    the outer loop closes the circle.  Rod mass is ~1.7% of the total, so it
    converges in a few passes.
    """
    x0 = np.asarray(x, float).copy()
    x = x0.copy()
    core_parts, core_bounds = extract_core_data(x[:N_CORE])
    comps = parse_layout(x)
    prev = None
    best = None

    for p in range(max_passes):
        rod_parts, rods = truss_pseudo_parts(comps, min_degree, include_launch, density)
        rod_mass = sum(m for m, _, _ in rod_parts)

        # Reseed each pass: solve_counterweights uses random restarts, so a
        # fresh stream would make consecutive passes differ by solver noise
        # rather than by the change in the rod set, and the convergence test
        # would compare the wrong thing.
        sol = solve_counterweights(core_parts + rod_parts, core_bounds,
                                   n_starts=n_starts,
                                   rng=np.random.default_rng(seed))
        if sol is None:
            if verbose:
                print(f"[rebalance] pass {p + 1}: no feasible counterweights "
                      f"with {rod_mass:.3f} g of rod in the model")
            return None

        _, pos, mas = sol
        x = assemble_design_vector(x0[:N_CORE], pos, mas)
        comps = parse_layout(x)

        # Re-evaluate against the truss THIS design implies, not the one it
        # was solved with.
        _, new_rods = truss_pseudo_parts(comps, min_degree, include_launch, density)
        ok, _, info = check(comps, new_rods, density)

        if verbose:
            print(f"  pass {p + 1}: rod {rod_mass:.3f} g  cw {mas.sum():.3f} g  "
                  f"eta {info['eta']:.6f}  mass {info['mass']:.2f} g"
                  f"{'' if ok else '   INFEASIBLE'}")

        # Counterweight placement is multi-modal, so passes land in different
        # basins.  Keep the lightest feasible one -- that is the solver's own
        # objective -- rather than whichever pass happened to be last.
        if ok and (best is None or float(mas.sum()) < best[0]):
            best = (float(mas.sum()), x.copy(), comps, new_rods)

        # The loop exists to resolve one feedback: rod inertia -> counterweights
        # -> rod geometry -> rod inertia.  Converge on THAT, not on counterweight
        # coordinates, which jump between basins without the physics changing.
        if prev is not None and abs(rod_mass - prev) < tol * 0.05:
            if verbose:
                print(f"[rebalance] rod mass settled after {p + 1} passes")
            break
        prev = rod_mass
    else:
        if verbose:
            print(f"[rebalance] reached {max_passes} passes; "
                  f"rod mass still moving by >{tol * 0.05:.4f} g")

    if best is None:
        return None
    if verbose:
        print(f"[rebalance] keeping the lightest feasible pass: "
              f"{best[0]:.3f} g of counterweight")
    return best[1], best[2], best[3]


# ======================================================================
# Report
# ======================================================================

def build(comps, min_degree=MIN_COMPONENT_DEGREE, verbose=True):
    rods = structural_rods(comps, verbose=verbose)
    rods, deg = augment_min_degree(comps, rods, min_degree, verbose=verbose)
    lrods, nodes = launch_truss(comps, verbose=verbose)
    return rods + lrods, nodes, deg


def _fmt_check(comps, rods):
    return check(comps, rods)[1]


def report(comps, rods, nodes, deg, min_degree=MIN_COMPONENT_DEGREE):
    print('\nRODS')
    print(f"  {'kind':<13} {'from':<16} {'to':<16} {'free':>7} {'axis clr':>9}  note")
    for r in rods:
        note = 'added for degree' if r.get('added_for_degree') else \
               (','.join(r['fouls']) if r['fouls'] else '-')
        print(f"  {r['kind']:<13} {r['a']:<16} {r['b']:<16} "
              f"{r['free_len']:>7.1f} {r['axis_clearance']:>9.1f}  {note}")

    launch_deg = {c['name']: 0 for c in comps}
    for r in rods:
        if r['kind'] == 'launch_leg':
            launch_deg[r['b']] += 1

    print('\nATTACHMENTS PER COMPONENT')
    print(f"  {'part':<16} {'structural':>11} {'launch':>7} {'total':>6}")
    for name in [c['name'] for c in comps]:
        d = deg[name]
        flag = '' if d >= min_degree else f'  < {min_degree} !'
        print(f"  {name:<16} {d:>11} {launch_deg[name]:>7} "
              f"{d + launch_deg[name]:>6}{flag}")
    worst_deg = min(deg.values())
    print(f"  minimum structural degree {worst_deg} "
          f"(rule {min_degree}) - {'OK' if worst_deg >= min_degree else 'VIOLATION'}")

    n = len(comps) + len(nodes)
    m = len(rods)
    print(f"\n  {m} rods, {n} nodes.  Pin-jointed rigidity needs 3n-6 = {3 * n - 6}; "
          f"{'OK' if m >= 3 * n - 6 else f'SHORT BY {3 * n - 6 - m} - relies on bonded (moment-carrying) joints'}")

    worst = min(r['axis_clearance'] for r in rods)
    fouled = [r for r in rods if r['fouls']]
    print(f"  tightest axis clearance {worst:.2f} mm "
          f"(rule {MIN_AXIS_CLEARANCE_MM:.0f} mm) - {'OK' if worst >= MIN_AXIS_CLEARANCE_MM else 'VIOLATION'}")
    print(f"  rods fouling a component: {len(fouled)}")

    zs = [p for r in rods for p in (r['pa'][2], r['pb'][2])]
    rs = [float(np.hypot(p[0], p[1])) for r in rods for p in (r['pa'], r['pb'])]
    print(f"  envelope: r_max {max(rs):.1f} / {BOUND_RADIUS_MM:.0f} mm, "
          f"z {min(zs):.1f}..{max(zs):.1f} / +-{BOUND_Z_MM:.0f} mm")
    print(f"  total rod length {sum(r['free_len'] for r in rods):.0f} mm "
          f"of {ROD_DIAMETER_MM} mm dia carbon")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--design', default='stage1_checkpoint.npz')
    ap.add_argument('--index', type=int, default=20)
    ap.add_argument('--json', default=None)
    ap.add_argument('--min-degree', type=int, default=MIN_COMPONENT_DEGREE,
                    help='minimum structural rods attached to every component')
    ap.add_argument('--rebalance', action='store_true',
                    help='re-solve the counterweights with rod inertia included')
    ap.add_argument('--no-launch-inertia', action='store_true',
                    help='exclude the launch interface from the rebalance')
    args = ap.parse_args()

    x = np.load(args.design)['vectors'][args.index]
    comps = parse_layout(x)

    if args.rebalance:
        before_rods, _, _ = build(comps, args.min_degree, verbose=False)
        ok, lines, _ = check(comps, before_rods)
        print('BEFORE rebalance (optimizer solved without the truss)')
        print('\n'.join(lines))

        out = rebalance_with_rods(x, args.min_degree,
                                  include_launch=not args.no_launch_inertia)
        if out is None:
            print('\nrebalance failed - no feasible counterweights with the '
                  'truss in the model')
            return
        x, comps, _ = out
        print()

    rods, nodes, deg = build(comps, args.min_degree)
    report(comps, rods, nodes, deg, args.min_degree)

    print('\nMASS PROPERTIES WITH RODS  '
          f'({CARBON_DENSITY_G_MM3 * 1000:.2f} g/cm3 carbon)')
    ok, lines, _ = check(comps, rods)
    print('\n'.join(lines))
    print(f"  -> {'all constraints hold with the truss included'
                  if ok else 'STILL VIOLATING - see above'}")
    if args.rebalance:
        print('\nREBALANCED DESIGN VECTOR')
        print('  ' + np.array2string(x, precision=3, separator=', ',
                                     max_line_width=76).replace('\n', '\n  '))

    if args.json:
        Path(args.json).write_text(json.dumps({
            'index': args.index,
            'x': x.tolist(),
            'rod_diameter_mm': ROD_DIAMETER_MM,
            'min_component_degree': args.min_degree,
            'launch_nodes': nodes,
            'rods': rods,
        }, indent=1))
        print(f"\nwrote {args.json}")


if __name__ == '__main__':
    main()
