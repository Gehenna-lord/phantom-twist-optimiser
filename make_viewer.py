"""
Phantom Twist — interactive design viewer
================================================================================
Builds a standalone HTML page (3D layout, rod truss, constraint margins) for one
design from a truss JSON written by phantom_twist_truss.py.

Usage:
    python phantom_twist_truss.py --index 9 --min-degree 3 --rebalance --json runs/my_truss.json
    python make_viewer.py --truss runs/my_truss.json --out runs/viewer.html

    # The shipped Design 9 page:
    python make_viewer.py --truss truss9.json --lpips 0.001855 --out viewer/design9.html

Every number on the page is recomputed here from the design vector and rods
with the optimiser's own functions; nothing is copied from the notes.  Open the
output in any browser — it needs no server (fonts load from Google Fonts and
fall back to system fonts offline).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from phantom_twist_optimizer_2 import (
    parse_layout,
    drag_torque_coefficient,
    wake_margins,
    bounding_sphere,
    BOUND_RADIUS_MM,
    CLEARANCE_MM,
    CM_RANGE_G_MM2,
    COM_TOL_MM,
    ETA_LIMIT,
    PRODUCT_TOL,
    ROD_DIAMETER_MM,
    TOTAL_MASS_LIMIT_G,
)
from phantom_twist_truss import check, MIN_AXIS_CLEARANCE_MM

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / 'viewer' / 'template.html'
PLACEHOLDER = '/*__PHANTOM_DATA__*/null'

PART_STYLE = {
    'Battery1':       ('bat1',  'Battery 1',       [67, 184, 237]),
    'Battery2':       ('bat2',  'Battery 2',       [67, 184, 237]),
    'PCB':            ('pcb',   'PCB',             [110, 193, 124]),
    'Motor':          ('motor', 'Motor',           [225, 153, 74]),
    'Counterweight1': ('cw1',   'Counterweight 1', [218, 140, 207]),
    'Counterweight2': ('cw2',   'Counterweight 2', [218, 140, 207]),
}
ROT_SLICE = {'Battery1': slice(3, 6), 'Battery2': slice(9, 12), 'PCB': slice(15, 18)}
ROD_KIND = {'structural': 's', 'launch_ring': 'r', 'launch_leg': 'l'}

OK_INK, LIMIT_INK, BAD_INK = '#6ec17c', '#f5a32f', '#e5534b'


def spin_rate_rps(CM):
    # omega ~ sqrt(M_prop / C_M), anchored at C_M = 60 -> 15 rps (summary5.md
    # section 4).  M_prop is uncalibrated, so this is indicative only.
    return 15.0 * np.sqrt(CM_RANGE_G_MM2[1] / CM)


def parts_payload(comps, x):
    out = []
    for c in comps:
        key, name, rgb = PART_STYLE[c['name']]
        p = c['pos']
        rv = x[ROT_SLICE[c['name']]] if c['name'] in ROT_SLICE else np.zeros(3)
        if c['shape'] == 'box':
            shape, dims = 'box', list(c['dims'])
            size = ' × '.join(f'{d:g}' for d in dims)
        elif c['shape'] == 'cylinder':
            r, h = c['dims']
            shape, dims, size = 'cyl', [r, h], f'⌀ {2 * r:g} × {h:g}'
        else:
            shape, dims, size = 'sph', [c['dims'][0]], f"r {c['dims'][0]:.2f}"
        if c['name'] in ROT_SLICE:
            rot = f'{rv[0]:7.2f}{rv[1]:8.2f}{rv[2]:8.2f}'
        else:
            rot = 'axis fixed to Z' if c['name'] == 'Motor' else '—'
        out.append({
            'key': key, 'id': c['name'], 'name': name, 'shape': shape,
            'pos': [round(float(v), 3) for v in p],
            'rv': [round(float(v), 3) for v in rv],
            'dims': [round(float(v), 3) for v in dims],
            'mass': f"{c['mass']:.2f} g", 'rgb': rgb,
            'posText': f'{p[0]:6.2f}{p[1]:7.2f}{p[2]:7.2f}',
            'rotText': rot, 'sizeText': size,
        })
    return out


def rods_payload(rods):
    out = []
    for r in rods:
        d = {'k': ROD_KIND[r['kind']], 'a': r['a'], 'b': r['b'],
             'pa': [round(float(v), 3) for v in r['pa']],
             'pb': [round(float(v), 3) for v in r['pb']]}
        if r.get('added_for_degree'):
            d['add'] = True
        out.append(d)
    return out


def limit_margin(label, value, limit, fmt):
    rel = (value - limit) / limit
    if rel > 1e-5:
        tag, ink = 'VIOLATION', BAD_INK
    elif rel > -1e-3:
        tag, ink = 'ON LIMIT', LIMIT_INK
    else:
        tag, ink = 'OK', OK_INK
    return {'label': label, 'value': fmt % (value, limit),
            'frac': min(1.0, value / limit), 'tag': tag, 'color': ink}


def clearance_margin(label, value):
    ok = value > 0
    return {'label': label, 'value': f'{value:+.2f} mm',
            # bar = clearance as a share of the envelope radius
            'frac': max(0.0, min(1.0, value / BOUND_RADIUS_MM)),
            'tag': 'OK' if ok else 'VIOLATION', 'color': OK_INK if ok else BAD_INK}


def build_payload(truss, title, subtitle, lpips):
    if 'x' not in truss:
        raise SystemExit("truss JSON has no design vector 'x' - regenerate it with "
                         "phantom_twist_truss.py --json")
    x = np.asarray(truss['x'], float)
    comps = parse_layout(x)
    rods = truss['rods']

    _, _, props = check(comps, rods)
    _, _, bare = check(comps, [])
    I = props['I']
    CM = drag_torque_coefficient(comps)
    spin = spin_rate_rps(CM)
    sep = min(float(np.linalg.norm(a['pos'] - b['pos']))
              - bounding_sphere(a) - bounding_sphere(b) - CLEARANCE_MM
              for i, a in enumerate(comps) for b in comps[i + 1:])
    wake = float(np.min(wake_margins(comps)))
    product = max(abs(I[0, 2]), abs(I[1, 2])) / I[2, 2]

    cm_lo, cm_hi = CM_RANGE_G_MM2
    cm_ok = cm_lo <= CM <= cm_hi
    margins = [
        limit_margin('Total mass', props['mass'], TOTAL_MASS_LIMIT_G, '%.2f / %.2f g'),
        limit_margin('Inertia ratio η = I₂/I₁', props['eta'], ETA_LIMIT, '%.6f / %.6f'),
        {'label': 'Drag coefficient Cₘ', 'value': f'{CM:.2f} in [{cm_lo:g}, {cm_hi:g}]',
         'frac': max(0.0, min(1.0, (CM - cm_lo) / (cm_hi - cm_lo))),
         'tag': 'OK' if cm_ok else 'VIOLATION', 'color': OK_INK if cm_ok else BAD_INK},
        limit_margin('Centre-of-mass offset', props['com'], COM_TOL_MM, '%.4f / %.3f mm'),
        limit_margin('Product of inertia |I_xz|, |I_yz| / I_zz', product, PRODUCT_TOL, '%.6f / %.3f'),
        clearance_margin('Closest part separation', sep),
        clearance_margin('Prop-wake clearance', wake),
    ]

    n_struct = sum(r['kind'] == 'structural' for r in rods)
    n_ring = sum(r['kind'] == 'launch_ring' for r in rods)
    n_leg = sum(r['kind'] == 'launch_leg' for r in rods)
    n_added = sum(bool(r.get('added_for_degree')) for r in rods)
    n_nodes = len(comps) + len(truss.get('launch_nodes', []))
    need = 3 * n_nodes - 6
    length = sum(r['free_len'] for r in rods)
    clear = min(r['axis_clearance'] for r in rods)
    carbon = props['mass'] - sum(c['mass'] for c in comps)
    rigid = (f'{len(rods)} members for {n_nodes} nodes meets pin-jointed rigidity ({need}).'
             if len(rods) >= need else
             f'{len(rods)} members for {n_nodes} nodes is {need - len(rods)} short of '
             f'pin-jointed rigidity ({need}), so the frame leans on bonded joints carrying moment.')

    vec = np.array2string(x, precision=3, separator=', ', floatmode='fixed',
                          max_line_width=62).replace('\n ', '\n')
    text = {
        'title': title,
        'subtitle': subtitle,
        'lpips': lpips,
        'mass': f"{props['mass']:.2f} g",
        'eta': f"{props['eta']:.4f}",
        'spin': f'{spin:.1f} rps',
        'legend_struct': f'{ROD_DIAMETER_MM:g} mm carbon rod · {n_struct} structural',
        'legend_launch': f'Launch interface · {n_ring} ring + {n_leg} legs',
        'legend_note': f"Every part carries at least {truss.get('min_component_degree', '?')} structural rods",
        'vector': vec,
        'eta_limit': f'{ETA_LIMIT:.4f}',
        'cm': f'{CM:.2f}',
        'truss_head': f'Rod truss · {len(rods)} members, {length:.0f} mm of {ROD_DIAMETER_MM:g} mm carbon',
        'truss_meta': f'Every member clears the spin axis by at least {clear:.1f} mm · '
                      f'rule is {MIN_AXIS_CLEARANCE_MM:.0f} mm',
        'n_added': str(n_added),
        'carbon_g': f'{carbon:.2f} g',
        'eta_no_rods': f"{bare['eta']:.4f}",
        'rigidity': rigid,
        'colophon': f"Checkpoint index {truss.get('index', '?')} · generated by make_viewer.py",
    }
    return {'parts': parts_payload(comps, x), 'rods': rods_payload(rods),
            'margins': margins, 'text': text}


def main():
    ap = argparse.ArgumentParser(description='Build a standalone HTML viewer for one design')
    ap.add_argument('--truss', default='truss9.json',
                    help='truss JSON from phantom_twist_truss.py --json')
    ap.add_argument('--out', default='viewer/design9.html')
    ap.add_argument('--title', default=None, help="default: 'Design <index>'")
    ap.add_argument('--subtitle', default=None)
    ap.add_argument('--lpips', default=None,
                    help='LPIPS score to show; default: look up the index in lpips_scores.npz')
    ap.add_argument('--scores', default='lpips_scores.npz')
    args = ap.parse_args()

    truss = json.loads(Path(args.truss).read_text())
    idx = truss.get('index')
    lpips = args.lpips
    if lpips is None:
        lpips = '—'
        if Path(args.scores).exists() and idx is not None:
            s = np.load(args.scores)
            hit = np.flatnonzero(s['index'] == idx)
            if hit.size:
                lpips = f"{float(s['lpips'][hit[0]]):.6f}"
    title = args.title or f'Design {idx}'
    subtitle = args.subtitle or ('Component layout with its rod truss; constraint margins '
                                 'include the rods in the mass-properties model.')

    payload = build_payload(truss, title, subtitle, lpips)
    html = TEMPLATE.read_text(encoding='utf-8')
    if PLACEHOLDER not in html:
        raise SystemExit(f'{TEMPLATE} is missing the {PLACEHOLDER} slot')
    blob = json.dumps(payload, ensure_ascii=False).replace('</', '<\\/')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace(PLACEHOLDER, blob), encoding='utf-8')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
