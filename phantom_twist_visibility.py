"""
Phantom Twist — cheap visibility surrogate
================================================================================
Drop-in replacement for `visibility_proxy()`.

WHY THIS EXISTS
---------------
The geometric proxy in `phantom_twist_optimizer_2.visibility_proxy` (swept
silhouette area x radial distance) does not predict the LPIPS metric the design
is actually judged by.  Measured over the 22 feasible designs in
`stage1_checkpoint.npz`:

    geometric proxy        Spearman -0.362   (anti-correlated)
    this surrogate         Spearman +0.912

Worse, *minimising* the geometric proxy makes designs measurably more visible:
stage-2 refinement improved it by 72% on average while LPIPS got 191% worse,
on 4 of 4 designs, monotonically.  See docs/summary5.md section 2.

WHAT IT MEASURES
----------------
The contrast of the motion-blurred silhouette: `std(transmittance)`, weighted
over viewing pitch.  No neural network.

Total darkness ("ink") does NOT work -- a uniformly faint grey smear is less
visible than a high-contrast one of the same mean brightness.  LPIPS is
perceptual and responds to structure, which matches the paper's own observation
that high-contrast rings are what make a design visible.  Measured:

    mean(1 - T)  "ink"       +0.441
    mean |grad T| "edge"     +0.478
    std(T)       "contrast"  +0.912   <-- this one

An analytic annulus model (1D radial optical-depth profile) was tried and
scores only +0.100 -- the 2D overlap structure the render captures is doing
essential work, so this cannot be reduced to a closed form.

COST
----
    this surrogate (yaw 30, 3 pitches)   0.077 s/design
    cheap LPIPS (yaw 30, 100 bg)         10.1 s/design   rho +0.990
    full LPIPS                           12.8 s/design

N_YAW barely matters (120 -> 30 changes rho by 0.004); N_BACKGROUNDS is the
accuracy knob for LPIPS.  Suggested funnel, each tier ~50x cheaper than the next:
    this surrogate (all designs) -> cheap LPIPS (shortlist) -> full LPIPS (final).

USAGE
-----
    from phantom_twist_visibility import contrast_score
    score = contrast_score(comps)          # lower = less visible = better

    python phantom_twist_visibility.py --validate      # re-measure correlation
"""

import argparse
import sys

import numpy as np

# Imported lazily inside functions: phantom_twist_lpips imports parse_layout
# from the optimizer, so a module-level import here would risk a cycle when the
# optimizer imports this module.
_L = None


def _lpips_module():
    global _L
    if _L is None:
        import phantom_twist_lpips as L
        _L = L
    return _L


# Pitch indices into phantom_twist_lpips.PITCH_ANGLES (10 angles, 4.5..85.5 deg).
# 3 pitches score +0.912; all 10 score +0.935 at 3.3x the cost.
DEFAULT_PITCHES = (2, 5, 8)
DEFAULT_N_YAW = 30


def transmittance(comps, pitch, n_yaw, image_half):
    """Yaw-averaged transmittance map at one pitch.

    Does not touch phantom_twist_lpips module globals -- N_YAW there is a
    module-level constant and mutating it makes callers order-dependent.
    """
    L = _lpips_module()
    accum = np.zeros((L.RENDER_SIZE, L.RENDER_SIZE), dtype=np.float64)
    for k in range(n_yaw):
        yaw = 2.0 * np.pi * k / n_yaw
        accum += L.render_frame(comps, L.camera_rotation(pitch, yaw), image_half)
    return accum / n_yaw


def contrast_score(comps, n_yaw=DEFAULT_N_YAW, pitches=DEFAULT_PITCHES):
    """Visibility surrogate. Lower = less visible = better, as with the proxy."""
    L = _lpips_module()
    image_half = L.compute_bounding_sphere(comps) * 1.1
    idx = list(pitches)
    w = L.SOLID_ANGLE_WEIGHTS[idx]
    w = w / w.sum()
    total = 0.0
    for wi, p in zip(w, idx):
        T = transmittance(comps, L.PITCH_ANGLES[p], n_yaw, image_half)
        total += wi * float(np.std(T))
    return total


def _validate(checkpoint, scores_file, n_yaw, pitches):
    from scipy import stats
    from phantom_twist_optimizer_2 import parse_layout, visibility_proxy

    D = np.load(checkpoint)
    R = np.load(scores_file)
    ref = {int(i): float(s) for i, s in zip(R['index'], R['lpips'])}
    idx = sorted(ref)
    y = np.array([ref[i] for i in idx])
    order = sorted(idx, key=lambda i: ref[i])

    for name, fn in (('this surrogate', lambda c: contrast_score(c, n_yaw, pitches)),
                     ('geometric proxy', visibility_proxy)):
        v = np.array([fn(parse_layout(D['vectors'][i])) for i in idx])
        rho, p = stats.spearmanr(v, y)
        top5 = [idx[j] for j in np.argsort(v)[:5]]
        best = min(order.index(i) + 1 for i in top5)
        print('  %-16s Spearman %+0.3f  p=%.4f  top-5 %s'
              % (name, rho, p,
                 'CONTAINS the LPIPS winner' if order[0] in top5
                 else 'misses (best rank %d)' % best))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validate', action='store_true',
                    help='re-measure correlation against lpips_scores.npz')
    ap.add_argument('--design', default='stage1_checkpoint.npz')
    ap.add_argument('--scores', default='lpips_scores.npz')
    ap.add_argument('--n-yaw', type=int, default=DEFAULT_N_YAW)
    ap.add_argument('--pitches', type=int, nargs='+', default=list(DEFAULT_PITCHES))
    args = ap.parse_args()

    if args.validate:
        print(f'correlation with full LPIPS  (n_yaw={args.n_yaw}, '
              f'pitches={tuple(args.pitches)})')
        _validate(args.design, args.scores, args.n_yaw, tuple(args.pitches))
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
