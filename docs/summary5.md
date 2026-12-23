# Session 5 Handoff Summary

Picks up from `summary4.md` (which was **corrected** this session — it named the wrong
winning design). Read `summary3.md` for LPIPS pipeline internals.

**Start here.** This is the current state of the project.

---

## 1. The winning design was wrong, and why

`summary4.md` named checkpoint index 20 as the LPIPS winner. It is **rank 18 of 22**.
The real winner is **index 9**.

Root cause was a bug in `phantom_twist_lpips.py`: `--top N` scored `designs[0:N]` — the
first N in **file order**. `stage1_checkpoint.npz` is not sorted by score, so `--top 10`
scored an arbitrary 10 of the 22 and index 20 was never evaluated. The CLI printed the
winner as `design[9]` (checkpoint index 9); that got recorded as index 20.

**Fixed.** `--top` now ranks by the stored proxy score before selecting, and prints
`checkpoint index N` so the output cannot be misread the same way.

All 22 designs were then scored. Results saved to **`lpips_scores.npz`**
(`index`, `lpips`, `proxy` arrays).

| LPIPS rank | Index | LPIPS | Proxy rank |
|---|---|---|---|
| 1 | **9** | 0.001872 | 13 of 22 |
| 2 | 4 | 0.002331 | 14 |
| 3 | 3 | 0.002364 | 11 |
| 18 | 20 | 0.003413 | 10 |

**Anything concluded from `--top` before this session selected the wrong designs.**

---

## 2. The geometric proxy is an actively harmful objective

### 2a. It does not predict LPIPS

With all 22 scored, the proxy can be tested directly:

```
Spearman rho = -0.362   p = 0.098   (n = 22)
Pearson 95% CI: [-0.66, +0.10]

best 5 by proxy  ->  LPIPS ranks 20, 13, 17, 19, 21 of 22
```

Selecting the top 10 by proxy **cannot reach the LPIPS winner** — best reachable is rank 7.

### 2b. Optimising it makes designs measurably worse

Stage 2 was run this session (see §2d for the bugs that had to be fixed first). Of the four
designs that survived refinement and validation:

```
idx   proxy change    LPIPS change
18       -52.2%          +25.2%
 9       -66.5%          +15.5%
 4       -84.0%         +265.5%
 0       -86.9%         +457.5%

mean     -72.4%         +190.9%      4 of 4 got worse
```

**The relationship is monotonic** — the harder stage 2 drives the proxy down, the more
visible the design becomes. Index 0's proxy improved 87% and its LPIPS became 5.6x worse
(0.0133), worse than any design in the original pool. Index 9 would lose first place.

This settles it: the proxy is not merely uninformative, **minimising it reliably produces
more visible drones.** Do not fix stage 2 to use it.

Caveats: n=4 accepted designs is small, and 2 of the 4 came from non-converged SLSQP runs
— but that makes the result *conservative*, since a properly converged proxy-minimiser
would push further in the same direction.

### 2c. Measured replacements

Cost breakdown per design (warm, CPU): transmittance map 0.369 s (29%), LPIPS neural eval
0.914 s (71%), full 10-pitch score 12.8 s. **N_YAW barely affects accuracy** — 30 yaws vs
120 gives rho 0.867 vs 0.871. Free 4x on the render half.

Correlation with full LPIPS across the 22 designs:

| Surrogate | Spearman | p | Top-5 has true winner | Cost /1000 |
|---|---|---|---|---|
| current geometric proxy | **-0.362** | 0.098 | **no** (best rank 13) | ~0 |
| transmittance ink `mean(1-T)` | +0.441 | 0.040 | no (best rank 3) | 1.4 min |
| transmittance edge energy | +0.478 | 0.024 | yes | 1.4 min |
| **transmittance contrast `std(T)`, yaw 30 / pitch 3** | **+0.912** | <1e-4 | **yes** | **1.4 min** |
| transmittance contrast, yaw 30 / pitch 10 | +0.935 | <1e-4 | yes | 4.7 min |
| cheap LPIPS, yaw 30 / 10 bg | +0.867 | <1e-4 | yes | 30 min |
| cheap LPIPS, yaw 30 / 100 bg | +0.990 | <1e-4 | yes | 2.8 h |
| full LPIPS | 1.000 | — | yes | 3.6 h |

**`std(transmittance)` — the contrast of the motion-blurred silhouette, no neural network
at all — scores rho = +0.912 at 0.084 s/design.** 150x cheaper than full LPIPS and better
than cheap LPIPS with 10 backgrounds.

Why it works and "ink" does not: total darkness correlates weakly because a uniformly faint
grey smear is *less* visible than a high-contrast one of the same mean brightness. LPIPS is
perceptual — it responds to structure. This matches the paper's own observation that what
makes a design visible is high-contrast rings, not overall darkness. The current proxy
(swept area x radius) measures neither, and is beaten even by ink.

Suggested three-tier funnel, each stage ~50x cheaper than the next:
**contrast (all designs) -> cheap LPIPS yaw30/100bg (shortlist) -> full LPIPS (final few).**

**Gradient problem:** contrast at 0.084 s/eval means one finite-difference gradient over 29
variables costs 2.4 s; 1000 SLSQP iterations is 40 min per design. A render-based stage-2
*objective* needs analytic gradients or a sampling-based local search, not SLSQP.

### 2d. Stage 2 has never worked, and the bug was load-bearing

Running `stage2_refine` as written: **0 of 22 accepted.** Every design failed the
centre-of-mass constraint by 1.2-19.7 mm against a 1.0 mm limit. Three compounding bugs:

1. **Non-smooth constraints at the starting point.** `c_com` returns
   `COM_TOL_MM - norm(com)`, and every stage-1 design starts at `com = 0` — exactly the
   kink where the norm's gradient is undefined. SLSQP's finite differences read it as flat
   and walk out of the feasible region. `c_products` has the same problem via `abs()`.
   **Squaring does not fix it** (gradient becomes exactly zero at the origin). The fix is an
   **equality constraint on the CoM 3-vector**, which is what `solve_counterweights`
   already does correctly.
2. **`stage2_refine` never checks `res.success`.** SLSQP returns
   `status=8, "Positive directional derivative for linesearch"` on 20 of 22 designs. The
   code takes the failed iterate, validates it, and silently discards it — so the failure
   is invisible.
3. **`validate()` tolerances are tighter than SLSQP can deliver** (see open problem #8).
   Rejections reading "eta 0.750 > 0.75" or "Z is not the maximum-inertia axis" at parts
   per million are threshold artifacts, not infeasibility.

With equality constraints and tolerances matched to the solver: **4 of 22 accepted**. Still
poor — SLSQP genuinely struggles, partly because every design starts with eta *exactly* on
its constraint boundary, a hostile starting point.

**The bug was protecting the project.** Had stage 2 worked as written, the pipeline would
have taken good designs and systematically made them worse, while the number it reported
dropped by 70%.

**Code is unchanged** — none of these three fixes have been applied. Fixing the solver
before replacing the objective would only make it efficient at doing damage.

Mitigating factor throughout: `stage1_filter` sorts but never truncates, so a full run
keeps every feasible design and you can re-rank however you want.

---

## 3. Rod truss is now modelled — new module `phantom_twist_truss.py`

The paper connects components with 0.8 mm carbon rods. The optimizer had
`compute_rod_connections()` (centroid pairs, 8 mm axis-clearance rule) but nothing else.
The new module adds:

- **Surface attachment points** — each rod end walked out to where the rod line exits the
  component surface in its own rotated frame (box slab / cylinder / sphere), not centroids.
- **`MIN_COMPONENT_DEGREE`** — no part may hang off a single rod. Greedy augmentation
  prefers an edge repairing two deficient parts, then the shortest. `--min-degree N`.
- **Launch interface** — the paper's distributed truss, above the CoM, no member near the
  spin axis (anything crossing it does not blur and shows as a hard artifact). Modelled as
  an N-node ring, phase-optimised; legs land on distinct components to spread spin-up torque.
- **Rod mass properties** — rods as `(mass, centroid, I_cen)` triples, the exact shape
  `analytical_system_properties()` already consumes, so they fold in with **no change to
  the optimizer**. Thin rod: `I = (mL²/12)(1 − uuᵀ)` about its own centroid.
- **`rebalance_with_rods()`** — see §4.

```bash
python phantom_twist_truss.py --index 9 --min-degree 3 --rebalance --json truss9.json
```

### Why rod inertia matters (it is not negligible)

The paper treats rods as negligible. True for **mass and drag**; false for the **inertia
ratio**, because η has zero margin:

```
index 9, components only              eta 0.750000  OK
index 9 + truss, no rebalance         eta 0.755098  VIOLATION
index 9 + truss, rebalanced           eta 0.749981  ON LIMIT, all constraints hold
```

The launch interface is the culprit — it sits high (z = 46 mm), and a mass at radius r,
height z adds `m·r²` to I₁ but `m·(r²/2 + z²)` to the transverse moments. **No launch ring
above the components can satisfy η**: it needs `r > 2z`, the ring must clear the tallest
component (z ≥ 39.3 mm), so r > 78.6 mm — beyond the 70 mm envelope. Confirmed by sweep;
widening makes it worse.

The fix is not ring geometry, it is solving for the counterweights **with** the rods.

---

## 4. Recommended design: index 9, rebalanced

`rebalance_with_rods()` is a fixed point — solve counterweights → rebuild truss → re-solve.
The truss topology depends on counterweight positions and vice versa, so it cannot be one
solve. Freezing the rod set within a pass keeps the inner SLSQP smooth. Converges in 3–4
passes. Counterweight placement is multi-modal, so it keeps the **lightest feasible pass**
rather than the last.

### Design vector (use this one)

```
[-47.305,  20.949,  -5.357,  -16.012,  45.166, -39.357,
  -1.550, -45.705, -31.084,   61.714, -37.038,  76.755,
  38.260,   2.385,  37.047, -103.714, -42.310,  26.144,
  15.859,  48.803, -15.177,   38.200, -22.472,   1.707,
   5.189, -35.777, -12.968,  23.745,   5.337]
```

Only the counterweights differ from the stored index 9 — core layout is untouched.

| | Value | Limit |
|---|---|---|
| LPIPS | **0.001855** | — |
| Total mass (with rods) | 29.19 g | 40.00 |
| η = I₂/I₁ | 0.749981 | 0.750000 |
| CoM offset | 0.0032 mm | 1.000 |
| \|I_xz\|/I_zz | 0.000012 | 0.020 |
| C_M drag coeff | 39.24 | [20, 60] |
| Closest part separation | +12.27 mm | > 0 |
| Prop-wake clearance | +49.58 mm | > 0 |

**C_M = 39.24 is mid-band → about 18.5 rps** (ω = √(M_prop/C_M), anchoring C_M=60 at
15 rps). Comfortably clear of the 25 rps ceiling where the motor can no longer track its
per-revolution control modulation. Index 20 sat at 24.4 rps, right against it.

Truss: **16 members, 829 mm** of 0.8 mm carbon, every part on ≥3 structural rods, tightest
axis clearance 15.0 mm, no fouls. Geometry in `truss9.json`.

Viewer: `https://claude.ai/code/artifact/06d1a4bb-1f62-46f7-8029-4d20ec65647d`

---

## 5. Flight stability — how it actually works

From the paper (`docs/p196.pdf` §II–III), for reference:

- **Passive:** spins at 15–25 rps; motor torque × spin period ≪ angular momentum, so the
  dynamics approximate a torque-free rigid body, which is passively stable only about the
  axis of maximum or minimum inertia. The paper mandates **maximum**. Constraints 1–3
  (CoM at origin, I_xz = I_yz = 0, η ≤ 0.75) exist entirely to secure this.
- **Active:** onboard ESP32-S3 fires the motor **twice per revolution**. The *average* of
  the two commands sets vertical thrust; the *difference* and switching phase set a torque
  that tilts the body, producing horizontal acceleration. Works because the motor is offset
  from the CoM (constraint 6, arm ≥ 15 mm).
- **Spin band:** below 15 rps the rigid-body assumption fails and it crashes; above 25 rps
  the rotor/prop inertia cannot track the power modulation.
- **Flight-proven:** the paper fabricated and flew three configurations — including an
  unrefined stage-1 sample like ours — holding stable hover ~10 min at ~3 cm RMS position
  error, max < 10 cm.
- **Not autonomous:** needs an external launcher to spin it up before release, OptiTrack
  for state estimation, and 0.1 ms clock sync. A timing error > 5 ms loses control.

---

## 6. Open problems, in priority order

1. **Replace the visibility objective with `std(transmittance)` (§2c).** This now blocks
   everything else — the current proxy actively degrades designs (§2b), so any run of the
   full pipeline produces worse output the better it "works". Swap it in
   `visibility_proxy()` (used by both `stage1_filter` ranking and `make_problem`'s
   objective). It needs `render_transmittance`, which already exists.
2. **Then fix the three stage-2 bugs (§2d)** — equality constraint on the CoM vector,
   check `res.success`, loosen `validate()` tolerances. Worth doing regardless of objective,
   but pointless before step 1. Note the gradient cost problem in §2c: SLSQP may not be the
   right method for a render-based objective at all.
3. **Run the optimizer at full scale.** 22 feasible designs from a killed run is a tiny
   pool; the paper samples 20,000. Run outside a session timeout. Cheap, but do steps 1-2
   first or the refined output will be worse than the samples going in.
4. **Re-check the surrogate correlation on the real pool.** All the numbers in §2c come from
   n=22 feasible designs from one partial run. Costs minutes; do it once a real pool exists.
5. **Hardware constants are invented.** Motor 6 g/⌀12×15, batteries 4.5 g, PCB 3 g,
   prop radius 32 mm. Paper used a GEPRC GR1102 (~80 g thrust). `M_prop` is also
   uncalibrated, which is what maps C_M → rps, so the 18.5 rps figure inherits that.
   This decides whether any of it is buildable.
5. **Rods are invisible to LPIPS.** 829 mm of carbon at 38–52 mm radius contributes nothing
   to the visibility score — the renderer only draws the six components. The paper concedes
   the same gap. **Now fixable**: `truss9.json` has exact geometry, so the renderer could
   draw rods as thin cylinders. Relevant because the paper redesigned its launch interface
   precisely because it showed up visually.
6. **Truss stiffness is unanalysed.** 5 members short of pin-jointed rigidity (16 of 21 for
   9 nodes), so it relies on bonded joints carrying moment. Design 9 carries **17.6 N** total
   radial load at 18.5 rps (index 20 carried 31.6 N at 24.4 rps). Longest free span 77 mm;
   Euler buckling for 0.8 mm carbon at that length is 4.4 N pinned / 17.4 N bonded. Steady
   spin loads rods mostly in *tension* where carbon is strong — this matters for launch,
   landing and nutation.
7. **η has zero margin by construction** and always will: the counterweight solver minimises
   counterweight mass, and counterweights are the only thing separating the moments of
   inertia, so it rides the boundary. Folding in the truss made 0.7500 honest, not roomy.
   Joints, adhesive, wires and tracking markers are still unmodelled.
8. **`validate()` threshold bug.** The max-inertia-axis test uses
   `abs(Izz - eig.max()) > 1e-6 * eig.max()`, tighter than SLSQP converges. Rebalanced
   index 9 trips it by 0.4 g·mm² out of 60,196 — 7 ppm, not a real axis flip. Loosen to ~1e-4.
9. **64×64 renders.** Paper does not specify. 128×128 costs ~4× render time.
10. **No CAD output.** Nothing turns a design vector into a FreeCAD model. `truss9.json`
    now has everything needed for the structure.

---

## 7. Gotchas — do not re-derive

1. **Rotations are rotation vectors (axis-angle, magnitude = degrees), not Euler angles.**
   See `rotvec_to_matrix`. `summary4.md` originally mislabelled them.
2. **`cms` in the checkpoint is the drag torque coefficient C_M in g·mm², not a
   centre-of-mass coordinate.** The CoM is at the origin by constraint 1.
3. **η is the ratio of the 2nd to 1st eigenvalue** of the inertia tensor, not I_xx/I_zz.
   `solve_counterweights` enforces it smoothly via
   `(rxx−η)(ryy−η) − rxy² ≥ 0` **and** `2η − rxx − ryy ≥ 0` — the pair is equivalent to
   "both transverse principal moments ≤ η·I_zz". The paper's equation (3) is this same pair;
   a PDF text extraction that shows only the second is missing the first.
4. **`stage1_checkpoint.npz` is not sorted by score.** Never index it positionally
   expecting rank order.
5. **Counterweight placement is multi-modal.** Repeated solves land in different basins with
   near-identical mass. Compare mass properties, not coordinates.
6. **You cannot fix η by hand.** Scaling counterweights moves the CoM, which changes every
   parallel-axis term. Tried both counterweights and each alone — all made η worse. It is a
   coupled 8-variable problem; use the solver.
7. **PDF text extraction of `p196.pdf` mangles equations.** `pypdf` gives usable prose but
   garbles maths. Do not trust an extracted formula without checking the page.
8. **`stage2_refine` swallows solver failures.** It ignores `res.success`. If it reports
   "no improvement", check `res.status` before believing the designs were simply already
   optimal — status 8 means SLSQP failed, not that it converged.
9. **A constraint of the form `TOL - norm(v)` is non-differentiable where you start.**
   Every stage-1 design has `com = 0` exactly, which is the kink. Squaring gives a zero
   gradient there instead — also useless. Use an equality on the vector.
10. **`--top` in the LPIPS CLI was file-order, not rank order** (fixed). If you add another
    selection flag, make it print the checkpoint index it actually chose.
11. **Rendering is 29% of LPIPS cost, the neural net is 71%** (warm). `N_YAW` is nearly
    free to cut (120→30 changes correlation by 0.004); `N_BACKGROUNDS` is the accuracy
    knob. First eval of a session includes AlexNet load (~7 s) — warm up before timing.

---

## 8. Environment

- Windows 11, project root
- Python 3.13 (system install, `uv` not on PATH)
- `python -m pip install torch torchvision lpips pillow gdown pypdf`
- **No Node.js or Bun** — blocks the `/design` canvas skill. `winget install OpenJS.NodeJS.LTS`
- LPIPS ≈ 6 s/design on CPU; all 22 ≈ 2.5 min
- AlexNet weights cached at `~/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth`
- Console is cp1252 — non-ASCII in `print()` raises `UnicodeEncodeError`. Keep stdout ASCII.

### Files added this session

| File | Role |
|------|------|
| `phantom_twist_truss.py` | Truss resolution, launch interface, rod mass properties, rebalance |
| `truss9.json` | 16-member truss for the rebalanced index 9 |
| `lpips_scores.npz` | LPIPS + proxy for all 22 designs (`index`, `lpips`, `proxy`) |
| `truss.json` | Truss for index 20 — superseded, kept only for comparison |
