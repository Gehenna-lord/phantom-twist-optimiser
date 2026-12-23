# phantom-twist-optimiser

A simulation-based layout optimiser for a **low-visibility, spinning single-propeller UAV**,
after the *Phantom Twist* design in:

> Wang, Yu, Matthews, Alexander, Kriegman, Rubenstein.
> **"Computational Design of a Low-Visibility UAV Using a Human-Aligned Perceptual Metric."**
> Northwestern University. *Robotics: Science and Systems (RSS) 2026.*
> [roboticsproceedings.org/rss22/p196.pdf](https://roboticsproceedings.org/rss22/p196.pdf)

This is an independent re-implementation for learning and experimentation. It is not the
authors' code, and the paper itself is not redistributed here. All credit for the concept,
the constraint formulation and the LPIPS visibility metric goes to the authors.

I built this with [Claude Code](https://claude.com/claude-code), Anthropic's AI coding
assistant. The session-by-session engineering notes in `docs/summary1.md` … `summary6.md`
are the handoff records from that work.

> **This is a simulation only.** Nothing here has been built or flown. The motor, battery
> and PCB values are placeholders, not real parts — see [Limitations](#limitations).

---

## What it does

Phantom Twist is a drone whose whole body spins at 15–25 revolutions per second. At that
speed the eye can't resolve individual parts: they blur into faint, translucent rings
(persistence of vision). The design problem is arranging the parts so that blur is as hard
to see as possible, while the drone stays a passively stable spinning rigid body.

The parts are one motor and propeller, two batteries, one PCB, and up to two steel
counterweights, joined by 0.8 mm carbon rods. The optimiser chooses their positions and
orientations (a 29-variable design vector) to minimise visibility, subject to the paper's
ten flight constraints:

| # | Constraint | Value |
|---|---|---|
| 1 | Centre of mass at the spin axis origin | offset ≤ 1 mm |
| 2 | Spin axis is a principal axis (I_xz = I_yz = 0) | \|I_xz\|/I_zz, \|I_yz\|/I_zz ≤ 0.02 |
| 3 | Spin about the max-inertia axis, η = I₂/I₁ | η ≤ 0.75 |
| 4 | Total mass | ≤ 40 g |
| 5 | Counterweight mass non-negative | m ≥ 0 |
| 6 | Motor arm, for steering torque | ≥ 15 mm |
| 7 | Drag-torque coefficient C_M (sets spin rate) | 20–60 g·mm² |
| 8 | Nothing in the propeller wake | clear |
| 9 | Fits in a cylinder | r ≤ 70 mm, \|z\| ≤ 55 mm |
| 10 | No overlapping parts | — |

`docs/design.md` explains each constraint in more detail.

## How the optimiser works

All geometry and mass properties are analytic (boxes, cylinders, spheres), using
numpy and scipy, so no CAD kernel runs in the loop.

**Stage 1: feasibility filtering** (`phantom_twist_optimizer_2.py`, `stage1_filter`)

1. Randomly sample a layout for the four core parts (motor, two batteries, PCB).
2. **Quick-reject** on cheap geometry: motor arm, envelope, collisions and prop wake.
   Collision tests use each part's true bounding sphere.
3. **Solve for counterweights.** With the core fixed, an 8-variable SLSQP problem finds
   the lightest two counterweights (position and mass each) that put the CoM on the axis,
   zero the inertia products, satisfy η ≤ 0.75 and stay in the envelope without collisions.
   This decomposition is the paper's key idea: balancing is well-posed once the core is
   fixed.
4. **Validate** the complete design against all ten constraints.
5. **Score** visibility with a cheap render-based surrogate: the contrast `std(T)` of the
   motion-blurred transmittance map.

**Visibility scoring** (`phantom_twist_lpips.py`): the paper's metric (eq. 11). It renders
120 yaw views per revolution, averages them into a motion-blurred image with γ = 2.2,
composites the result onto 100 MiniPlaces background photos, scores it with LPIPS
(AlexNet), and weights the scores across 10 pitch angles. This costs about 13 s per
design, so it is used to re-rank a shortlist.

The cheap surrogate in `phantom_twist_visibility.py` tracks full LPIPS closely:
**Spearman ρ = +0.912** over 22 designs, at about 150× lower cost. The paper's original
geometric proxy (swept area × radius) is *anti*-correlated with LPIPS (ρ = −0.362).

**Rod truss** (`phantom_twist_truss.py`): this builds a 0.8 mm carbon truss between
surface attachment points. Every part gets at least 3 rods, and nothing comes within
8 mm of the spin axis, since on-axis parts don't blur. A launch-interface ring is added
too. The counterweights are then **re-solved with the rods' inertia included**, because
η has zero margin and the rods alone push it over the limit.

**Stage 2: gradient refinement** (`stage2_refine`) exists but **is known not to work**.
It also optimises the old geometric proxy, which makes designs *more* visible. See
`docs/summary5.md` §2. Treat stage 1 plus LPIPS re-ranking as the working pipeline.

### Files

| File | Role |
|---|---|
| `phantom_twist_optimizer_2.py` | **Current optimiser.** Analytic, FreeCAD-free, two-stage pipeline |
| `phantom_twist_visibility.py` | Contrast surrogate `std(T)` and its validation against LPIPS |
| `phantom_twist_lpips.py` | Full paper LPIPS metric, renderer and background downloader |
| `phantom_twist_truss.py` | Rod truss, launch interface and rebalancing with rods |
| `stage1_checkpoint.npz` | 22-design stage-1 pool that Design 9 comes from |
| `lpips_scores.npz` | Full LPIPS scores for all 22 designs in that pool |
| `truss9.json` | Truss geometry and design vector for Design 9 |
| `make_viewer.py`, `viewer/template.html` | Builds the interactive HTML viewer for any truss JSON |
| `viewer/design9.html` | Pre-built Design 9 viewer, which opens in a browser |
| `runs/v3/stage1_1000_seed7.npz` | Newer 25-design pool (1000 samples, seed 7, not yet LPIPS-scored) |
| `main.py`, `phantom_twist_optimizer.py`, `phantom_twist_optimizer_1.py` | Earlier FreeCAD-based versions, kept for reference; they need FreeCAD's Python |
| `docs/` | Design notes, session summaries and FreeCAD models |

## How to run it

Requires **Python 3.13+**. PyTorch is needed only for the LPIPS scorer.

```bash
git clone https://github.com/Gehenna-lord/phantom-twist-optimiser.git
cd phantom-twist-optimiser
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install .            # numpy, scipy, torch, torchvision, lpips, pillow
```

No API keys or environment variables are needed.

**Reproduce Design 9** (rebuilds the truss and re-solves the counterweights, about 35 s):

```bash
python phantom_twist_truss.py --design stage1_checkpoint.npz --index 9 \
    --min-degree 3 --rebalance --json runs/truss9_check.json
```

**Check the visibility surrogate against the stored LPIPS scores** (about 5 s):

```bash
python phantom_twist_visibility.py --validate
```

**Run the stage-1 optimiser.** It takes about 4 s per sample, so a short run finishes in
under a minute:

```bash
python phantom_twist_optimizer_2.py --samples 20 --refine 1 --seed 7 --save runs/demo/best.npz
```

> ⚠ Always point `--save` into `runs/<something>/`. The optimiser writes
> `stage1_checkpoint.npz` **next to the `--save` path**, so saving in the repo root
> overwrites the Design 9 pool. A paper-scale run (`--samples 20000`) takes about 21 hours.

**Interactive viewer.** `viewer/design9.html` is a standalone page showing the
spinning 3D layout, the rod truss, motion blur and the constraint margins. Open it in
any browser. To rebuild it, or to build one for any other design:

```bash
# Design 9, exactly as shipped
python make_viewer.py --truss truss9.json --lpips 0.001855 --out viewer/design9.html

# any design: build its truss JSON, then the page
python phantom_twist_truss.py --design stage1_checkpoint.npz --index 4 \
    --min-degree 3 --rebalance --json runs/truss4.json
python make_viewer.py --truss runs/truss4.json --out runs/design4.html
```

`make_viewer.py` recomputes every number on the page from the design vector and rods,
using the optimiser's own functions. The LPIPS value is looked up in `lpips_scores.npz`
unless you pass `--lpips`.

**Full LPIPS scoring** needs the background images, which are downloaded and not
redistributed here:

```bash
pip install ".[data]"                                  # adds gdown
python phantom_twist_lpips.py --download-backgrounds   # ~460 MB MiniPlaces archive -> 100 images
python phantom_twist_lpips.py --design stage1_checkpoint.npz --top 22
python phantom_twist_lpips.py --test-render            # renderer sanity check, no backgrounds needed
```

The first LPIPS run also downloads the AlexNet weights through `torchvision`.

## Results: Design 9

Design 9 is **index 9 of the 22-design pool in `stage1_checkpoint.npz`**. It is the
**best of the 22 by full LPIPS**. After the rod truss is added and the counterweights
are re-solved, every constraint still holds.

| | Value | Limit |
|---|---|---|
| LPIPS visibility (lower is less visible) | **0.001855** (0.001872 before rebalancing) | rank 1 of 22 |
| Total mass, including rods | 29.19 g | ≤ 40 g |
| η = I₂/I₁ | 0.74998 | ≤ 0.75 (**on the limit**) |
| CoM offset | 0.003 mm | ≤ 1 mm |
| \|I_xz\|/I_zz | 0.000012 | ≤ 0.02 |
| Drag-torque coefficient C_M | 39.24 g·mm² (≈ 18.5 rps) | 20–60 |
| Closest part separation (beyond the 2 mm clearance) | +19.79 mm | > 0 |
| Prop-wake clearance | +52.74 mm | > 0 |
| Truss | 16 rods, about 830 mm of 0.8 mm carbon, ≥ 3 rods per part, 15 mm axis clearance | — |

Other 22-design LPIPS ranks for comparison: index 4 scores 0.002331 (2nd) and index 3
scores 0.002364 (3rd). The design the old geometric proxy liked best ranked 20th.

The rebalance is a multi-start, fixed-point solve, so reruns land on slightly different
counterweight positions. A clean-install rerun gave 29.19 g, η = 0.749994 and C_M = 39.25.
`docs/summary5.md` quotes +12.27 mm separation and +49.58 mm wake clearance for the same
design. Those figures were measured with the old, over-conservative bounding sphere,
fixed in session 6 (`docs/summary6.md` §2). The values above come from the current code.
The rebalanced design vector and the full truss are in `truss9.json`.

## Limitations

- **It is a simulation.** No design here has been fabricated or flown. Every result is
  a model prediction.
- **Hardware values are placeholders, not real parts.** The motor (6 g, Ø12 × 15 mm),
  batteries (4.5 g, 20 × 10 × 4 mm) and PCB (3 g, 25 × 20 × 1.6 mm) are invented. The
  **propeller radius (32 mm) is a guess**, and the wake constraint depends entirely on it.
  The propeller torque constant `M_prop` that sets the C_M band is uncalibrated. Treat
  every result as conditional on these numbers until they come from real datasheets and
  measurements.
- **η sits exactly on its limit.** Every design from this pipeline has zero stability
  margin on η, so small build errors would violate it.
- **The visibility model is simplified.** Rods don't appear in the LPIPS renders. Scores
  are relative rankings within this model, not a measured human detection rate.
- **The truss is not structurally analysed.** As a pin-jointed frame it is 5 members short
  of rigid, so it relies on bonded joints. Stiffness and vibration are not modelled.
- **Stage 2 is broken** and optimises the wrong objective (see above).
- **The pools are small.** Design 9 is best of 22. Stage-1 yield is about 2.5%, and the
  newer 25-design pool hasn't been LPIPS-scored.
- **There is no CAD or fabrication output** from the current optimiser.
- Flying the real drone also needs, per the paper, an external spin-up launcher, motion
  capture for state estimation, and tight clock sync. None of that is here.

## Licence

[MIT](LICENSE) © 2026 Simon Belous. This covers the code in this repository only. The paper,
LPIPS and the MiniPlaces images keep their own terms.

## Acknowledgements

- **Wang, Yu, Matthews, Alexander, Kriegman and Rubenstein (Northwestern University)**, for
  *"Computational Design of a Low-Visibility UAV Using a Human-Aligned Perceptual Metric"*,
  RSS 2026. This project follows their constraint set, two-stage pipeline and LPIPS
  visibility metric.
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity) (Zhang et al.) and the
  MiniPlaces / Places dataset (MIT CSAIL) for the background images, which are downloaded
  and not included.
- Built with [Claude Code](https://claude.com/claude-code).
