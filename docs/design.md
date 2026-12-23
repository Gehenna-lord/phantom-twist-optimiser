# Phantom Twist — Design Objectives & Optimization Process

Reference: Wang, Yu, Matthews, Alexander, Kriegman, Rubenstein. "Computational Design of a Low-Visibility UAV Using a Human-Aligned Perceptual Metric." RSS 2026.

---

## What is Phantom Twist?

A single-propeller drone that spins its entire body at 15–25 revolutions per second. At that speed, the human eye can't resolve individual components — they blur into a faint, translucent smear (persistence of vision). The design problem is arranging the components so that smear is as invisible as possible while the drone still flies stably.

Components: one brushless motor + propeller, two batteries, one control PCB, and up to two steel counterweights, connected by 0.8 mm carbon fiber rods.

---

## Design Objectives

### Primary objective: minimize visibility

When spinning, each component sweeps out a ring (annulus). The goal is to make those rings as faint and transparent as possible from every viewing angle. Components far from the spin axis sweep larger, more visible rings. Components whose projected silhouettes overlap create darker, more opaque bands. The ideal layout spreads components at different heights and angles so nothing stacks up.

The paper measures visibility using LPIPS (a neural-network perceptual similarity metric): render 120 views of the drone per revolution, average them into a motion-blurred image, composite onto 100 real-world backgrounds, and measure how different the result looks from the clean background. Lower score = less visible. Our code currently uses a simpler geometric proxy (projected area × radial distance) as a stand-in.

### Hard constraints: the drone must actually fly

Ten constraints must all be satisfied, or the drone crashes. They fall into three groups:

**Mass and inertia (constraints 1–5):**

| # | Constraint | What it means | Value |
|---|-----------|---------------|-------|
| 1 | Center of mass at origin | The drone must be balanced — CoM at the geometric center | offset < 1 mm |
| 2 | Principal axis alignment | The spin axis (Z) must be a principal axis of inertia: Ixz = Iyz = 0 | \|Ixz/Izz\|, \|Iyz/Izz\| < 0.02 |
| 3 | Rotational stability (eta) | The ratio of the two largest moments of inertia η = I₂/I₁ ≤ 0.75. Too close to 1.0 and the spin axis wobbles; too low and the drone looks like a flat disc from the side | η ≤ 0.75 |
| 4 | Total mass | Must be under half the motor's max thrust for full control authority | ≤ 40 g |
| 5 | Counterweight feasibility | Counterweight masses can't be negative | m ≥ 0 |

**Control and aerodynamics (constraints 6–8):**

| # | Constraint | What it means | Value |
|---|-----------|---------------|-------|
| 6 | Motor arm length | The motor must be far enough from center to generate steering torque | ≥ 15 mm |
| 7* | Spin rate range | Drag torque coefficient CM must land in a band that gives 15–25 rps spin rate | CM ∈ [20, 60] g·mm² |
| 8 | Wake clearance | Nothing can sit in the propeller's downstream airflow or it blocks thrust | clear of prop disc + wake |

**Geometry (constraints 9–10):**

| # | Constraint | What it means | Value |
|---|-----------|---------------|-------|
| 9 | Compact volume | Everything fits inside a cylinder | radius ≤ 70 mm, height ≤ 110 mm |
| 10 | No overlaps | Physical components can't occupy the same space | zero intersection volume |

### Secondary objective: minimize counterweight mass

Counterweights exist only to satisfy the inertia constraints. They add dead weight and visual bulk. The optimizer finds the lightest counterweights that balance the design.

---

## Optimization Process (Step by Step)

The pipeline has two stages, matching the paper's approach.

### Stage 1: Find feasible designs (brute-force search + counterweight solving)

**Goal:** Generate a large pool of designs that satisfy all 10 constraints.

```
For each of ~20,000 random samples:

  1. SAMPLE a random layout for the 4 core components
     - Place motor, two batteries, and PCB at random positions
       and orientations inside the bounding cylinder
     - Counterweights are NOT placed yet

  2. QUICK-REJECT on geometry (fast, no math)
     - Motor arm too short? → reject
     - Anything outside the bounding cylinder? → reject
     - Components overlapping? → reject
     - Anything in the propeller wake? → reject
     ~60-70% of samples are rejected here

  3. SOLVE for counterweights (the key decomposition)
     - Given the fixed core layout, find counterweight positions
       and masses that:
         • Put the center of mass at the origin (constraint 1)
         • Zero out the off-diagonal inertia products (constraint 2)
         • Keep eta ≤ 0.75 (constraint 3)
         • Stay under 40 g total (constraint 4)
         • Fit inside the bounding cylinder (constraint 9)
         • Don't collide with core components (constraint 10)
     - Objective: minimize total counterweight mass
     - This is a small problem (8 variables) solved with SLSQP
     - Uses pure math (no FreeCAD) for speed — the inertia of a
       sphere is known analytically
     - Tries 6 random starting guesses to avoid local minima

  4. FULL VALIDATE the complete design
     - Rebuild the FreeCAD model with all 6 components
     - Check ALL 10 constraints using exact geometry
     - Compute drag torque coefficient CM (constraint 7*)
     - Check for exact boolean intersections (constraint 10)
     - If any constraint fails → discard

  5. SCORE with visibility proxy
     - Components far from the axis with large cross-sections
       score worse
     - Store the design and its score

Result: a pool of fully feasible designs, sorted by visibility score.
```

### Stage 2: Refine the best designs (gradient-based optimization)

**Goal:** Take the best ~500 feasible designs and fine-tune them to minimize visibility.

```
For each of the top 500 designs from Stage 1:

  1. START from the feasible design as initial guess

  2. RUN SLSQP optimizer (up to 1000 iterations)
     - Objective: minimize visibility proxy
     - Subject to ALL 10 constraints (enforced as smooth
       inequality constraints)
     - Adjusts all 29 design variables simultaneously:
         • 3 positions + 3 rotations for each battery and PCB (18)
         • 3 positions for motor (3)
         • 3 positions + 1 mass for each counterweight (8)

  3. VALIDATE the result
     - If optimization broke a constraint, keep the original
       feasible design instead
     - Otherwise, keep the improved design

Result: the single best design with lowest visibility score
that passes all constraints.
```

### After optimization

- **Connect components with rods:** A truss of 0.8 mm carbon fiber rods links components to each other (not through a central hub — anything on the spin axis doesn't blur and shows up as a hard artifact).
- **Save the FreeCAD model** for inspection and fabrication.

---

## Why two stages?

Asking a single optimizer to simultaneously discover where to put counterweights AND balance the inertia AND minimize visibility is extremely hard — most random starting points lead nowhere. The paper's insight is to decompose:

1. **Stage 1 solves the hard feasibility problem** by separating counterweight placement (a well-posed 8-variable sub-problem) from core layout sampling (random search). This reliably produces thousands of feasible designs.

2. **Stage 2 solves the easy refinement problem** — starting from a known-feasible point, SLSQP just needs to nudge things around to reduce visibility without breaking constraints.

---

## Current limitations

- **Visibility proxy is geometric, not perceptual.** The real metric (LPIPS) requires rendering + neural network evaluation. The proxy ranks designs by projected area × radial distance, which captures the right direction but misses subtleties like overlapping swept volumes, viewing-angle dependence, and gamma-corrected motion blur.
- **Hardware constants are placeholders.** Motor, battery, and PCB dimensions/masses need real datasheet values. The propeller radius (32 mm) is a guess — the wake constraint depends on it.
- **Mprop is uncalibrated.** The CM ∈ [20, 60] range assumes the paper's motor/prop combination. A different motor changes this band.
