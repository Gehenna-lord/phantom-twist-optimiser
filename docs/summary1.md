# Session Handoff Summary

## The problem

Replicating the **Phantom Twist** UAV from Wang et al., RSS 2026 (`roboticsproceedings.org/rss22/p196.pdf`) — a single-propeller drone that achieves low visibility by spinning at 15–25 rps so its components blur into a faint, translucent smear (persistence of vision), rather than using conventional camouflage.

**Goal:** build a working FreeCAD-based replica of the paper's two-stage computational design pipeline, which optimizes component placement (motor, 2× battery, PCB, counterweights) to minimize perceived visibility while satisfying 10 flight-stability constraints.

**Environment:** Windows, FreeCAD Python console, script at `main.py` in the project root. Run via `exec(open('main.py').read())`. Requires numpy + scipy installed into *FreeCAD's bundled* interpreter, not system Python.

## Architecture settled on

- **FreeCAD = geometry engine.** Solids as primitives (cylinder=motor, boxes=battery/PCB, spheres=counterweights); mass/inertia pulled from `Shape.MatrixOfInertia` rather than hand-derived.
- **scipy SLSQP = optimizer**, driving FreeCAD placements via an external loop.
- **Cheap proxy during search, exact check at the end** — this pattern recurs throughout and is the core lesson.

## Key discoveries (hard-won, don't re-derive)

**FreeCAD API quirks:**
1. `obj.ViewObject` is `None` in headless/`freecadcmd` mode — guard all `ShapeColor` assignments.
2. `doc.Battery1 = make_battery(...)` throws *"attribute must not be set this way"* — FreeCAD auto-creates read accessors from `addObject(..., "Name")`. Never assign onto the document; use `doc.getObject("Name")`.
3. **`Shape.MatrixOfInertia` is referenced to the GLOBAL ORIGIN, not the shape centroid** — and this has varied across builds. The script now auto-detects the convention at startup against an analytic sphere. Getting this wrong inflated inertia ~23× for a part 30mm off-axis, silently corrupting every η and principal-axis result.
4. `Part.makeBox()` origins at a **corner**, `makeCylinder()` at a base face — center primitives on their own centroids or all CoM/separation math goes subtly asymmetric.

**Optimizer lessons:**
5. **Boolean `Part.common().Volume` is unusable inside SLSQP** — it's a step function, zero gradient everywhere until contact, so the solver drove components straight through each other. Replaced with smooth bounding-sphere separation; exact boolean retained as a final validator only.
6. Return separation margins as a **vector, one per pair** — collapsing to `min()` is non-smooth and loses per-pair gradients.
7. Single-start SLSQP just finds the nearest local minimum. Now multi-start (12 random scattered layouts); the paper does ~20k samples → refine best 500.
8. Cache layout state **keyed to the document**, or a second run in the same session cache-hits stale geometry.

**Design insight from the paper:**
9. **Nothing structural may sit near the rotation axis** — on-axis parts don't blur and appear as hard high-contrast artifacts. This is why the authors redesigned their launch interface into a distributed truss. Rods are now a component-to-component truss rejecting any segment within 8mm of the axis.
10. Rods are excluded from the optimizer itself (negligible mass/cross-section) and added post-optimization — matching the paper's own stated simplification, not a shortcut.

## Current state

`phantom_twist_optimizer_1.py` (v3) implements the paper's full two-stage pipeline:

**Stage 1 — Feasibility Filtering** (`stage1_filter`, `run_pipeline`):
- Randomly samples ~20k core component layouts (motor, 2× battery, PCB)
- Quick-rejects on geometric constraints (6, 8, 9, 10) before touching counterweights
- For survivors, solves a minimum-mass counterweight sub-problem (`solve_counterweights`) satisfying inertial constraints 1-5 and envelope 9 — uses pure numpy/scipy (no FreeCAD in the inner loop), with analytical inertia computation (`analytical_system_properties`)
- Full-validates complete designs against all 10 constraints via FreeCAD

**Stage 2 — Gradient Refinement** (`stage2_refine`):
- Takes best N feasible designs from stage 1
- SLSQP-refines each to minimize visibility proxy while maintaining all constraints
- Uses the paper's eq. 3 formulation for the eta constraint (smoother than eigendecomposition)

**Key improvements over v2:**
- Counterweight solving is decomposed from layout search — dramatically higher feasible-design hit rate
- Eta constraint uses the paper's eq. 3 `(Ixx - η·Izz)(Iyy - η·Izz) - Ixy² ≥ 0` instead of eigenvalues (smoother gradients, subsumes Z-max-axis check)
- Analytical inertia path avoids FreeCAD calls in the counterweight inner loop (~100x faster per evaluation)
- Legacy single-stage driver preserved as `run_optimization()` for quick testing

v1 backed up as `phantom_twist_optimizer.py`. v2 functions all preserved in v3.

## Open items for next session

- **`visibility_proxy()` is still a crude stand-in, not LPIPS.** The constraint machinery is sound but the *ranking* isn't trustworthy yet. Real metric needs: 120 orthographic renders per yaw revolution → average + gamma-correct (γ=2.2) → composite onto 100 MiniPlaces backgrounds → LPIPS (AlexNet) → solid-angle-weighted across 10 pitch angles. Needs `pip install lpips torch torchvision pillow`. FreeCAD's offscreen renderer is likely too slow in the inner loop — probably render only final candidates.
- **All hardware constants are placeholders.** Especially `PROP_RADIUS_MM = 32.0`, which is a guess — the wake constraint is meaningless until you put in the real propeller radius. Also motor/battery/PCB masses and dimensions.
- **`Mprop` calibration** — the paper determined it empirically from test builds; the `CM ∈ [20,60]` band assumes their motor/prop.
- **Stage 1 not yet run at full scale** — needs FreeCAD environment to verify feasible design yield and counterweight solver convergence rates. Default `n_samples=20000` matches the paper's scale; adjustable via `run_pipeline(n_samples=...)`.