# Session 6 Handoff Summary

Picks up from `summary5.md`. Read that for the LPIPS/contrast surrogate findings,
the stage-2 analysis, and the truss work.

**Start here.** This is the current state of the project.

---

## 0. TL;DR

- The alarming `feasible=0` in `runs/v2/stage1.log` is **a stale artifact of
  pre-fix code**, not current behaviour. Stage 1 never regressed.
- Stage-1 yield was always ~1%, and the cause is now found: **`aabb_bsphere`
  is not the bounding sphere of a shape**, it is the bounding sphere of the
  shape's rotated axis-aligned box. It inflated every component and shrank the
  feasible region at every stage.
- Fixed, at identical cost. Confirmed over 1000 samples at seed 7:
  **`validate()` pass rate 8% -> 74%**, **zero** geometry/inertia false
  rejections (was 23 per 200), yield 1.00% -> 2.50%. Designs also came out
  better on the contrast surrogate and ~21% lighter. See section 5 for what
  is and is not statistically established.
- New pool: **`runs/v3/stage1_1000_seed7.npz`, 25 feasible designs** — larger
  and better characterised than the 22 that summary4/5 were built on. Not yet
  LPIPS-scored.
- `solve_counterweights` is **99.9% of stage-1 runtime**. Nothing else matters
  for performance, including `contrast_score` (0.1%).
- The dominant loss channel (`cwfail`) is **genuine infeasibility, not solver
  failure** — 116 of 120 layouts yield nothing in 18 starts. So `n_starts` should
  come **down** (yield per unit compute falls as you search harder), and the real
  yield lever is `sample_core_layout`. See section 6b.

---

## 1. There was no regression

`runs/v2/stage1.log` ends at:

```
[   500/20000]  feasible=0  rej=268  cwfail=183  valfail=48  | 53 min elapsed, ETA 2082 min
```

This was read as a regression against session 4's 22 feasible designs. It is not.
File-timestamp forensics settles the sequence:

| Time (2026-08-30) | Event |
|---|---|
| 16:09 | `summary5.md` written |
| 16:17 | `phantom_twist_visibility.py` created (contrast surrogate) |
| 16:42 | `stage1_checkpoint_session4_22designs.npz` saved (byte-identical backup of `stage1_checkpoint.npz`) |
| ~16:46 | 20k run launched |
| 17:39 | last log write: 500 samples, 0 feasible |
| 18:02 | run killed; `validate()` tolerance fix applied (`SOLVER_REL`, `AXIS_TOL`); module imported once |
| — | never re-run |

The 18:02 edit **postdates** the failing run. Open problem #8 from `summary5.md`
was fixed in that edit and the session ended before anything re-ran. The log
records the behaviour of code that no longer exists.

Verified empirically: current code at **200 samples, seed 7 -> 2 feasible**,
exactly reproducing session 2's documented *"200-sample run with seed=7 found 2
feasible designs in 468.8s"*.

Also note: summary4's "22 feasible from a 10-minute run" is misleading. Checkpoints
are written every 500 samples, so that run completed **at least 500 samples**, not
~300. Baseline yield has always been ~1-4%; there was never a healthy rate to
regress from.

---

## 2. Root cause of low yield: `aabb_bsphere` is the wrong quantity

```python
def aabb_bsphere(aabb_half):
    return float(np.linalg.norm(aabb_half))
```

This is the bounding sphere of an **axis-aligned box**. For a rotated component,
`aabb_half` is the *rotated AABB*, which is strictly larger than the shape. The
value is exact only for an unrotated box.

`summary2.md` recorded this as verified: *"Bounding sphere: `norm(aabb_half)` =
`0.5*sqrt(XLength^2 + YLength^2 + ZLength^2)` — matches FreeCAD BoundBox."* It does
match FreeCAD's BoundBox — but BoundBox is the axis-aligned box, not the shape, so
the check confirmed the wrong quantity.

Measured inflation (20,000 random orientations):

| Component | True bounding sphere | `aabb_bsphere` | Mean | Worst |
|---|---|---|---|---|
| Counterweight sphere, 5.5 g | 5.50 mm | 9.52 mm | **+73.2%** | +73.2% |
| Battery 20x10x4 | 11.36 mm | 15.03 mm | **+32.3%** | +46.0% |
| PCB 25x20x1.6 | 16.03 mm | 20.73 mm | **+29.3%** | +44.0% |
| Motor cyl. d12x15 | 9.61 mm | 11.33 mm | +17.9% | +17.9% |

For a sphere the error is exactly `sqrt(3)`, because `parse_layout` sets
`aabb_half = [r, r, r]` and `norm([r,r,r]) = r*sqrt(3)`.

Consequences, by call site:

- `quick_reject_core` — pairwise collision and prop-wake tests, so samples were
  rejected before ever reaching the solver.
- `extract_core_data` -> `core_bounds` -> the solver's own `ineq_sep`. **This is
  the important one**: the counterweight solver was asked to place spheres in a
  space artificially shrunk by up to ~5 mm per core part, which is a large part of
  the ~75-95% `cwfail` rate.
- `wake_margins` and `validate()`'s collision loop — false rejections at the
  final check. Two 5.5 g counterweights were held **19.05 mm** apart when they
  physically touch at **11.00 mm**.
- `envelope_margins` used an AABB-corner formula for spheres too, overstating
  radial extent by ~2.3 mm.

### Why the fix is safe

`summary1.md` lesson 5 records that bounding-sphere separation was a *deliberate*
smooth replacement for boolean intersection, with "exact boolean retained as a
final validator only". But the analytical rewrite dropped FreeCAD, so **there is no
exact check left anywhere** — `validate()` uses the proxy as the final word and the
conservatism is never relieved.

The true bounding sphere is still a conservative proxy (a sphere circumscribing the
part) and is equally smooth. It is a **strictly tighter bound, not a weaker one**.
This removes a gratuitous margin, not a safety margin.

---

## 3. Second bug: the acceptance gate did not match `validate()`

`solve_counterweights` accepted solutions far outside what `validate()` allows:

| Check | Solver accepted | `validate()` requires |
|---|---|---|
| CoM offset | 2.0 mm (`COM_TOL_MM * 2`) | 1.0 mm |
| Total mass | 40.1 g (`LIMIT + 0.1`) | 40.0 g |
| Products of inertia | 3x tolerance | 1x |
| eta | **never checked** | <= 0.75 |

Observed valfails landed exactly in those gaps: CoM at 1.42/1.62/1.82/1.90 mm,
products at 0.0256-0.0384, eta at 0.764-0.883.

**The mechanism is worse than a leak.** The objective is *minimum counterweight
mass*, and an under-balanced design is a *lighter* one. So among the 6 random
starts, a cheap invalid candidate systematically **beats** a valid heavier one.
The loose gate did not merely admit bad solutions, it preferred them.

Fixed: the gate now mirrors `validate()` exactly, adds the missing eta and
max-inertia-axis checks, and verifies SLSQP actually satisfied its own
`ineq_envelope` / `ineq_sep` / `ineq_wake`.

**Measured on its own, this changed yield by nothing** (2 -> 2 at seed 7); it moved
20 designs from `valfail` to `cwfail`. It is a correctness and accounting fix. The
yield gain came from section 2.

---

## 4. Measured results (200 samples, seed 7)

|  | baseline | tight gate only | **both fixes** |
|---|---|---|---|
| feasible | 2 | 2 | **4** |
| rej | 104 | 104 | 98 |
| cwfail | 71 | 91 | 97 |
| valfail | 23 | 3 | **1** |
| s/sample | 3.840 | 3.875 | 3.865 |

The one surviving valfail is a genuine constraint failure (`CM 10.92` outside the
[20,60] spin-rate band), not a geometry artifact.

Design quality also improved — **all four fixed designs beat both baseline designs
on contrast, with no overlap**:

| | baseline (n=2) | fixed (n=4) |
|---|---|---|
| contrast | 0.0608, 0.0684 | 0.0471, 0.0512, 0.0518, 0.0531 |
| mean contrast | 0.0646 | **0.0508** (-21%) |
| mean mass | 32.45 g | **25.73 g** (-21%) |

Expected, given section 2: the minimum-mass solver had been confined to the few
layouts surviving an over-inflated collision test, so it returned heavier,
worse-spread solutions.

**Statistical caveat:** 4 events vs 2 is underpowered on its own (overlapping
Poisson CIs). What makes it trustworthy is that the mechanism is proven rather than
inferred, and that the 23 -> 1 collapse in false rejections is not a small-numbers
effect. See section 5 for the larger confirmation run.

---

## 5. 1000-sample confirmation run

Run with the patched code at seed 7, via `scratchpad/run_confirm.py`, writing
`runs/v3/stage1_1000_seed7.npz` and `runs/v3_confirm.log`. The first 200 samples
reproduce the experiment exactly (first feasible at sample 15,
contrast=0.047112, mass=21.58, CM=25.03), confirming the shipped edits match the
validated prototype.

```
feasible = 25   (2.50% yield)
rej=445  cwfail=521  valfail=9
total 4239.0 s (70.6 min)   4.239 s/sample
solve_counterweights: 4233.7 s (99.9%) over 555 calls, 7.628 s/call
valfail first-listed violations: {'(7*)': 9}
contrast: min=0.039330 mean=0.052535 max=0.075200
mass:     min=19.21  mean=25.36  max=37.73 g
```

### The decisive number is the `validate()` pass rate

|  | baseline (200 samples) | patched (1000 samples) |
|---|---|---|
| reached `validate()` | 25 | 34 |
| **passed `validate()`** | **2 (8.0%)** | **25 (73.5%)** |
| geometry / inertia valfails | 23 | **0** |
| CM-band valfails | 0 | 9 |
| overall yield | 1.00% | **2.50%** |

**Zero geometry or inertia rejections in 1000 samples**, against 23 in 200 before.
Fisher exact on the pass rate (2/25 vs 25/34) gives p < 1e-6. This is the result
that is not small-sample noise, and it is the direct signature of section 2: the
feasible region `validate()` enforces now matches the one the solver searches.

### What the yield number can and cannot claim

Yield went 1.00% -> 2.50%, consistent across two independent patched runs
(4/200 = 2.0%, 25/1000 = 2.5%). But the **baseline** rests on only 2 events in
200 samples, so an exact Poisson test of 2/200 vs 25/1000 gives **p ~ 0.15** —
the rate ratio is not statistically significant on its own, because the baseline
is thin, not because the effect is weak.

Do not quote "2.5x yield" as an established figure. The defensible claims are:
(a) geometry false rejections are eliminated (decisive), (b) the `validate()`
pass rate rose from 8% to 74% (decisive), (c) yield roughly doubled (consistent
across runs, mechanistically explained, but underpowered against a 2-event
baseline). A 1000-sample run of the *pre-fix* code would settle (c) and costs
~70 min if anyone wants the number.

### Side effect worth knowing

The tighter acceptance gate makes `solve_counterweights` return `None` more often:
success rate fell from 25/96 (26%) to 34/555 (6.1%). It rejects internally what it
used to emit for `validate()` to catch. Net yield still rose 2.5x, so this is a
good trade, but it means **`cwfail` is now the dominant loss channel**. Section 6b
measures what that channel actually is: genuine infeasibility, not solver failure.

### The only remaining rejection mode points at the hardware constants

All 9 surviving valfails are constraint (7*), the drag-torque coefficient C_M
falling outside [20, 60] g*mm^2. That band is set by `M_prop`, which
`summary5.md` records as uncalibrated, and by `PROP_RADIUS_MM = 32.0`, which is an
explicit guess. So the last filter still discarding designs is governed entirely
by invented numbers — see section 7 item 2.

### Pool

`runs/v3/stage1_1000_seed7.npz` holds 25 feasible designs (`scores` are contrast
values ~0.04-0.08, **not** proxy values — see gotcha 7). Best contrast 0.039330 at
19-22 g. This is already a larger and better-characterised pool than the 22 designs
everything in summary4/5 was based on, but it has **not** been LPIPS-scored.

---

## 6. Performance: it is all one function

Per-phase timing, 200 samples, seed 7:

```
quick_reject            0.09 s  (  0.0%)  n=200
solve_counterweights  767.35 s  ( 99.9%)  n=96    <- 7.99 s/call
validate                0.05 s  (  0.0%)  n=25
contrast_score          0.48 s  (  0.1%)  n=2
```

- **`contrast_score` is not a performance problem.** 0.1% of runtime. The
  concern in `summary5.md` section 2c about render cost does not apply to
  stage-1 ranking (it still applies to using it as a stage-2 *objective*, where
  finite-difference gradients over 29 variables dominate).
- **No early exit.** `solve_counterweights` always runs all 6 SLSQP starts, even
  after finding a good solution, and the ~95% of calls that fail burn the full
  budget to return `None`.
- **It is ~1.64x slower per call than session 2** for provably identical work
  (same seed, same 96 calls: 768 s vs the documented 468.8 s). Nothing in the
  algorithm changed, so this is environmental — a scipy upgrade between 8/25 and
  8/30 is the obvious suspect. **Not investigated.**

Cheapest known win: `eq_products` and `ineq_eta` each call
`analytical_system_properties` independently, so with SLSQP's numerical Jacobian
over 8 variables the same system properties are recomputed ~18x per iteration.
Caching on the design vector should roughly halve stage-1 runtime with no
behavioural change.

At 3.87 s/sample a 20k run is **~21 hours**.

---

## 6b. cwfail is genuine infeasibility, not solver failure (measured)

After the fix, `cwfail` became the dominant loss channel (521 of 555 calls). The
question that matters is whether those layouts have no valid counterweight
placement, or whether SLSQP simply failed to find one in 6 random starts. Measured
directly: 120 layouts past `quick_reject` (seed 7), 18 single starts each,
reconstructing every `n_starts` from 1 to 18 offline.

Method note: calling the shipped `solve_counterweights` with `n_starts=1`
repeatedly against the **same** rng object draws the identical start sequence to
one `n_starts=N` call, so one pass yields the whole curve with no code modified.
Script: `scratchpad/sweep2.py` (checkpoints one JSONL record per layout).

```
per-layout count of VALID starts (out of 18):
   0 valid :  116 layouts   (96.7%)
   2 valid :    2 layouts
   8 valid :    1 layout
  12 valid :    1 layout
  -> 4 of 120 layouts (3.3%) had any valid start
```

**Sharply bimodal.** There is no population of layouts sitting at 1-2 successes out
of 18 -- which is the signature that a 6-start budget would have been missing
designs. 116 of 120 layouts are simply unbalanceable.

| n_starts | feasible | start-units | designs per 1000 start-units |
|---|---|---|---|
| 1 | 1 | 120 | **8.3** |
| 2 | 2 | 240 | **8.3** |
| 6 | 3 | 720 | 4.2 |
| 18 | 4 | 2160 | 1.9 |

Going 6 -> 18 starts costs 3x the compute for 1.33x the designs (the one extra
first appeared at k=14). **Yield per unit of solver work falls as you search
harder.**

### Consequences

1. **`n_starts` should come DOWN, not up.** At `n_starts=2` you lose ~1 design in 3
   but process 3x the layouts per hour -- roughly 2x more designs per hour. Since
   `solve_counterweights` is 99.9% of runtime, compute is better spent on a fresh
   layout than on retrying a hopeless one. Not yet applied; `n_starts=6` is still
   hardcoded in `stage1_filter`.
2. **The real yield lever is `sample_core_layout`, not the solver.** 96.7% of
   quick-reject survivors cannot be balanced by two counterweights under 40 g.
   Biasing the sampler toward layouts whose inertia structure is fixable would beat
   any amount of solver tuning. This is now the most promising unexplored direction
   for stage 1.
3. Early exit on first valid start is **not** worth much by itself -- the layouts
   that succeed tend to succeed on many starts (2, 2, 8, 12), and the 96.7% that
   fail have nothing to exit early from.

### Two incidental confirmations

- **The acceptance-gate fix is clean**: `solver_ok` equals `feasible` at every k
  (1/1, 2/2, 3/3, 4/4). Every placement the patched solver returned passed
  `validate()`.
- **The C_M non-monotonicity did not materialise.** C_M is not in the solver's
  gate, so a lighter placement found by a later start can in principle fall outside
  [20,60] where a heavier one sat inside. It happened **zero** times in 120
  layouts. Real in principle, not worth engineering around yet.

---

## 7. What is still broken (unchanged from summary5)

1. **Stage 2 still does not work and still optimises the wrong thing.** None of
   the three bugs in `summary5.md` section 2d have been fixed. Do not fix the
   solver before replacing the objective — see that section.
2. **Hardware constants are still invented.** Motor 6 g / d12x15, batteries 4.5 g,
   PCB 3 g, **prop radius 32 mm is an explicit guess**, `M_prop` uncalibrated.
   Constraint 8 (wake) is defined entirely by that guessed radius, and every
   feasible design in every pool was filtered against it. This decides whether any
   of it is buildable, and it is cheap to settle — do it **before** paying for a
   20k run.
3. **Rods are invisible to LPIPS**; **truss stiffness unanalysed**; **no CAD
   output**. See `summary5.md` section 6.

---

## 8. Gotchas — do not re-derive

1. **`aabb_bsphere(comp['aabb_half'])` is not a component's bounding sphere.** Use
   `bounding_sphere(comp)`. The old function is kept only because
   `phantom_twist_truss.py` imports it.
2. **`phantom_twist_truss.py` line ~116 still uses `aabb_bsphere`** for rod-fouling
   checks. Left alone deliberately: changing it alters truss routing and would
   invalidate `truss9.json`, which was not re-validated this session.
3. **`runs/v2/stage1.log` is pre-fix output.** Do not treat it as current
   behaviour.
4. **`run_pipeline()` overwrites `stage1_checkpoint.npz`** (the 22-design pool
   summary4/5 depend on) and runs the broken stage 2. Call `stage1_filter`
   directly, or point `--save` elsewhere.
5. **Checkpoints are written every 500 samples**, so a checkpoint's existence
   implies >= 500 samples were processed.
6. **`stage1_checkpoint.npz` and `stage1_checkpoint_session4_22designs.npz` are
   byte-identical** (md5 `79857c26499d`). The latter is a safety copy, not a
   second dataset.
7. **Stored `scores` in `stage1_checkpoint.npz` are old geometric-proxy values
   (~2000-3000), not contrast values (~0.05).** Anything reading a checkpoint must
   not assume scale.
8. A bash heredoc containing this project's code is fragile on this machine; write
   scratch scripts with a file-write tool rather than `<<EOF`.

---

## 9. Files changed this session

| File | Change |
|---|---|
| `phantom_twist_optimizer_2.py` | Added `box_bsphere`, `cylinder_bsphere`, `bounding_sphere`; converted all 7 collision/wake/separation call sites; sphere-exact `envelope_margins`; tightened `solve_counterweights` acceptance gate |
| `docs/summary6.md` | This file |
| `runs/v3/`, `runs/v3_confirm.log` | 1000-sample confirmation run output |

Backup of the pre-edit optimizer is in the session scratchpad as
`phantom_twist_optimizer_2.py.bak`.

`aabb_bsphere` itself is unchanged (now documented as AABB-only).

---

## 10. Environment

- Windows 11, project root
- Python 3.13 (system install, `uv` not on PATH)
- Git repo exists but **has no commits** — `git log` fails with
  "does not have any commits yet". There is no history to bisect; PyCharm local
  history holds only 2026-08-15 data. Consider an initial commit.
- Console is cp1252 — keep stdout ASCII.
- Stage-1 run: `python scratchpad/run_confirm.py 1000 7` (or `stage1_filter`
  directly). Avoid `run_pipeline` until stage 2 is fixed.
