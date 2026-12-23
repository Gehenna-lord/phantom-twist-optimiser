# Session 4 Handoff Summary

Picks up from `summary3.md`. Read that for the LPIPS pipeline details, rendering architecture, and bug fixes.

> **CORRECTED IN SESSION 5.** This document originally named checkpoint index 20 as
> the LPIPS winner. That was wrong — the winner is **index 9**. The cause was a bug in
> `phantom_twist_lpips.py --top`, described below and since fixed. Corrections are marked
> **[CORRECTION]**. For current project state read `summary5.md` instead; this file is kept
> as the record of what session 4 did.

---

## What happened this session

### 1. Ran 20k-sample optimizer (partial)

Launched `python phantom_twist_optimizer_2.py --samples 20000` but the process was killed by a 10-minute session timeout. However, the optimizer writes periodic checkpoints — `stage1_checkpoint.npz` survived with **22 feasible designs** out of however many were sampled before termination.

These are **stage-1 samples only**. Stage 2 (gradient refinement) never ran.

### 2. LPIPS re-ranking

Ran `python phantom_twist_lpips.py --design stage1_checkpoint.npz --top 10 --verbose`.

> **[CORRECTION]** This command did **not** score the top 10 by proxy. At the time,
> `--top N` scored `designs[0:N]` — the first N in **file order**. `stage1_checkpoint.npz`
> is not stored in score order, so it scored an arbitrary 10 of the 22, and index 20 was
> never among them. The CLI printed the winner as `design[9]`, meaning **checkpoint index 9**;
> that was misread as "rank #9" and paired with index 20's proxy/mass/CM figures.
>
> Fixed in session 5: `--top` now sorts by the stored proxy score first and prints
> `checkpoint index N` explicitly.

> **[CORRECTION]** All 22 designs were scored in session 5. The correct result:

| LPIPS Rank | Index | LPIPS Score | Proxy Score | Proxy Rank |
|------------|-------|-------------|-------------|------------|
| 1          | **9** | **0.001872**| 2538.14     | 13 of 22   |
| 2          | 4     | 0.002331    | 2542.89     | 14         |
| 3          | 3     | 0.002364    | 2462.16     | 11         |
| …          | …     | …           | …           | …          |
| 18         | 20    | 0.003413    | 2397.62     | 10         |

The LPIPS score 0.001872 was recorded correctly — it just belongs to index 9, not index 20.
**Index 20 is rank 18 of 22.** Full table saved to `lpips_scores.npz`.

> **[CORRECTION]** The original claim "proxy ranking disagrees with LPIPS ranking,
> validating the need for the perceptual pipeline" happens to survive, but for a stronger
> reason than stated: across all 22 designs the proxy is **anti-correlated** with LPIPS
> (Spearman −0.362, p = 0.098). See `summary5.md` — this has consequences for stage 2.

### 3. Visualized winning design

Created an HTML artifact showing the design believed at the time to be the winner.

> **[CORRECTION]** That artifact showed index 20, which is not the winner. It has been
> superseded — the current viewer shows index 9 with its rod truss:
> `https://claude.ai/code/artifact/06d1a4bb-1f62-46f7-8029-4d20ec65647d`

---

## Winning design (index 9 in `stage1_checkpoint.npz`)  **[CORRECTED]**

### Scores
- **LPIPS visibility: 0.001872** — rank 1 of 22
- Geometric proxy: 2538.14 (rank 13 of 22)
- Total mass: 29.14 g
- Drag torque coefficient C_M: 39.10 g·mm² — mid-band in [20, 60]
- η = I₂/I₁: 0.750000 (on the limit, as every design from this pipeline is)
- Centre-of-mass offset: 0.00000 mm

> **[CORRECTION]** The original document listed "Center of mass (Z): 22.68 mm".
> That figure is the **drag torque coefficient C_M** in g·mm², from
> `drag_torque_coefficient()`, constrained to [20, 60] — not a centre-of-mass
> coordinate. The actual centre of mass is at the origin by constraint 1.

### Components

| Component       | Shape    | Mass (g) | Position (mm)              | Dimensions            |
|-----------------|----------|----------|----------------------------|-----------------------|
| Battery 1       | box      | 4.50     | (−47.305, +20.949, −5.357) | 20.0 × 10.0 × 4.0 mm  |
| Battery 2       | box      | 4.50     | (−1.550, −45.705, −31.084) | 20.0 × 10.0 × 4.0 mm  |
| PCB             | box      | 3.00     | (+38.260, +2.385, +37.047) | 25.0 × 20.0 × 1.6 mm  |
| Motor           | cylinder | 6.00     | (+15.859, +48.803, −15.177)| r=6.0, h=15.0 mm      |
| Counterweight 1 | sphere   | 5.584    | (−35.165, −11.792, +23.422)| r=5.526 mm            |
| Counterweight 2 | sphere   | 5.559    | (+37.108, −22.077, +2.360) | r=5.518 mm            |

Rotation vectors (axis-angle, magnitude = degrees — **not** Euler angles;
see `rotvec_to_matrix`): Battery 1 (−16.012, 45.166, −39.357),
Battery 2 (61.714, −37.038, 76.755), PCB (−103.714, −42.310, 26.144).
Motor orientation is fixed; counterweights are spheres.

### Design vector (29 elements)

```
[-47.305,  20.949,  -5.357,  -16.012,  45.166, -39.357,
  -1.550, -45.705, -31.084,   61.714, -37.038,  76.755,
  38.260,   2.385,  37.047, -103.714, -42.310,  26.144,
  15.859,  48.803, -15.177,  -35.165, -11.792,  23.422,
   5.584,  37.108, -22.077,   2.360,   5.559]
```

Layout: `[0:3]` Bat1 pos, `[3:6]` Bat1 rotvec, `[6:9]` Bat2 pos, `[9:12]` Bat2 rotvec,
`[12:15]` PCB pos, `[15:18]` PCB rotvec, `[18:21]` Motor pos, `[21:24]` CW1 pos,
`[24]` CW1 mass (g), `[25:28]` CW2 pos, `[28]` CW2 mass (g).

> Session 5 produced a **rebalanced** version of this design with the rod truss
> included in the mass-properties model. Use that one — see `summary5.md`.

### Hardware constants (still placeholders)

```
Motor:   6.0 g, ⌀12 × 15 mm cylinder, prop radius 32 mm
Battery: 4.5 g, 20 × 10 × 4 mm box (×2)
PCB:     3.0 g, 25 × 20 × 1.6 mm box
CW:      steel, density 0.0079 g/mm³, mass optimized per design
```

---

## Why proxy and LPIPS disagree

The geometric proxy score is a weighted sum of swept silhouette area and radial distance.
It penalizes components far from the spin axis with large cross-sections, but it never
renders, so it cannot see how components overlap when projected, how motion blur washes
thin parts out, or how any of this varies with viewing angle.

> **[CORRECTION]** The original text explained this using index 20 as the example.
> Session 5 measured it across all 22 designs: the proxy is not merely imperfect, it
> shows **no useful positive correlation** with LPIPS at this sample size. The
> five best designs by proxy rank 20th, 13th, 17th, 19th and 21st of 22 by LPIPS.

---

## File inventory

| File | Role |
|------|------|
| `phantom_twist_lpips.py` | LPIPS visibility scoring (`--top` bug fixed in session 5) |
| `phantom_twist_optimizer_2.py` | Analytical optimizer (active) |
| `phantom_twist_optimizer_1.py` | FreeCAD-based optimizer (reference) |
| `phantom_twist_optimizer.py` | Original v1 (archived) |
| `main.py` | FreeCAD console script (archived) |
| `stage1_checkpoint.npz` | 22 feasible stage-1 designs (scores, vectors, masses, cms) |
| `data/miniplaces/` | 100 JPEGs, background images for LPIPS scoring |
| `data/test_renders/` | 9 PNGs, visual verification renders (session 3) |
| `data/winner_renders/` | Renders of index 20 — **superseded, wrong design** |
| `docs/p196.pdf` | RSS 2026 paper |

---

## Environment notes

- Windows 11, project root
- Python 3.13 (system install, `uv` not on PATH)
- Install deps: `python -m pip install torch torchvision lpips pillow gdown pypdf`
- Run optimizer: `python phantom_twist_optimizer_2.py --samples 20000`
- Run LPIPS: `python phantom_twist_lpips.py --design stage1_checkpoint.npz --top 22`
- AlexNet weights cached at `~/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth`
- No Node.js or Bun on this machine (blocks the `/design` canvas skill)
