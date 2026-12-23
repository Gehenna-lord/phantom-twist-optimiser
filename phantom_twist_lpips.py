"""
Phantom Twist — LPIPS visibility scoring
================================================================================
Implements the full rendering + LPIPS evaluation pipeline from RSS 2026 paper
equation (11).

Usage:
    python phantom_twist_lpips.py --design <npz_file>
    python phantom_twist_lpips.py --test-render

Requires: numpy, scipy, torch, lpips, torchvision, pillow
"""

import sys
import numpy as np
from pathlib import Path
import argparse

sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------------------
# Paper constants
# ---------------------------------------------------------------------------

N_PITCH = 10
N_YAW = 120
N_BACKGROUNDS = 100
GAMMA = 2.2
RENDER_SIZE = 64
COMPONENT_BRIGHTNESS = 0.15

PITCH_ANGLES = np.array([(2 * k + 1) * np.pi / 40 for k in range(N_PITCH)])
YAW_ANGLES = np.linspace(0, 2 * np.pi, N_YAW, endpoint=False)

SOLID_ANGLE_WEIGHTS = np.array([
    np.cos(a - np.pi / 40) - np.cos(a + np.pi / 40) for a in PITCH_ANGLES
])
SOLID_ANGLE_WEIGHTS /= SOLID_ANGLE_WEIGHTS.sum()


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------

def rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotation_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def camera_rotation(pitch, yaw):
    """View matrix for camera at given pitch (from +Z) and yaw (UAV rotation).

    The camera looks along -Z in its local frame. We rotate the world by:
    1. yaw around Z (UAV spinning)
    2. pitch around X (camera elevation)

    Returns R such that view_coords = R @ world_coords.
    """
    return rotation_x(pitch) @ rotation_z(yaw)


# ---------------------------------------------------------------------------
# Ray-shape intersection (orthographic, vectorized)
#
# All rays are parallel along view direction (0, 0, -1) in view space.
# For each pixel we have a ray origin (px, py, +inf) going toward -Z.
# We transform the ray into each component's local frame and test intersection.
# ---------------------------------------------------------------------------

def _ray_box_slab(a, d, half_extents):
    """Ray-AABB slab intersection test for parallel orthographic rays.

    Each ray: point(t) = a[i] + t * d, testing against box [-half, +half].

    a: (N, 3) per-ray offset in local frame
    d: (3,) shared ray direction in local frame
    half_extents: (3,) box half-sizes

    Returns: (N,) bool mask of hits
    """
    n = len(a)
    t_min = np.full(n, -np.inf)
    t_max = np.full(n, np.inf)
    for i in range(3):
        if abs(d[i]) > 1e-12:
            t1 = (-half_extents[i] - a[:, i]) / d[i]
            t2 = (half_extents[i] - a[:, i]) / d[i]
            t_lo = np.minimum(t1, t2)
            t_hi = np.maximum(t1, t2)
            t_min = np.maximum(t_min, t_lo)
            t_max = np.minimum(t_max, t_hi)
        else:
            miss = np.abs(a[:, i]) > half_extents[i]
            t_min[miss] = np.inf
    return t_min <= t_max


def _ray_cylinder_hit(a, d, radius, half_height):
    """Ray-cylinder intersection for parallel orthographic rays.

    Cylinder: Z-axis aligned, radius r, height [-hh, +hh].
    Each ray: point(t) = a[i] + t * d.

    a: (N, 3) per-ray offset in local frame
    d: (3,) shared ray direction in local frame

    Returns: (N,) bool mask of hits
    """
    n = len(a)

    # Height constraint: |a_z + t*d_z| <= hh
    if abs(d[2]) > 1e-12:
        t1 = (-half_height - a[:, 2]) / d[2]
        t2 = (half_height - a[:, 2]) / d[2]
        tz_lo = np.minimum(t1, t2)
        tz_hi = np.maximum(t1, t2)
    else:
        tz_lo = np.full(n, -np.inf)
        tz_hi = np.full(n, np.inf)
        miss_z = np.abs(a[:, 2]) > half_height
        tz_lo[miss_z] = np.inf

    # Radial constraint: (a_x + t*d_x)² + (a_y + t*d_y)² <= r²
    A = d[0]**2 + d[1]**2
    if A < 1e-24:
        # Ray parallel to cylinder axis — just check radial distance
        tr_lo = np.full(n, -np.inf)
        tr_hi = np.full(n, np.inf)
        miss_r = a[:, 0]**2 + a[:, 1]**2 > radius**2
        tr_lo[miss_r] = np.inf
    else:
        B = 2.0 * (a[:, 0] * d[0] + a[:, 1] * d[1])
        C = a[:, 0]**2 + a[:, 1]**2 - radius**2
        disc = B**2 - 4.0 * A * C
        miss_r = disc < 0
        disc_safe = np.maximum(disc, 0.0)
        sqrt_d = np.sqrt(disc_safe)
        tr_lo = (-B - sqrt_d) / (2.0 * A)
        tr_hi = (-B + sqrt_d) / (2.0 * A)
        tr_lo[miss_r] = np.inf
        tr_hi[miss_r] = -np.inf

    t_lo = np.maximum(tz_lo, tr_lo)
    t_hi = np.minimum(tz_hi, tr_hi)
    return t_lo <= t_hi


def _ray_sphere_hit_view(dx, dy, radius):
    """Sphere hit test directly in view space (orthographic rays along -Z).

    A sphere's silhouette is always a circle regardless of viewing angle.
    dx, dy: (N,) pixel offsets from sphere center in view XY.

    Returns: (N,) bool mask of hits
    """
    return dx**2 + dy**2 <= radius**2


def render_frame(comps, R_view, image_half_extent_mm):
    """Render one orthographic frame.

    comps: list of component dicts from parse_layout()
    R_view: 3x3 rotation matrix (world -> view)
    image_half_extent_mm: half-size of the rendered square in mm

    Returns: (RENDER_SIZE, RENDER_SIZE) float32 array.
             1.0 = background (no component), COMPONENT_BRIGHTNESS where covered.
    """
    size = RENDER_SIZE
    pixel_mm = 2.0 * image_half_extent_mm / size
    coords = (np.arange(size) - (size - 1) / 2.0) * pixel_mm
    gx, gy = np.meshgrid(coords, -coords, indexing='xy')
    n_pixels = size * size
    ray_xy = np.column_stack([gx.ravel(), gy.ravel()])

    image = np.ones(n_pixels, dtype=np.float32)

    for comp in comps:
        if comp['mass'] <= 0:
            continue

        pos_view = R_view @ comp['pos']
        R_comp_view = R_view @ comp['R']

        shape = comp['shape']
        if shape == 'sphere':
            r = comp['dims'][0]
            dx = ray_xy[:, 0] - pos_view[0]
            dy = ray_xy[:, 1] - pos_view[1]
            hits = _ray_sphere_hit_view(dx, dy, r)
        else:
            # Ray direction in component-local frame
            d_view = np.array([0.0, 0.0, -1.0])
            d_local = R_comp_view.T @ d_view

            # Per-ray offset in view space, transformed to component-local frame.
            # For row vectors: v_local = v_view @ R  (since v_local^T = R^T @ v_view^T)
            offsets_view = np.zeros((n_pixels, 3), dtype=np.float64)
            offsets_view[:, 0] = ray_xy[:, 0] - pos_view[0]
            offsets_view[:, 1] = ray_xy[:, 1] - pos_view[1]
            a = offsets_view @ R_comp_view

            if shape == 'box':
                l, w, h = comp['dims']
                hits = _ray_box_slab(a, d_local, np.array([l / 2, w / 2, h / 2]))
            elif shape == 'cylinder':
                r, hh = comp['dims']
                hits = _ray_cylinder_hit(a, d_local, r, hh / 2)
            else:
                continue

        image[hits] = COMPONENT_BRIGHTNESS

    return image.reshape(size, size)


def compute_bounding_sphere(comps):
    """Bounding sphere radius for the entire assembly."""
    max_r = 0.0
    for c in comps:
        if c['mass'] <= 0:
            continue
        center_dist = np.linalg.norm(c['pos'])
        comp_r = np.linalg.norm(c['aabb_half'])
        max_r = max(max_r, center_dist + comp_r)
    return max_r


# ---------------------------------------------------------------------------
# Motion-blur transmittance map
# ---------------------------------------------------------------------------

def render_transmittance(comps, pitch_angle):
    """Average 120 yaw frames at a given pitch to produce a transmittance map.

    Returns: (RENDER_SIZE, RENDER_SIZE) float32 in linear brightness space.
    """
    bs_radius = compute_bounding_sphere(comps)
    image_half = bs_radius * 1.1

    accum = np.zeros((RENDER_SIZE, RENDER_SIZE), dtype=np.float64)
    for yaw in YAW_ANGLES:
        R_view = camera_rotation(pitch_angle, yaw)
        accum += render_frame(comps, R_view, image_half)

    return (accum / N_YAW).astype(np.float32)


# ---------------------------------------------------------------------------
# LPIPS evaluation
# ---------------------------------------------------------------------------

_lpips_net = None


def _get_lpips_net():
    global _lpips_net
    if _lpips_net is None:
        import lpips
        _lpips_net = lpips.LPIPS(net='alex', verbose=False)
        _lpips_net.eval()
    return _lpips_net


def _to_lpips_tensor(img_hw):
    """Convert (H, W) grayscale float32 [0,1] to LPIPS input tensor.

    LPIPS expects (N, 3, H, W) in [-1, 1].
    """
    import torch
    t = torch.from_numpy(img_hw).float()
    t = t * 2.0 - 1.0
    return t.unsqueeze(0).expand(1, 3, -1, -1)


def evaluate_lpips_single(transmittance, backgrounds, batch_size=25):
    """Compute mean LPIPS for one transmittance map against all backgrounds.

    transmittance: (H, W) float32, linear brightness
    backgrounds: (N, H, W) float32 [0, 1]

    Returns: float, mean LPIPS score
    """
    import torch
    net = _get_lpips_net()

    gamma_corrected = np.power(np.clip(transmittance, 1e-8, 1.0), 1.0 / GAMMA)

    total = 0.0
    n = len(backgrounds)
    for start in range(0, n, batch_size):
        batch_bg = backgrounds[start:start + batch_size]
        batch_comp = gamma_corrected[np.newaxis] * batch_bg

        t_bg = torch.from_numpy(batch_bg).float() * 2.0 - 1.0
        t_bg = t_bg.unsqueeze(1).expand(-1, 3, -1, -1)
        t_comp = torch.from_numpy(batch_comp).float() * 2.0 - 1.0
        t_comp = t_comp.unsqueeze(1).expand(-1, 3, -1, -1)

        with torch.no_grad():
            d = net(t_bg, t_comp)
        total += d.sum().item()

    return total / n


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def score_design(comps, backgrounds, verbose=False):
    """Compute the full LPIPS visibility score for a design.

    comps: list of component dicts from parse_layout()
    backgrounds: (N, H, W) float32 array of background images

    Returns: float, weighted LPIPS visibility score (lower = less visible = better)
    """
    total = 0.0
    for i, (pitch, weight) in enumerate(zip(PITCH_ANGLES, SOLID_ANGLE_WEIGHTS)):
        if verbose:
            print(f"  pitch {i+1}/{N_PITCH}: {np.degrees(pitch):.1f}°  weight={weight:.4f}")

        transmittance = render_transmittance(comps, pitch)
        lpips_score = evaluate_lpips_single(transmittance, backgrounds)
        total += weight * lpips_score

        if verbose:
            print(f"    LPIPS = {lpips_score:.4f}")

    return total


# ---------------------------------------------------------------------------
# Background loading
# ---------------------------------------------------------------------------

def load_backgrounds(bg_dir, n=N_BACKGROUNDS):
    """Load background images from a directory, resize to RENDER_SIZE.

    Returns: (N, H, W) float32 array [0, 1]
    """
    from PIL import Image

    bg_dir = Path(bg_dir)
    if not bg_dir.exists():
        raise FileNotFoundError(f"Background directory not found: {bg_dir}")

    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    files = sorted([f for f in bg_dir.rglob('*') if f.suffix.lower() in extensions])

    if len(files) < n:
        print(f"Warning: found only {len(files)} background images, need {n}")
        n = len(files)

    if len(files) > n:
        rng = np.random.default_rng(42)
        indices = rng.choice(len(files), n, replace=False)
        files = [files[i] for i in sorted(indices)]

    backgrounds = np.zeros((n, RENDER_SIZE, RENDER_SIZE), dtype=np.float32)
    for i, f in enumerate(files):
        img = Image.open(f).convert('L').resize(
            (RENDER_SIZE, RENDER_SIZE), Image.LANCZOS
        )
        backgrounds[i] = np.array(img, dtype=np.float32) / 255.0

    return backgrounds


def download_miniplaces(dest_dir="data/miniplaces"):
    """Download 100 MiniPlaces validation images for use as backgrounds.

    Uses Google Drive mirror (gdown) since the CSAIL host is unreliable.
    Extracts 100 evenly-spaced validation images for category diversity.
    """
    import tarfile

    dest = Path(dest_dir)
    if dest.exists() and len(list(dest.rglob("*.jpg"))) >= 100:
        n = len(list(dest.rglob("*.jpg")))
        print(f"MiniPlaces directory exists with {n} images, skipping download")
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    raw_dir = Path("data/miniplaces_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "data.tar.gz"

    if not archive.exists():
        try:
            import gdown
        except ImportError:
            raise RuntimeError("Install gdown first: pip install gdown")

        gdrive_id = "16GYHdSWS3iMYwMPv5FpeDZN2rH7PR0F2"
        url = f"https://drive.google.com/uc?id={gdrive_id}"
        print("Downloading MiniPlaces from Google Drive (~460 MB)...")
        gdown.download(url, str(archive), quiet=False)

    print("Extracting 100 validation images...")
    with tarfile.open(archive, 'r:gz') as tar:
        val_jpgs = sorted(
            [m for m in tar.getmembers()
             if m.name.startswith('images/val/') and m.name.endswith('.jpg')],
            key=lambda m: m.name
        )
        indices = np.linspace(0, len(val_jpgs) - 1, 100, dtype=int)
        for i, idx in enumerate(indices):
            f = tar.extractfile(val_jpgs[idx])
            (dest / f"bg_{i:03d}.jpg").write_bytes(f.read())

    print(f"Extracted 100 background images to {dest}")
    return dest


# ---------------------------------------------------------------------------
# Test / demo
# ---------------------------------------------------------------------------

def test_render():
    """Quick self-test: render a simple layout and save images."""
    from phantom_twist_optimizer_2 import parse_layout

    x = np.zeros(29)
    x[0:3] = [15, 0, 5]
    x[3:6] = [0, 0, 0]
    x[6:9] = [-15, 0, 5]
    x[9:12] = [0, 0, 0]
    x[12:15] = [0, 0, -8]
    x[15:18] = [0, 0, 0]
    x[18:21] = [0, 0, 15]
    x[21:24] = [20, 0, -10]
    x[24] = 2.0
    x[25:28] = [-20, 0, -10]
    x[28] = 2.0

    comps = parse_layout(x)
    bs = compute_bounding_sphere(comps)
    print(f"Bounding sphere radius: {bs:.1f} mm")
    print(f"Components: {[c['name'] for c in comps]}")

    out_dir = Path("data/test_renders")
    out_dir.mkdir(parents=True, exist_ok=True)

    for pitch_idx in [0, 4, 9]:
        pitch = PITCH_ANGLES[pitch_idx]
        print(f"\nRendering pitch {np.degrees(pitch):.1f}°...")

        R_view = camera_rotation(pitch, 0.0)
        frame = render_frame(comps, R_view, bs * 1.1)
        _save_image(frame, out_dir / f"frame_pitch{pitch_idx}_yaw0.png")
        print(f"  Single frame saved")

        transmittance = render_transmittance(comps, pitch)
        _save_image(transmittance, out_dir / f"transmittance_pitch{pitch_idx}.png")

        gamma = np.power(np.clip(transmittance, 1e-8, 1.0), 1.0 / GAMMA)
        _save_image(gamma, out_dir / f"gamma_pitch{pitch_idx}.png")
        print(f"  Transmittance + gamma saved")

    print(f"\nAll test renders saved to {out_dir}")
    print("Inspect these to verify the rendering looks correct.")


def _save_image(arr, path):
    from PIL import Image
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode='L')
    img.save(path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phantom Twist LPIPS visibility scoring")
    parser.add_argument("--design", type=str, help="Path to .npz file with design vectors")
    parser.add_argument("--backgrounds", type=str, default="data/miniplaces",
                        help="Directory containing background images")
    parser.add_argument("--download-backgrounds", action="store_true",
                        help="Download MiniPlaces backgrounds before scoring")
    parser.add_argument("--test-render", action="store_true",
                        help="Run a quick rendering test with a sample layout")
    parser.add_argument("--top", type=int, default=10,
                        help="Score top N feasible designs from the checkpoint")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.test_render:
        test_render()
        return

    if args.download_backgrounds:
        download_miniplaces(args.backgrounds)
        return

    if args.design:
        from phantom_twist_optimizer_2 import parse_layout

        data = np.load(args.design)
        if 'feasible_x' in data:
            designs = data['feasible_x']
        elif 'vectors' in data:
            designs = data['vectors']
        elif 'x' in data:
            designs = data['x']
        else:
            print("No design vectors found in", args.design)
            print("Available keys:", list(data.keys()))
            return

        if designs.ndim == 1:
            designs = designs.reshape(1, -1)

        n = min(args.top, len(designs))

        # The checkpoint is NOT stored in score order, so taking designs[:n]
        # scores an arbitrary subset rather than the most promising ones.
        # Rank by the stored geometric proxy first (lower = better).
        if 'scores' in data and len(data['scores']) == len(designs):
            order = list(np.argsort(data['scores']))
            print(f"Scoring top {n} of {len(designs)} designs by proxy score")
        else:
            order = list(range(len(designs)))
            print(f"Scoring first {n} of {len(designs)} designs "
                  f"(no proxy scores in file - cannot rank)")
        order = order[:n]

        bg_dir = Path(args.backgrounds)
        if not bg_dir.exists():
            print(f"Background directory not found: {bg_dir}")
            print("Run with --download-backgrounds first, or provide --backgrounds <dir>")
            return

        backgrounds = load_backgrounds(bg_dir)
        print(f"Loaded {len(backgrounds)} backgrounds at {RENDER_SIZE}x{RENDER_SIZE}")

        results = []
        for k, i in enumerate(order, 1):
            i = int(i)
            print(f"\n--- Design {k}/{n}  (checkpoint index {i}) ---")
            comps = parse_layout(designs[i])
            score = score_design(comps, backgrounds, verbose=args.verbose)
            results.append((i, score))
            print(f"  LPIPS visibility = {score:.6f}")

        results.sort(key=lambda r: r[1])
        print("\n=== Rankings (lower = less visible = better) ===")
        for rank, (idx, score) in enumerate(results, 1):
            print(f"  {rank}. checkpoint index {idx}  LPIPS = {score:.6f}")
        print(f"\nBest: checkpoint index {results[0][0]}  "
              f"LPIPS = {results[0][1]:.6f}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
