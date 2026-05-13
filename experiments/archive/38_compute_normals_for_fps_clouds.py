# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 38: Compute normals for ShapeNet_4096_FPS point clouds.

This script reads all point clouds from data/ShapeNet_4096_FPS,
estimates oriented normals with Open3D (KNN-based), and saves
concatenated arrays [x, y, z, nx, ny, nz] to
data/ShapeNet_4096_FPS_with_normals.

Behavior:
- Processes all categories and models.
- Resumable: skips files that already exist in the output folder.
- Parallel execution using all available CPU cores.
- Writes run statistics to results/38/38_normals_stats.txt.

Known limitation:
    orient_normals_consistent_tangent_plane uses MST-based propagation and
    can still produce globally inconsistent (flipped) normals on concave or
    topologically complex shapes (chairs, lamps, rifles, etc.). This is an
    inherent limitation of the estimation method and affects a minority of
    models. The integrity check below measures this via local consistency
    scores rather than normal magnitude, which is always 1.0 by construction.
"""

import os
import sys
import time
import random
import traceback
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm


# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# --- Configuration ---
KNN_NEIGHBORS = 32
ORIENT_K = 20
MIN_POINTS = 10
MAX_WORKERS = os.cpu_count() or 1
VERIFY_SAMPLE_SIZE = 50
# Minimum acceptable mean dot product between neighbouring normals in the
# integrity check. 1.0 = perfectly consistent, 0.0 = random, <0 = bad.
LOCAL_CONSISTENCY_THRESHOLD = 0.5
# How many points to subsample per cloud when checking local consistency.
CONSISTENCY_SUBSAMPLE = 256
# k for the consistency neighbourhood (separate from estimation KNN).
CONSISTENCY_KNN = 8

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent
INPUT_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_with_normals"
RESULTS_DIR = PROJECT_ROOT / "results" / "38"


def discover_input_files(input_root: Path):
    """Return all .npy files in deterministic order."""
    return sorted([p for p in input_root.rglob("*.npy") if p.is_file()])


def validate_xyz(points: np.ndarray):
    """Validate that the loaded array is a finite Nx3 point cloud."""
    if points.ndim != 2:
        return False, f"invalid_shape_ndim={points.ndim}"
    if points.shape[1] != 3:
        return False, f"invalid_shape_cols={points.shape[1]}"
    if points.shape[0] < MIN_POINTS:
        return False, f"too_few_points={points.shape[0]}"
    if not np.isfinite(points).all():
        return False, "non_finite_values"
    return True, "ok"


def compute_oriented_normals(points: np.ndarray):
    """
    Estimate and orient normals using Open3D KNN search.

    Returns:
        normals: np.ndarray of shape (N, 3), float32, unit normals.
            Points with degenerate neighbourhoods are assigned [0, 0, 0].
        n_zero: int, count of zero-norm normals. Should be near 0 for
            well-sampled FPS clouds; non-zero values indicate degenerate
            point neighbourhoods and are logged in the run stats.

    Orientation strategy:
        Primary: orient_normals_consistent_tangent_plane (MST propagation).
        Fallback (RuntimeError): orient outward from a camera position placed
            well outside the shape. ShapeNet models are centred at the origin,
            so using [0, 0, 0] as the camera would place it *inside* the shape
            and produce arbitrary orientations. Instead we displace from the
            point cloud centroid by a large fixed offset along +Z, which is
            reliably outside any normalised ShapeNet model.
    """
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))

    n_points = points.shape[0]
    knn = max(3, min(KNN_NEIGHBORS, n_points - 1))
    cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=knn))

    orient_k = max(3, min(ORIENT_K, n_points - 1))
    try:
        cloud.orient_normals_consistent_tangent_plane(orient_k)
    except RuntimeError:
        # Place the virtual camera clearly outside the object. 10 units along
        # +Z from the centroid is well beyond any unit-scale ShapeNet shape.
        centroid = points.mean(axis=0)
        far_camera = centroid + np.array([0.0, 0.0, 10.0])
        cloud.orient_normals_towards_camera_location(far_camera)

    normals = np.asarray(cloud.normals, dtype=np.float32)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    valid_mask = (norms > 1e-8)[:, 0]
    normals[valid_mask] = normals[valid_mask] / norms[valid_mask]
    normals[~valid_mask] = 0.0

    n_zero = int((~valid_mask).sum())
    return normals, n_zero


def process_single_file(input_path_str: str):
    """
    Process one input file and return a structured status tuple.

    Returns:
        (status, relative_path, details, n_zero_normals)
        n_zero_normals is 0 for all non-success statuses.
    """
    input_path = Path(input_path_str)
    relative_path = input_path.relative_to(INPUT_ROOT)
    output_path = OUTPUT_ROOT / relative_path

    try:
        if output_path.exists():
            return "skipped_exists", str(relative_path), "", 0

        points = np.load(input_path)
        is_valid, reason = validate_xyz(points)
        if not is_valid:
            return "invalid_input", str(relative_path), reason, 0

        normals, n_zero = compute_oriented_normals(points)
        if normals.shape != points.shape:
            return "invalid_output", str(relative_path), "normal_shape_mismatch", 0

        xyz_normals = np.concatenate([points.astype(np.float32), normals], axis=1)
        if xyz_normals.shape[1] != 6:
            return "invalid_output", str(relative_path), f"invalid_cols={xyz_normals.shape[1]}", 0
        if not np.isfinite(xyz_normals).all():
            return "invalid_output", str(relative_path), "non_finite_output", 0

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(output_path, xyz_normals.astype(np.float32))
        return "success", str(relative_path), "", n_zero

    except Exception as exc:
        short_error = f"{type(exc).__name__}: {str(exc)}"
        return "error", str(relative_path), short_error, 0


def check_local_orientation_consistency(
    points: np.ndarray,
    normals: np.ndarray,
    k: int = CONSISTENCY_KNN,
    subsample: int = CONSISTENCY_SUBSAMPLE,
) -> float:
    """
    Measure local normal orientation consistency via neighbour dot products.

    For a random subsample of points, finds each point's k nearest neighbours
    (within the same subsample) and computes the mean dot product between the
    point's normal and its neighbours' normals.

    Returns:
        Mean dot product in [-1, 1].
        ~1.0  perfectly consistent (normals agree with their neighbours)
        ~0.0  random orientation
        <0    normals systematically disagree with neighbours (bad orientation)

    This is a meaningful proxy for orientation quality because consistently
    oriented normals should strongly agree with their immediate neighbours,
    regardless of whether the global orientation (inward vs outward) is correct.
    It is deliberately more useful than checking unit norm, which is trivially
    guaranteed by the renormalisation step in compute_oriented_normals.

    Uses only numpy (no extra dependencies). O(S^2) in the subsample size,
    which is fast for S=256.
    """
    n = points.shape[0]
    s = min(subsample, n)
    idx = np.random.choice(n, size=s, replace=False)
    sub_pts = points[idx]   # (S, 3)
    sub_nrm = normals[idx]  # (S, 3)

    # Pairwise squared distances within the subsample.
    diff = sub_pts[:, None, :] - sub_pts[None, :, :]  # (S, S, 3)
    sq_dists = np.sum(diff ** 2, axis=-1)              # (S, S)
    np.fill_diagonal(sq_dists, np.inf)                 # exclude self

    k_actual = min(k, s - 1)
    # argpartition gives the k smallest indices (unsorted, which is fine here).
    nn_idx = np.argpartition(sq_dists, k_actual, axis=1)[:, :k_actual]  # (S, k)

    # Dot product of each point's normal with each of its neighbours' normals.
    # sub_nrm[nn_idx] has shape (S, k, 3).
    dot_products = np.einsum("ij,ikj->ik", sub_nrm, sub_nrm[nn_idx])  # (S, k)
    return float(np.mean(dot_products))


def run_integrity_check(input_files, sample_size: int):
    """
    Check a random sample of output files for shape, finiteness, and local
    normal orientation consistency.

    The norm-magnitude check from the original script is intentionally omitted
    because normals are always renormalised to unit length before saving, so
    that check would trivially pass for every file regardless of orientation
    quality. Local consistency is a genuinely informative metric.
    """
    if not input_files:
        return {
            "checked": 0,
            "missing_fail": 0,
            "shape_fail": 0,
            "finite_fail": 0,
            "consistency_fail": 0,
            "ok": 0,
            "mean_consistency": float("nan"),
        }

    sample_n = min(sample_size, len(input_files))
    sampled = random.sample(input_files, sample_n)

    report = {
        "checked": sample_n,
        "missing_fail": 0,
        "shape_fail": 0,
        "finite_fail": 0,
        "consistency_fail": 0,
        "ok": 0,
        "mean_consistency": 0.0,
    }
    consistency_scores = []

    for in_path in sampled:
        rel = in_path.relative_to(INPUT_ROOT)
        out_path = OUTPUT_ROOT / rel

        if not out_path.exists():
            report["missing_fail"] += 1
            continue

        arr = np.load(out_path)
        if arr.ndim != 2 or arr.shape[1] != 6:
            report["shape_fail"] += 1
            continue

        if not np.isfinite(arr).all():
            report["finite_fail"] += 1
            continue

        score = check_local_orientation_consistency(
            points=arr[:, :3],
            normals=arr[:, 3:6],
        )
        consistency_scores.append(score)

        if score < LOCAL_CONSISTENCY_THRESHOLD:
            report["consistency_fail"] += 1
            continue

        report["ok"] += 1

    if consistency_scores:
        report["mean_consistency"] = float(np.mean(consistency_scores))

    return report


def write_stats_file(stats_path: Path, payload: str):
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        f.write(payload)


def main():
    start_time = time.time()

    print("========================================")
    print("  EXPERIMENT 38: COMPUTE NORMALS (KNN)")
    print("========================================")
    print(f"Input root:  {INPUT_ROOT}")
    print(f"Output root: {OUTPUT_ROOT}")
    print(f"KNN neighbors: {KNN_NEIGHBORS}")
    print(f"Workers: {MAX_WORKERS}")

    if not INPUT_ROOT.exists():
        print(f"ERROR: Input folder does not exist: {INPUT_ROOT}")
        return

    input_files = discover_input_files(INPUT_ROOT)
    if not input_files:
        print("No input .npy files found. Nothing to process.")
        return

    print(f"Discovered {len(input_files)} input files.")

    status_counts = Counter()
    first_issue_examples = {}
    category_counts = {}
    total_zero_normals = 0
    files_with_zero_normals = 0

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_single_file, str(p)) for p in input_files]
        pbar = tqdm(as_completed(futures), total=len(futures), desc="Processing", unit="file")

        for fut in pbar:
            status, rel_path, details, n_zero = fut.result()
            status_counts[status] += 1

            if status == "success" and n_zero > 0:
                total_zero_normals += n_zero
                files_with_zero_normals += 1

            category = Path(rel_path).parts[0] if Path(rel_path).parts else "unknown"
            if category not in category_counts:
                category_counts[category] = Counter()
            category_counts[category][status] += 1

            if status in {"error", "invalid_input", "invalid_output"} and status not in first_issue_examples:
                first_issue_examples[status] = f"{rel_path} ({details})"

    integrity = run_integrity_check(input_files, VERIFY_SAMPLE_SIZE)

    elapsed = time.time() - start_time

    print("\n========================================")
    print("Run Summary")
    print("========================================")
    print(f"Total files:           {len(input_files)}")
    print(f"Success:               {status_counts.get('success', 0)}")
    print(f"Skipped existing:      {status_counts.get('skipped_exists', 0)}")
    print(f"Invalid input:         {status_counts.get('invalid_input', 0)}")
    print(f"Invalid output:        {status_counts.get('invalid_output', 0)}")
    print(f"Errors:                {status_counts.get('error', 0)}")
    print(f"Files with zero nrms:  {files_with_zero_normals}")
    print(f"Total zero normals:    {total_zero_normals}")
    print(f"Elapsed (s):           {elapsed:.2f}")

    if first_issue_examples:
        print("\nFirst issue examples:")
        for kind, example in first_issue_examples.items():
            print(f"  {kind}: {example}")

    print("\nIntegrity check (random sample):")
    print(f"  Checked:             {integrity['checked']}")
    print(f"  OK:                  {integrity['ok']}")
    print(f"  Missing:             {integrity['missing_fail']}")
    print(f"  Shape failures:      {integrity['shape_fail']}")
    print(f"  Finite failures:     {integrity['finite_fail']}")
    print(f"  Consistency fails:   {integrity['consistency_fail']}")
    print(f"  Mean consistency:    {integrity['mean_consistency']:.4f}  (1.0=perfect, 0.5=threshold)")

    stats_lines = [
        "Experiment 38 - ShapeNet_4096_FPS normal computation",
        "===================================================",
        f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Input root: {INPUT_ROOT}",
        f"Output root: {OUTPUT_ROOT}",
        f"KNN neighbors: {KNN_NEIGHBORS}",
        f"Orientation K: {ORIENT_K}",
        f"Workers: {MAX_WORKERS}",
        f"Min points: {MIN_POINTS}",
        "",
        f"Total files: {len(input_files)}",
        f"Success: {status_counts.get('success', 0)}",
        f"Skipped existing: {status_counts.get('skipped_exists', 0)}",
        f"Invalid input: {status_counts.get('invalid_input', 0)}",
        f"Invalid output: {status_counts.get('invalid_output', 0)}",
        f"Errors: {status_counts.get('error', 0)}",
        f"Files with zero normals: {files_with_zero_normals}",
        f"Total zero normals across all files: {total_zero_normals}",
        f"Elapsed seconds: {elapsed:.2f}",
        "",
        "Integrity check (random sample)",
        "  Method: local orientation consistency (mean neighbour dot product)",
        f"  Threshold: {LOCAL_CONSISTENCY_THRESHOLD} (values below = consistency_fail)",
        f"  Subsample per cloud: {CONSISTENCY_SUBSAMPLE} points, k={CONSISTENCY_KNN} neighbours",
        f"Checked: {integrity['checked']}",
        f"OK: {integrity['ok']}",
        f"Missing: {integrity['missing_fail']}",
        f"Shape failures: {integrity['shape_fail']}",
        f"Finite failures: {integrity['finite_fail']}",
        f"Consistency failures: {integrity['consistency_fail']}",
        f"Mean consistency score: {integrity['mean_consistency']:.4f}",
        "",
        "Per-category status counts",
    ]

    for cat in sorted(category_counts.keys()):
        cat_counter = category_counts[cat]
        stats_lines.append(
            f"{cat}: success={cat_counter.get('success', 0)}, "
            f"skipped={cat_counter.get('skipped_exists', 0)}, "
            f"invalid_in={cat_counter.get('invalid_input', 0)}, "
            f"invalid_out={cat_counter.get('invalid_output', 0)}, "
            f"error={cat_counter.get('error', 0)}"
        )

    if first_issue_examples:
        stats_lines.append("")
        stats_lines.append("First issue examples")
        for kind, example in first_issue_examples.items():
            stats_lines.append(f"{kind}: {example}")

    stats_path = RESULTS_DIR / "38_normals_stats.txt"
    write_stats_file(stats_path, "\n".join(stats_lines) + "\n")
    print(f"\nSaved summary to: {stats_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("Unhandled error in experiment 38:")
        print(traceback.format_exc())