# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 48: Compute Measured Normals for Existing FPS Point Clouds

Goal:
For every point in data/ShapeNet_4096_FPS/{category}/{model_id}.npy,
query the closest location on the original ShapeNet mesh and interpolate
vertex normals barycentrically. Save as XYZ + measured normal (4096, 6).

Outputs:
  - data/ShapeNet_4096_FPS_with_measured_normals/{category}/{model_id}.npy
  - data/ShapeNet_4096_FPS_with_measured_normals/degenerate_meshes_log.json
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d
from tqdm import tqdm


# --- Configuration ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_POINTS_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS"

# Configure this to your raw ShapeNet mesh location.
# Expected mesh layout:
#   {SHAPENET_RAW_MESH_ROOT}/{category}/{model_id}/models/model_normalized.obj
#
# You can override by setting environment variable:
#   SHAPENET_RAW_MESH_ROOT=/path/to/ShapeNetCore.v2
SHAPENET_RAW_MESH_ROOT = Path(
    os.environ.get("SHAPENET_RAW_MESH_ROOT", str(PROJECT_ROOT / "data" / "ShapeNet"))
)

OUTPUT_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_with_measured_normals"
LOG_PATH = OUTPUT_ROOT / "degenerate_meshes_log.json"

# Set True to suppress Open3D informational/warning spam during large runs.
QUIET_OPEN3D_LOGS = True
# ---------------------


def extract_mesh_normals_for_points(mesh_path: str, fps_points: np.ndarray) -> tuple[np.ndarray, bool]:
    # Load legacy mesh for vertex normals and triangle indices
    mesh_legacy = o3d.io.read_triangle_mesh(mesh_path)
    mesh_legacy.compute_vertex_normals()
    vertex_normals = np.asarray(mesh_legacy.vertex_normals, dtype=np.float32)
    triangles = np.asarray(mesh_legacy.triangles)

    # Build raycasting scene for closest-point queries
    mesh_tensor = o3d.t.geometry.TriangleMesh.from_legacy(mesh_legacy)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh_tensor)

    query = o3d.core.Tensor(fps_points.astype(np.float32))
    result = scene.compute_closest_points(query)

    # Barycentric interpolation
    tri_ids = result["primitive_ids"].numpy()
    uvs = result["primitive_uvs"].numpy()
    u = uvs[:, 0:1]
    v = uvs[:, 1:2]
    w = 1.0 - u - v

    tri_verts = triangles[tri_ids]
    n0 = vertex_normals[tri_verts[:, 0]]
    n1 = vertex_normals[tri_verts[:, 1]]
    n2 = vertex_normals[tri_verts[:, 2]]

    normals = w * n0 + u * n1 + v * n2

    # Renormalize
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(norms > 1e-8, normals / np.maximum(norms, 1e-8), 0.0)

    is_watertight = mesh_legacy.is_watertight()
    return normals.astype(np.float32), is_watertight


def collect_point_cloud_files(points_root: Path) -> list[Path]:
    return sorted(points_root.glob("*/*.npy"))


def resolve_mesh_path_for_model(raw_mesh_root: Path, category: str, model_id: str) -> tuple[Path | None, list[Path]]:
    """
    Support both raw ShapeNet layouts:
      1) {root}/{category}/{model_id}/models/model_normalized.obj
      2) {root}/{category}/{category}/{model_id}/models/model_normalized.obj
    """
    candidates = [
        raw_mesh_root / category / model_id / "models" / "model_normalized.obj",
        raw_mesh_root / category / category / model_id / "models" / "model_normalized.obj",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate, candidates

    return None, candidates


def resolve_raw_mesh_root() -> Path:
    candidates = [
        SHAPENET_RAW_MESH_ROOT,
        PROJECT_ROOT / "data" / "ShapeNet",
        PROJECT_ROOT / "data" / "ShapeNetCore.v2",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return SHAPENET_RAW_MESH_ROOT


def write_log(
    *,
    raw_mesh_root: Path,
    total: int,
    saved: int,
    skipped_existing: int,
    failed: int,
    degenerate_meshes: list[dict[str, str]],
    missing_meshes: list[dict[str, str]],
    failed_models: list[dict[str, str]],
    interrupted: bool,
) -> None:
    log_payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "input_points_root": str(INPUT_POINTS_ROOT),
        "raw_mesh_root": str(raw_mesh_root),
        "output_root": str(OUTPUT_ROOT),
        "summary": {
            "total_models_seen": total,
            "saved": saved,
            "skipped_existing": skipped_existing,
            "failed": failed,
            "degenerate_non_watertight_count": len(degenerate_meshes),
            "missing_mesh_count": len(missing_meshes),
            "interrupted": interrupted,
        },
        "degenerate_meshes": degenerate_meshes,
        "missing_meshes": missing_meshes,
        "failed_models": failed_models,
    }

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(log_payload, f, indent=2)


def main() -> None:
    raw_mesh_root = resolve_raw_mesh_root()

    if QUIET_OPEN3D_LOGS:
        o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

    print("========================================")
    print("  EXPERIMENT 48: MEASURED NORMALS")
    print("========================================")
    print(f"Input points root: {INPUT_POINTS_ROOT}")
    print(f"Raw mesh root:     {raw_mesh_root}")
    print(f"Output root:       {OUTPUT_ROOT}")

    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    if not INPUT_POINTS_ROOT.exists():
        raise FileNotFoundError(f"Input points root not found: {INPUT_POINTS_ROOT}")

    if not raw_mesh_root.exists():
        raise FileNotFoundError(
            f"Raw mesh root not found: {raw_mesh_root}. "
            "Please configure SHAPENET_RAW_MESH_ROOT at the top of this script."
        )

    point_files = collect_point_cloud_files(INPUT_POINTS_ROOT)
    if not point_files:
        raise RuntimeError(f"No input point-cloud files found under: {INPUT_POINTS_ROOT}")

    total = len(point_files)
    saved = 0
    skipped_existing = 0
    failed = 0
    interrupted = False

    degenerate_meshes: list[dict[str, str]] = []
    missing_meshes: list[dict[str, str]] = []
    failed_models: list[dict[str, str]] = []

    try:
        for points_path in tqdm(point_files, desc="Computing measured normals", unit="model"):
            category = points_path.parent.name
            model_id = points_path.stem

            output_dir = OUTPUT_ROOT / category
            os.makedirs(output_dir, exist_ok=True)
            output_path = output_dir / f"{model_id}.npy"

            if output_path.exists():
                skipped_existing += 1
                continue

            mesh_path, searched_paths = resolve_mesh_path_for_model(raw_mesh_root, category, model_id)
            if mesh_path is None:
                failed += 1
                missing_meshes.append(
                    {
                        "category": category,
                        "model_id": model_id,
                        "expected_mesh_path": str(searched_paths[0]),
                        "searched_mesh_paths": [str(p) for p in searched_paths],
                    }
                )
                continue

            try:
                points = np.load(points_path).astype(np.float32)
                if points.ndim != 2 or points.shape != (4096, 3):
                    raise ValueError(f"Expected shape (4096, 3), got {points.shape}")

                normals, is_watertight = extract_mesh_normals_for_points(str(mesh_path), points)

                if normals.shape != (4096, 3):
                    raise ValueError(f"Normals shape mismatch, expected (4096, 3), got {normals.shape}")

                points_with_normals = np.concatenate([points, normals], axis=1).astype(np.float32)
                if points_with_normals.shape != (4096, 6):
                    raise ValueError(
                        f"Output shape mismatch, expected (4096, 6), got {points_with_normals.shape}"
                    )

                np.save(output_path, points_with_normals)
                saved += 1

                if not is_watertight:
                    degenerate_meshes.append(
                        {
                            "category": category,
                            "model_id": model_id,
                            "mesh_path": str(mesh_path),
                        }
                    )

            except Exception as exc:
                failed += 1
                failed_models.append(
                    {
                        "category": category,
                        "model_id": model_id,
                        "points_path": str(points_path),
                        "mesh_path": str(mesh_path),
                        "error": str(exc),
                    }
                )
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted by user. Writing partial log...")

    write_log(
        raw_mesh_root=raw_mesh_root,
        total=total,
        saved=saved,
        skipped_existing=skipped_existing,
        failed=failed,
        degenerate_meshes=degenerate_meshes,
        missing_meshes=missing_meshes,
        failed_models=failed_models,
        interrupted=interrupted,
    )

    print("\n========================================")
    print("Processing complete")
    print(f"Total models seen:          {total}")
    print(f"Saved:                      {saved}")
    print(f"Skipped existing:           {skipped_existing}")
    print(f"Failed:                     {failed}")
    print(f"Non-watertight meshes:      {len(degenerate_meshes)}")
    print(f"Missing meshes:             {len(missing_meshes)}")
    print(f"Interrupted:                {interrupted}")
    print(f"Degenerate log saved to:    {LOG_PATH}")
    print("========================================")


if __name__ == "__main__":
    main()
