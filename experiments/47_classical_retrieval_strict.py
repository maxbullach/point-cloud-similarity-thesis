# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 47: Classical Retrieval Evaluation on Strict Evaluation Sets

Recomputes classical geometric retrieval baselines using strict schema v2
evaluation sets with category-bound model entries.

For each strict eval set:
  - eval_set_geometric.json
  - eval_set_semantic.json
  - eval_set_random.json

Pipeline:
1. Load strict model_entries and resolve files from ShapeNet_4096_FPS_with_normals/ShapeNet_4096_FPS.
2. Slice loaded clouds to XYZ only (drop normals) for classical metrics.
3. Compute full symmetric 1000x1000 distance matrices for:
   - Chamfer Distance (CD)
   - Earth Mover's Distance (EMD)
   - APML
   - Hausdorff Distance
4. Evaluate retrieval metrics: mAP, P@1, P@5, P@10, P@20.
5. Save matrix checkpoints and per-set retrieval CSV files.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


# Ensure project root is importable when running as: python experiments/47_*.py
SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.metrics.geometric import (
    apml_torch,
    chamfer_distance_torch,
    hausdorff_distance_torch,
    sinkhorn_emd,
)


# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# --- Paths ---
NORMALS_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_with_normals"
EVAL_SETS_ROOT = PROJECT_ROOT / "data" / "evaluation_sets"
OUTPUT_DIR = PROJECT_ROOT / "results" / "final_retrieval_evaluation" / "geometric"


# --- Configuration ---
NUM_POINTS = 4096
NUM_CHANNELS_INPUT = 6
NUM_CHANNELS_CLASSICAL = 3
K_VALUES = [1, 5, 10, 20]

EVAL_SET_FILES = OrderedDict(
    {
        "geometric": "eval_set_geometric.json",
        "semantic": "eval_set_semantic.json",
        "random": "eval_set_random.json",
    }
)

DEFAULT_SET_NAMES = {
    "geometric": "SetGeometric",
    "semantic": "SetSemantic",
    "random": "SetRandom",
}

# Batch sizes tuned for 4096-point clouds with upper-triangle computation.
BATCH_SIZES = {
    "CD": 128,
    "Hausdorff": 128,
    "APML": 16,
    "EMD": 8,
}

GEOMETRIC_METRICS = OrderedDict(
    {
        "CD": chamfer_distance_torch,
        "EMD": sinkhorn_emd,
        "APML": apml_torch,
        "Hausdorff": hausdorff_distance_torch,
    }
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_eval_set(eval_json_path: Path) -> dict:
    with open(eval_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_and_load_clouds_strict(eval_spec: dict):
    """
    Resolve strict model entries and load XYZ-only point clouds.

    Returns:
        clouds: np.ndarray (N, 4096, 3)
        labels: np.ndarray (N,)
        resolved_entries: list[dict]
        cat_names: list[str]
    """
    categories = eval_spec["categories"]
    model_entries = eval_spec.get("model_entries")
    if not isinstance(model_entries, list):
        raise ValueError(
            "Evaluation set is missing required 'model_entries' list. "
            "Strict schema v2 is required."
        )

    cat_items = list(categories.items())
    cat_names = [name for _, name in cat_items]
    cat_lookup = {synset_id: (cat_idx, cat_name) for cat_idx, (synset_id, cat_name) in enumerate(cat_items)}

    resolved_entries = []
    seen_pairs = set()

    for item in model_entries:
        model_id = str(item.get("model_id", "")).strip()
        synset_id = str(item.get("synset_id", "")).strip()
        if not model_id or not synset_id:
            raise ValueError(f"Invalid model entry: {item}")

        if synset_id not in cat_lookup:
            raise ValueError(f"Unknown synset_id '{synset_id}' in model entry: {item}")

        pair = (synset_id, model_id)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate model entry detected: synset={synset_id} model_id={model_id}")
        seen_pairs.add(pair)

        cat_idx, cat_name = cat_lookup[synset_id]

        declared_category = item.get("category")
        if declared_category is not None and declared_category != cat_name:
            raise ValueError(
                f"Category mismatch for model_id={model_id}: declared={declared_category} expected={cat_name}"
            )

        declared_label = item.get("label")
        if declared_label is not None and int(declared_label) != cat_idx:
            raise ValueError(
                f"Label mismatch for model_id={model_id}: declared={declared_label} expected={cat_idx}"
            )

        file_path = NORMALS_ROOT / synset_id / f"{model_id}.npy"
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing model in normals folder: synset={synset_id} model_id={model_id}"
            )

        resolved_entries.append(
            {
                "model_id": model_id,
                "label": cat_idx,
                "synset_id": synset_id,
                "category": cat_name,
                "file_path": str(file_path),
            }
        )

    clouds = []
    labels = []

    for entry in tqdm(resolved_entries, desc="Loading clouds", leave=True):
        arr = np.load(entry["file_path"]).astype(np.float32)

        if arr.ndim != 2 or arr.shape[1] < NUM_CHANNELS_CLASSICAL:
            raise ValueError(
                f"Unexpected cloud shape for {entry['file_path']}: {arr.shape}. "
                f"Expected (*, >= {NUM_CHANNELS_CLASSICAL})"
            )

        if arr.shape[0] < NUM_POINTS:
            raise ValueError(
                f"Point count too small for {entry['file_path']}: {arr.shape[0]} < {NUM_POINTS}"
            )

        if arr.shape[0] > NUM_POINTS:
            arr = arr[:NUM_POINTS]

        # Classical metrics only use geometry, so explicitly drop normals.
        arr_xyz = arr[:, :NUM_CHANNELS_CLASSICAL]
        clouds.append(arr_xyz)
        labels.append(entry["label"])

    clouds_np = np.stack(clouds, axis=0)
    labels_np = np.asarray(labels, dtype=np.int64)

    log.info("Loaded strict clouds shape (XYZ only): %s", tuple(clouds_np.shape))
    return clouds_np, labels_np, resolved_entries, cat_names


def compute_geometric_matrix(
    clouds_tensor: torch.Tensor,
    metric_name: str,
    metric_func,
    set_name: str,
) -> torch.Tensor:
    """
    Compute a symmetric NxN distance matrix using upper-triangle computation.
    """
    n = clouds_tensor.shape[0]
    matrix = torch.zeros((n, n), dtype=torch.float32)
    batch_size = BATCH_SIZES.get(metric_name, 64)

    total_pairs = n * (n - 1) // 2
    computed_pairs = 0

    log.info(
        "%s - %s matrix computation started (n=%d, unique_pairs=%d, batch=%d, device=%s)",
        set_name,
        metric_name,
        n,
        total_pairs,
        batch_size,
        DEVICE,
    )

    for i in tqdm(range(n - 1), desc=f"{set_name} {metric_name}", leave=True):
        j_indices = torch.arange(i + 1, n)

        for j_start in range(0, len(j_indices), batch_size):
            j_batch = j_indices[j_start : j_start + batch_size]
            bsz = len(j_batch)

            batch_a = clouds_tensor[i].unsqueeze(0).expand(bsz, -1, -1).to(DEVICE)
            batch_b = clouds_tensor[j_batch].to(DEVICE)

            with torch.no_grad():
                try:
                    dists = metric_func(batch_a, batch_b)
                except RuntimeError as err:
                    if "out of memory" not in str(err).lower():
                        raise

                    log.warning(
                        "%s - %s OOM at row=%d batch_offset=%d. Retrying with single-pair fallback.",
                        set_name,
                        metric_name,
                        i,
                        j_start,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    dists_list = []
                    for k in range(bsz):
                        sa = clouds_tensor[i : i + 1].to(DEVICE)
                        sb = clouds_tensor[j_batch[k] : j_batch[k] + 1].to(DEVICE)
                        d = metric_func(sa, sb)
                        dists_list.append(d.cpu())
                        del sa, sb, d
                    dists = torch.cat(dists_list)

            dists_cpu = dists.detach().cpu().float()
            matrix[i, j_batch] = dists_cpu
            matrix[j_batch, i] = dists_cpu

            computed_pairs += bsz
            del batch_a, batch_b, dists

        if i % 25 == 0:
            progress = 100.0 * computed_pairs / max(total_pairs, 1)
            log.info("%s - %s progress: %.2f%% (%d/%d pairs)", set_name, metric_name, progress, computed_pairs, total_pairs)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    log.info("%s - %s matrix computation complete.", set_name, metric_name)
    return matrix


def compute_and_save_matrices(clouds_np: np.ndarray, set_name: str) -> dict[str, torch.Tensor]:
    clouds_tensor = torch.from_numpy(clouds_np)
    matrices = {}

    for metric_name, metric_func in GEOMETRIC_METRICS.items():
        out_path = OUTPUT_DIR / f"{set_name}_{metric_name}_matrix.pt"

        if out_path.exists():
            log.info("Loading cached matrix: %s", out_path)
            matrices[metric_name] = torch.load(out_path, map_location="cpu")
            continue

        matrix = compute_geometric_matrix(
            clouds_tensor=clouds_tensor,
            metric_name=metric_name,
            metric_func=metric_func,
            set_name=set_name,
        )
        torch.save(matrix, out_path)
        log.info("Saved matrix checkpoint: %s", out_path)
        matrices[metric_name] = matrix

    return matrices


def compute_ap(sorted_relevant: np.ndarray) -> float:
    if sorted_relevant.sum() == 0:
        return 0.0
    cumsum = np.cumsum(sorted_relevant)
    precision_at_k = cumsum / np.arange(1, len(sorted_relevant) + 1)
    return float((precision_at_k * sorted_relevant).sum() / sorted_relevant.sum())


def evaluate_retrieval_for_matrix(
    matrix_np: np.ndarray,
    labels: np.ndarray,
    cat_names: list[str],
) -> list[dict]:
    n = len(labels)

    cat_aps = {c: [] for c in range(len(cat_names))}
    cat_precisions = {c: {k: [] for k in K_VALUES} for c in range(len(cat_names))}

    for qi in tqdm(range(n), desc="Retrieval eval", leave=True):
        qi_label = labels[qi]
        dists = matrix_np[qi].copy()
        dists[qi] = np.inf

        sorted_idx = np.argsort(dists)
        relevance = labels[sorted_idx] == qi_label

        cat_aps[qi_label].append(compute_ap(relevance))
        for k in K_VALUES:
            cat_precisions[qi_label][k].append(float(relevance[:k].sum()) / k)

    rows = []
    for ci, cname in enumerate(cat_names):
        rows.append(
            {
                "Category": cname,
                "mAP": float(np.mean(cat_aps[ci])) if cat_aps[ci] else 0.0,
                "P@1": float(np.mean(cat_precisions[ci][1])) if cat_precisions[ci][1] else 0.0,
                "P@5": float(np.mean(cat_precisions[ci][5])) if cat_precisions[ci][5] else 0.0,
                "P@10": float(np.mean(cat_precisions[ci][10])) if cat_precisions[ci][10] else 0.0,
                "P@20": float(np.mean(cat_precisions[ci][20])) if cat_precisions[ci][20] else 0.0,
            }
        )

    all_aps = [ap for aps in cat_aps.values() for ap in aps]
    overall_p = {k: [] for k in K_VALUES}
    for ci in range(len(cat_names)):
        for k in K_VALUES:
            overall_p[k].extend(cat_precisions[ci][k])

    rows.append(
        {
            "Category": "Overall",
            "mAP": float(np.mean(all_aps)) if all_aps else 0.0,
            "P@1": float(np.mean(overall_p[1])) if overall_p[1] else 0.0,
            "P@5": float(np.mean(overall_p[5])) if overall_p[5] else 0.0,
            "P@10": float(np.mean(overall_p[10])) if overall_p[10] else 0.0,
            "P@20": float(np.mean(overall_p[20])) if overall_p[20] else 0.0,
        }
    )

    return rows


def evaluate_and_save_metrics(
    matrices: dict[str, torch.Tensor],
    labels: np.ndarray,
    cat_names: list[str],
    set_name: str,
    set_type: str,
) -> tuple[Path, list[dict]]:
    rows = []

    for metric_name, matrix in matrices.items():
        log.info("%s - Retrieval evaluation for %s started.", set_name, metric_name)
        matrix_np = matrix.numpy() if isinstance(matrix, torch.Tensor) else matrix

        metric_rows = evaluate_retrieval_for_matrix(
            matrix_np=matrix_np,
            labels=labels,
            cat_names=cat_names,
        )
        for row in metric_rows:
            rows.append(
                {
                    "Set": set_name,
                    "SetType": set_type,
                    "Metric": metric_name,
                    **row,
                }
            )

    out_csv = OUTPUT_DIR / f"retrieval_metrics_{set_name}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    log.info("Saved retrieval metrics CSV: %s", out_csv)
    return out_csv, rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        log.warning("CUDA not available. Computation will be extremely slow on CPU.")

    combined_rows = []

    for set_type, filename in EVAL_SET_FILES.items():
        eval_path = EVAL_SETS_ROOT / filename
        log.info("=" * 90)
        log.info("Processing strict eval set: %s (%s)", set_type, eval_path.name)
        log.info("=" * 90)

        eval_spec = load_eval_set(eval_path)
        set_name = eval_spec.get("set_name", DEFAULT_SET_NAMES[set_type])

        clouds, labels, resolved_entries, cat_names = resolve_and_load_clouds_strict(eval_spec)

        if len(clouds) == 0:
            log.error("No clouds loaded for %s. Skipping.", set_name)
            continue
        if len(clouds) != 1000:
            log.warning("Loaded %d models for %s (expected 1000).", len(clouds), set_name)

        matrices = compute_and_save_matrices(clouds_np=clouds, set_name=set_name)
        metrics_csv, set_rows = evaluate_and_save_metrics(
            matrices=matrices,
            labels=labels,
            cat_names=cat_names,
            set_name=set_name,
            set_type=set_type,
        )
        combined_rows.extend(set_rows)

        metadata = {
            "schema_version": 2,
            "set_name": set_name,
            "set_type": set_type,
            "eval_json": str(eval_path),
            "source_data_root": str(NORMALS_ROOT),
            "num_points": NUM_POINTS,
            "num_channels_input": NUM_CHANNELS_INPUT,
            "num_channels_used": NUM_CHANNELS_CLASSICAL,
            "k_values": K_VALUES,
            "batch_sizes": BATCH_SIZES,
            "num_expected_models": len(eval_spec.get("model_entries", [])),
            "num_loaded_models": int(len(clouds)),
            "categories": eval_spec.get("categories", {}),
            "resolved_entries": resolved_entries,
            "distance_matrices": {
                metric: str(OUTPUT_DIR / f"{set_name}_{metric}_matrix.pt")
                for metric in GEOMETRIC_METRICS.keys()
            },
            "metrics_csv": str(metrics_csv),
        }

        meta_path = OUTPUT_DIR / f"{set_name}_metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        log.info("Saved metadata JSON: %s", meta_path)

    if combined_rows:
        combined_csv = OUTPUT_DIR / "retrieval_metrics_all_sets.csv"
        pd.DataFrame(combined_rows).to_csv(combined_csv, index=False)
        log.info("Saved combined retrieval metrics CSV: %s", combined_csv)

    log.info("Experiment 47 complete.")


if __name__ == "__main__":
    main()
