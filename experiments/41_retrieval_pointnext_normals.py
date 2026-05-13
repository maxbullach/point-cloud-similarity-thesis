# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 41: Retrieval Evaluation with PointNeXt on ShapeNet Normals Dataset

This script evaluates PointNeXt retrieval performance on three prebuilt evaluation sets:
  - eval_set_geometric.json
  - eval_set_semantic.json
  - eval_set_random.json

Data source is the same as Experiment 40:
    data/ShapeNet_4096_FPS_with_measured_normals

For each set:
1. Resolve the 1000-model pool from ShapeNet_4096_FPS_with_measured_normals.
2. Convert loaded clouds from 6D (xyz + normals) to 3D xyz for PointNeXt.
3. Extract PointNeXt features in batches.
4. Compute symmetric Cosine and L2 distance matrices using upper-triangle-only computation.
5. Evaluate retrieval with mAP, P@1, P@5, P@10.
6. Save matrices, metadata, and retrieval CSVs.
"""

import json
import logging
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm


# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# --- Paths ---
SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent
NORMALS_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_with_measured_normals"
EVAL_SETS_ROOT = PROJECT_ROOT / "data" / "evaluation_sets"
OUTPUT_DIR = PROJECT_ROOT / "results" / "final_retrieval_evaluation" / "pointnext"

# Ensure project imports resolve when script is run directly.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.models import PointNeXtWrapper


# --- Configuration ---
NUM_POINTS = 4096
NUM_CHANNELS_INPUT = 6
POINTNEXT_INPUT_CHANNELS = 3
FEATURE_BATCH_SIZE = 32
MATRIX_BATCH_SIZE = 512

K_VALUES = [1, 5, 10, 20]

# Optional explicit override. Keep None to let PointNeXtWrapper auto-discover.
POINTNEXT_CHECKPOINT = None
POINTNEXT_CONFIG = None

EVAL_SET_FILES = OrderedDict(
    {
        "geometric": "eval_set_geometric.json",
        "semantic": "eval_set_semantic.json",
        "random": "eval_set_random.json",
    }
)


def get_effective_normals_root(categories: dict) -> Path:
    """
    Resolve the actual root that contains per-synset folders.

    Some setups store files directly under ShapeNet_4096_FPS_with_measured_normals/<synset>,
    while others add one extra nesting level:
    ShapeNet_4096_FPS_with_measured_normals/ShapeNet_4096_FPS/<synset>.
    """
    category_ids = list(categories.keys())
    if not category_ids:
        return NORMALS_ROOT

    direct_hit = (NORMALS_ROOT / category_ids[0]).is_dir()
    nested_root = NORMALS_ROOT / "ShapeNet_4096_FPS"
    nested_hit = (nested_root / category_ids[0]).is_dir()

    if direct_hit:
        return NORMALS_ROOT
    if nested_hit:
        return nested_root

    log.warning(
        "Could not verify normals root layout for category=%s. Falling back to %s",
        category_ids[0],
        NORMALS_ROOT,
    )
    return NORMALS_ROOT


class PointNeXtFeatureExtractor:
    """PointNeXt wrapper configured for xyz-only input."""

    def __init__(self, checkpoint_path: Optional[str] = POINTNEXT_CHECKPOINT, config_path: Optional[str] = POINTNEXT_CONFIG):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = PointNeXtWrapper(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            device=self.device,
        )
        log.info(
            "PointNeXt loaded on device=%s, checkpoint=%s",
            self.device,
            self.model.checkpoint_path,
        )

    def extract_features(self, clouds_xyz: np.ndarray, batch_size: int = FEATURE_BATCH_SIZE) -> torch.Tensor:
        """
        Extract features for all clouds.

        Args:
            clouds_xyz: (B, 4096, 3) float32.
            batch_size: inference batch size.

        Returns:
            torch.Tensor (B, D) on CPU.
        """
        if clouds_xyz.ndim != 3 or clouds_xyz.shape[1] != NUM_POINTS or clouds_xyz.shape[2] != POINTNEXT_INPUT_CHANNELS:
            raise ValueError(
                f"Expected clouds shape (B, {NUM_POINTS}, {POINTNEXT_INPUT_CHANNELS}), got {clouds_xyz.shape}"
            )

        with torch.no_grad():
            feats = self.model.get_batch_features(clouds_xyz, batch_size=batch_size)

        feats_cpu = feats.detach().cpu()
        log.info("Feature extraction completed. Feature tensor shape: %s", tuple(feats_cpu.shape))
        return feats_cpu


def load_eval_set(eval_json_path: Path) -> dict:
    with open(eval_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_and_load_clouds(eval_spec: dict):
    """
    Resolve category-bound model entries to files and load clouds.

    Returns:
        clouds_xyz: np.ndarray (N, 4096, 3)
        labels: np.ndarray (N,)
        resolved_entries: list[dict]
        missing_ids: list[str]
        cat_names: list[str]
    """
    categories = eval_spec["categories"]
    model_entries = eval_spec.get("model_entries")
    if not isinstance(model_entries, list):
        raise ValueError(
            "Evaluation set is missing required 'model_entries' list. "
            "Strict schema v2 is required."
        )

    effective_normals_root = get_effective_normals_root(categories)
    log.info("Using normals root: %s", effective_normals_root)

    cat_items = list(categories.items())
    cat_names = [name for _, name in cat_items]
    cat_lookup = {synset_id: (cat_idx, cat_name) for cat_idx, (synset_id, cat_name) in enumerate(cat_items)}

    resolved_entries = []
    missing_ids = []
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

        file_path = effective_normals_root / synset_id / f"{model_id}.npy"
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

    clouds_xyz = []
    labels = []

    for entry in resolved_entries:
        arr = np.load(entry["file_path"]).astype(np.float32)

        if arr.ndim != 2 or arr.shape[1] != NUM_CHANNELS_INPUT:
            raise ValueError(
                f"Unexpected cloud shape for {entry['file_path']}: {arr.shape}. "
                f"Expected (*, {NUM_CHANNELS_INPUT})"
            )

        if arr.shape[0] < NUM_POINTS:
            raise ValueError(
                f"Point count too small for {entry['file_path']}: {arr.shape[0]} < {NUM_POINTS}"
            )

        if arr.shape[0] > NUM_POINTS:
            arr = arr[:NUM_POINTS]

        # PointNeXt wrapper currently expects xyz only.
        xyz = arr[:, :POINTNEXT_INPUT_CHANNELS]

        clouds_xyz.append(xyz)
        labels.append(entry["label"])

    if not clouds_xyz:
        empty_clouds = np.empty((0, NUM_POINTS, POINTNEXT_INPUT_CHANNELS), dtype=np.float32)
        empty_labels = np.empty((0,), dtype=np.int64)
        log.warning("No clouds could be loaded after ID resolution.")
        return empty_clouds, empty_labels, resolved_entries, missing_ids, cat_names

    clouds_np = np.stack(clouds_xyz, axis=0)
    labels_np = np.asarray(labels, dtype=np.int64)

    log.info("Loaded PointNeXt input tensor shape: %s", tuple(clouds_np.shape))
    return clouds_np, labels_np, resolved_entries, missing_ids, cat_names


def compute_symmetric_distance_matrix(
    features: torch.Tensor,
    metric: str,
    batch_size: int = MATRIX_BATCH_SIZE,
) -> torch.Tensor:
    """
    Compute symmetric distance matrix using only upper triangle, then mirror.

    Args:
        features: (N, D) tensor on CPU.
        metric: "cosine" or "l2".
        batch_size: pair batch size along j-axis.

    Returns:
        torch.Tensor (N, N) on CPU.
    """
    if metric not in {"cosine", "l2"}:
        raise ValueError(f"Unsupported metric: {metric}")

    n = features.shape[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = features.to(device)

    if metric == "cosine":
        feats = F.normalize(feats, p=2, dim=1)

    matrix = torch.zeros((n, n), dtype=torch.float32, device=device)

    for i in tqdm(range(n - 1), desc=f"Distance matrix ({metric})", leave=True):
        fi = feats[i]
        j_indices = torch.arange(i + 1, n, device=device)

        for start in range(0, len(j_indices), batch_size):
            jb = j_indices[start : start + batch_size]
            fj = feats[jb]

            if metric == "cosine":
                d = 1.0 - torch.sum(fi.unsqueeze(0) * fj, dim=1)
                d = torch.clamp(d, min=0.0, max=2.0)
            else:
                d = torch.norm(fj - fi.unsqueeze(0), dim=1, p=2)

            matrix[i, jb] = d
            matrix[jb, i] = d

    return matrix.cpu()


def compute_ap(sorted_relevant: np.ndarray) -> float:
    if sorted_relevant.sum() == 0:
        return 0.0
    cumsum = np.cumsum(sorted_relevant)
    precision_at_k = cumsum / np.arange(1, len(sorted_relevant) + 1)
    return float((precision_at_k * sorted_relevant).sum() / sorted_relevant.sum())


def evaluate_retrieval(distance_matrix: np.ndarray, labels: np.ndarray, cat_names: list[str]) -> list[dict]:
    n = len(labels)

    cat_aps = {c: [] for c in range(len(cat_names))}
    cat_precisions = {c: {k: [] for k in K_VALUES} for c in range(len(cat_names))}

    for qi in range(n):
        qi_label = labels[qi]
        dists = distance_matrix[qi].copy()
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


def save_distance_matrix(matrix: torch.Tensor, out_path: Path):
    torch.save(matrix, out_path)
    log.info("Checkpointed distance matrix to disk: %s", out_path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        log.warning("CUDA not available. Script will run on CPU and may be very slow.")

    extractor = PointNeXtFeatureExtractor(
        checkpoint_path=POINTNEXT_CHECKPOINT,
        config_path=POINTNEXT_CONFIG,
    )
    combined_metric_rows = []

    for eval_key, eval_filename in EVAL_SET_FILES.items():
        eval_path = EVAL_SETS_ROOT / eval_filename
        log.info("=" * 80)
        log.info("Processing evaluation set: %s (%s)", eval_key, eval_path.name)
        log.info("=" * 80)

        eval_spec = load_eval_set(eval_path)
        set_name = eval_spec.get("set_name", eval_key)

        clouds_xyz, labels, resolved_entries, missing_ids, cat_names = resolve_and_load_clouds(eval_spec)

        if len(clouds_xyz) == 0:
            log.error("No valid clouds loaded for set=%s. Skipping.", set_name)
            continue

        if len(clouds_xyz) != 1000:
            log.warning("Loaded %d models for %s (expected 1000).", len(clouds_xyz), set_name)

        features = extractor.extract_features(clouds_xyz, batch_size=FEATURE_BATCH_SIZE)

        cosine_matrix_path = OUTPUT_DIR / f"{set_name}_PointNeXt_Cosine_matrix.pt"
        l2_matrix_path = OUTPUT_DIR / f"{set_name}_PointNeXt_L2_matrix.pt"

        cosine_matrix = compute_symmetric_distance_matrix(
            features=features,
            metric="cosine",
            batch_size=MATRIX_BATCH_SIZE,
        )
        save_distance_matrix(cosine_matrix, cosine_matrix_path)

        l2_matrix = compute_symmetric_distance_matrix(
            features=features,
            metric="l2",
            batch_size=MATRIX_BATCH_SIZE,
        )
        save_distance_matrix(l2_matrix, l2_matrix_path)

        set_rows = []
        for metric_name, matrix in [("Cosine", cosine_matrix), ("L2", l2_matrix)]:
            eval_rows = evaluate_retrieval(matrix.numpy(), labels, cat_names)
            for row in eval_rows:
                enriched = {
                    "Set": set_name,
                    "SetType": eval_key,
                    "DistanceMetric": metric_name,
                    **row,
                }
                set_rows.append(enriched)
                combined_metric_rows.append(enriched)

        metrics_csv_path = OUTPUT_DIR / f"retrieval_metrics_{set_name}.csv"
        pd.DataFrame(set_rows).to_csv(metrics_csv_path, index=False)
        log.info("Saved retrieval metrics CSV: %s", metrics_csv_path)

        metadata = {
            "schema_version": 2,
            "set_type": eval_key,
            "set_name": set_name,
            "eval_json": str(eval_path),
            "source_normals_root": str(NORMALS_ROOT),
            "num_points": NUM_POINTS,
            "num_channels_input": NUM_CHANNELS_INPUT,
            "pointnext_input_channels": POINTNEXT_INPUT_CHANNELS,
            "feature_batch_size": FEATURE_BATCH_SIZE,
            "matrix_batch_size": MATRIX_BATCH_SIZE,
            "resolved_checkpoint": str(extractor.model.checkpoint_path),
            "num_expected_models": len(eval_spec.get("model_entries", [])),
            "num_loaded_models": int(len(clouds_xyz)),
            "missing_model_ids": missing_ids,
            "categories": eval_spec.get("categories", {}),
            "resolved_entries": resolved_entries,
            "distance_matrices": {
                "cosine": str(cosine_matrix_path),
                "l2": str(l2_matrix_path),
            },
            "metrics_csv": str(metrics_csv_path),
        }

        metadata_path = OUTPUT_DIR / f"{set_name}_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        log.info("Saved metadata JSON: %s", metadata_path)

    if combined_metric_rows:
        combined_csv = OUTPUT_DIR / "retrieval_metrics_all_sets.csv"
        pd.DataFrame(combined_metric_rows).to_csv(combined_csv, index=False)
        log.info("Saved combined retrieval metrics CSV: %s", combined_csv)

    log.info("Experiment 41 complete.")


if __name__ == "__main__":
    main()
