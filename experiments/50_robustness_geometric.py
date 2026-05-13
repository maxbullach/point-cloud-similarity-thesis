# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 50: Robustness Retrieval with Classical Geometric Metrics

Evaluates retrieval on SetRandom only, across precomputed perturbed datasets:
  - rotated
  - jittered
  - shifted

Metrics:
  - Chamfer Distance
  - EMD (Sinkhorn)
  - APML
  - Hausdorff Distance

Important:
  The loader in this script intentionally does NOT apply any mean-centering,
  standardization, or normalization. This preserves shift perturbations.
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


SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.metrics.geometric import apml_torch, chamfer_distance_torch, hausdorff_distance_torch, sinkhorn_emd


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


EVAL_SET_PATH = PROJECT_ROOT / "data" / "evaluation_sets" / "eval_set_random.json"
RESULTS_DIR = PROJECT_ROOT / "results" / "robustness_tests"
RESULTS_CSV = RESULTS_DIR / "robustness_geometric.csv"

NUM_POINTS = 4096
NUM_CHANNELS = 6
K_VALUES = [1, 5, 10, 20]

DATASETS = OrderedDict(
    {
        "rotated": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_rotated",
        "jittered": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_jittered",
        "shifted": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_shifted",
    }
)

METRICS = OrderedDict(
    {
        "Chamfer": chamfer_distance_torch,
        "EMD": sinkhorn_emd,
        "APML": apml_torch,
        "Hausdorff": hausdorff_distance_torch,
    }
)

BATCH_SIZES = {
    "Chamfer": 128,
    "Hausdorff": 128,
    "APML": 16,
    "EMD": 8,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_eval_set(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_and_load_xyz(dataset_root: Path, eval_spec: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model_entries = eval_spec.get("model_entries")
    categories = eval_spec.get("categories", {})
    if not isinstance(model_entries, list):
        raise ValueError("Expected strict eval schema v2 with model_entries")

    cat_items = list(categories.items())
    cat_lookup = {synset: idx for idx, (synset, _) in enumerate(cat_items)}
    cat_names = [name for _, name in cat_items]

    xyz_clouds = []
    labels = []

    for entry in tqdm(model_entries, desc=f"Loading {dataset_root.name}", leave=True):
        model_id = str(entry["model_id"]).strip()
        synset_id = str(entry["synset_id"]).strip()
        src = dataset_root / synset_id / f"{model_id}.npy"

        if not src.exists():
            raise FileNotFoundError(f"Missing perturbed cloud: {src}")

        arr = np.load(src).astype(np.float32)
        if arr.ndim != 2 or arr.shape != (NUM_POINTS, NUM_CHANNELS):
            raise ValueError(f"Unexpected shape for {src}: {arr.shape}")

        # CRITICAL: no centering/normalization; preserve perturbations exactly as precomputed.
        xyz_clouds.append(arr[:, :3])
        labels.append(cat_lookup[synset_id])

    return np.stack(xyz_clouds, axis=0), np.asarray(labels, dtype=np.int64), cat_names


def compute_metric_matrix(clouds_xyz: np.ndarray, metric_name: str, metric_func) -> torch.Tensor:
    n = clouds_xyz.shape[0]
    batch_size = BATCH_SIZES.get(metric_name, 64)
    matrix = torch.zeros((n, n), dtype=torch.float32)

    clouds_t = torch.from_numpy(clouds_xyz)

    for i in tqdm(range(n - 1), desc=f"{metric_name} matrix", leave=True):
        j_indices = torch.arange(i + 1, n)
        for j_start in range(0, len(j_indices), batch_size):
            j_batch = j_indices[j_start : j_start + batch_size]
            bsz = len(j_batch)

            a = clouds_t[i].unsqueeze(0).expand(bsz, -1, -1).to(DEVICE)
            b = clouds_t[j_batch].to(DEVICE)

            with torch.no_grad():
                d = metric_func(a, b).detach().cpu().float()

            matrix[i, j_batch] = d
            matrix[j_batch, i] = d

            del a, b

        if torch.cuda.is_available() and i % 25 == 0:
            torch.cuda.empty_cache()

    return matrix


def compute_ap(sorted_relevant: np.ndarray) -> float:
    if sorted_relevant.sum() == 0:
        return 0.0
    cumsum = np.cumsum(sorted_relevant)
    precision_at_k = cumsum / np.arange(1, len(sorted_relevant) + 1)
    return float((precision_at_k * sorted_relevant).sum() / sorted_relevant.sum())


def evaluate_retrieval(matrix_np: np.ndarray, labels: np.ndarray, cat_names: list[str]) -> list[dict]:
    n = len(labels)

    cat_aps = {c: [] for c in range(len(cat_names))}
    cat_precisions = {c: {k: [] for k in K_VALUES} for c in range(len(cat_names))}

    for qi in range(n):
        qi_label = labels[qi]
        dists = matrix_np[qi].copy()
        dists[qi] = np.inf

        sorted_idx = np.argsort(dists)
        rel = labels[sorted_idx] == qi_label

        cat_aps[qi_label].append(compute_ap(rel))
        for k in K_VALUES:
            cat_precisions[qi_label][k].append(float(rel[:k].sum()) / k)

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


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        log.warning("CUDA not available. Geometric matrix computation may be very slow.")

    eval_spec = load_eval_set(EVAL_SET_PATH)
    set_name = eval_spec.get("set_name", "SetRandom")

    all_rows: list[dict] = []

    for dataset_key, dataset_root in DATASETS.items():
        log.info("=" * 80)
        log.info("Dataset: %s (%s)", dataset_key, dataset_root)
        log.info("=" * 80)

        if not dataset_root.exists():
            raise FileNotFoundError(f"Dataset root missing: {dataset_root}")

        clouds_xyz, labels, cat_names = resolve_and_load_xyz(dataset_root, eval_spec)

        for metric_name, metric_func in METRICS.items():
            log.info("Computing %s on %s", metric_name, dataset_key)
            matrix = compute_metric_matrix(clouds_xyz, metric_name, metric_func)
            eval_rows = evaluate_retrieval(matrix.numpy(), labels, cat_names)

            for row in eval_rows:
                all_rows.append(
                    {
                        "Set": set_name,
                        "SetType": "random",
                        "Perturbation": dataset_key,
                        "DistanceMetric": metric_name,
                        **row,
                    }
                )

    pd.DataFrame(all_rows).to_csv(RESULTS_CSV, index=False)
    log.info("Saved robustness results: %s", RESULTS_CSV)


if __name__ == "__main__":
    main()
