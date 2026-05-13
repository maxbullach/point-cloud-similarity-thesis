# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 51: Robustness Retrieval with PointNet2 (XYZ-only Inputs)

Evaluates SetRandom retrieval on precomputed perturbed datasets:
  - rotated
  - jittered
  - shifted

Important:
  The loader intentionally does NOT apply mean-centering, standardization, or
  normalization so translation perturbations remain intact.
"""

from __future__ import annotations

import json
import importlib
import logging
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm


SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


EVAL_SET_PATH = PROJECT_ROOT / "data" / "evaluation_sets" / "eval_set_random.json"
RESULTS_DIR = PROJECT_ROOT / "results" / "robustness_tests"
RESULTS_CSV = RESULTS_DIR / "robustness_pointnet2.csv"

POINTNET2_CODE_DIR = PROJECT_ROOT / "models" / "PointNet2"
POINTNET2_WEIGHT = POINTNET2_CODE_DIR / "best_model_pointnet2_cls_msg.pth"

NUM_POINTS = 4096
NUM_CHANNELS_FILE = 6  # input files are 6D; we slice to 3 for xyz-only
POINTNET2_INPUT_CHANNELS = 3
FORCE_POINTNET2_INPUT_CHANNELS = 3  # Explicitly run PointNet2 on XYZ only.
FEATURE_BATCH_SIZE = 64
MATRIX_BATCH_SIZE = 512
K_VALUES = [1, 5, 10, 20]

DATASETS = OrderedDict(
    {
        "rotated": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_rotated",
        "jittered": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_jittered",
        "shifted": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_shifted",
    }
)


class PointNet2FeatureExtractor:
    """PointNet2-MSG feature extractor with normal_channel=False for xyz-only input."""

    def __init__(self, checkpoint_path: Path):
        if str(POINTNET2_CODE_DIR) not in sys.path:
            sys.path.append(str(POINTNET2_CODE_DIR))

        module = importlib.import_module("pointnet2_cls_msg")
        get_model = module.get_model

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = get_model(num_class=40, normal_channel=False)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"PointNet2 weights not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
        cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}

        first_conv_key = "sa1.conv_blocks.0.0.weight"
        if first_conv_key not in cleaned:
            raise KeyError(f"Expected key '{first_conv_key}' not found in PointNet2 checkpoint")

        checkpoint_in_channels = int(cleaned[first_conv_key].shape[1])
        if checkpoint_in_channels not in {3, 6}:
            raise ValueError(
                f"Unsupported PointNet2 checkpoint input channels: {checkpoint_in_channels}. Expected 3 or 6."
            )

        if FORCE_POINTNET2_INPUT_CHANNELS != 3:
            raise ValueError(
                f"This experiment is fixed to XYZ-only input. Got FORCE_POINTNET2_INPUT_CHANNELS={FORCE_POINTNET2_INPUT_CHANNELS}"
            )

        if checkpoint_in_channels == 6:
            # Convert xyz+normal checkpoint to xyz-only by dropping normal input weights.
            for key, tensor in list(cleaned.items()):
                if key.startswith("sa1.conv_blocks") and key.endswith(".0.weight") and tensor.ndim == 4 and tensor.shape[1] == 6:
                    cleaned[key] = tensor[:, :3, :, :].contiguous()
        elif checkpoint_in_channels != FORCE_POINTNET2_INPUT_CHANNELS:
            raise ValueError(
                "Checkpoint/model input-channel mismatch is not supported: "
                f"checkpoint={checkpoint_in_channels}, requested={FORCE_POINTNET2_INPUT_CHANNELS}"
            )

        self.model.load_state_dict(cleaned)
        self.model.to(self.device)
        self.model.eval()

        log.info(
            "PointNet2 loaded on %s (checkpoint_in_channels=%d, input_channels=%d, normal_channel=False)",
            self.device,
            checkpoint_in_channels,
            FORCE_POINTNET2_INPUT_CHANNELS,
        )

    def extract_features(self, clouds_xyz: np.ndarray, batch_size: int = FEATURE_BATCH_SIZE) -> torch.Tensor:
        if clouds_xyz.ndim != 3 or clouds_xyz.shape[1:] != (NUM_POINTS, POINTNET2_INPUT_CHANNELS):
            raise ValueError(f"Expected shape (B, {NUM_POINTS}, {POINTNET2_INPUT_CHANNELS}), got {clouds_xyz.shape}")

        out = []
        with torch.no_grad():
            for start in tqdm(range(0, len(clouds_xyz), batch_size), desc="Feature extraction", leave=True):
                batch = torch.from_numpy(clouds_xyz[start : start + batch_size]).float().to(self.device)
                batch = batch.transpose(1, 2).contiguous()  # (B, 3, N)
                _, l3 = self.model(batch)
                out.append(l3.view(batch.shape[0], -1).cpu())
        return torch.cat(out, dim=0)


def load_eval_set(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_and_load_clouds(dataset_root: Path, eval_spec: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model_entries = eval_spec.get("model_entries")
    categories = eval_spec.get("categories", {})
    if not isinstance(model_entries, list):
        raise ValueError("Expected strict eval schema v2 with model_entries")

    cat_items = list(categories.items())
    cat_lookup = {synset: idx for idx, (synset, _) in enumerate(cat_items)}
    cat_names = [name for _, name in cat_items]

    clouds = []
    labels = []

    for entry in tqdm(model_entries, desc=f"Loading {dataset_root.name}", leave=True):
        model_id = str(entry["model_id"]).strip()
        synset_id = str(entry["synset_id"]).strip()
        src = dataset_root / synset_id / f"{model_id}.npy"

        if not src.exists():
            raise FileNotFoundError(f"Missing perturbed cloud: {src}")

        arr = np.load(src).astype(np.float32)
        if arr.ndim != 2 or arr.shape[0] != NUM_POINTS or arr.shape[1] < POINTNET2_INPUT_CHANNELS:
            raise ValueError(f"Unexpected shape for {src}: {arr.shape}")

        # Use xyz only, discard normals — consistent with experiment 40.
        # CRITICAL: no centering/standardization.
        clouds.append(arr[:, :POINTNET2_INPUT_CHANNELS])
        labels.append(cat_lookup[synset_id])

    return np.stack(clouds, axis=0), np.asarray(labels, dtype=np.int64), cat_names


def compute_symmetric_distance_matrix(features: torch.Tensor, metric: str) -> torch.Tensor:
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

        for start in range(0, len(j_indices), MATRIX_BATCH_SIZE):
            jb = j_indices[start : start + MATRIX_BATCH_SIZE]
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
        log.warning("CUDA not available. This run may be slow.")

    eval_spec = load_eval_set(EVAL_SET_PATH)
    set_name = eval_spec.get("set_name", "SetRandom")

    extractor = PointNet2FeatureExtractor(POINTNET2_WEIGHT)
    all_rows: list[dict] = []

    for dataset_key, dataset_root in DATASETS.items():
        log.info("=" * 80)
        log.info("Dataset: %s (%s)", dataset_key, dataset_root)
        log.info("=" * 80)

        clouds, labels, cat_names = resolve_and_load_clouds(dataset_root, eval_spec)
        features = extractor.extract_features(clouds, batch_size=FEATURE_BATCH_SIZE)  # clouds are (B, N, 3)

        for metric_name in ["cosine", "l2"]:
            matrix = compute_symmetric_distance_matrix(features, metric=metric_name)
            rows = evaluate_retrieval(matrix.numpy(), labels, cat_names)
            for row in rows:
                all_rows.append(
                    {
                        "Set": set_name,
                        "SetType": "random",
                        "Perturbation": dataset_key,
                        "DistanceMetric": metric_name.capitalize(),
                        **row,
                    }
                )

    pd.DataFrame(all_rows).to_csv(RESULTS_CSV, index=False)
    log.info("Saved robustness results: %s", RESULTS_CSV)


if __name__ == "__main__":
    main()
