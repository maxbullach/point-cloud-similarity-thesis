# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 40: Retrieval Evaluation with PointNet++ on 3D Inputs

This script evaluates PointNet++ retrieval performance on three prebuilt evaluation sets:
  - eval_set_geometric.json
  - eval_set_semantic.json
  - eval_set_random.json

For each set:
1. Resolve the 1000-model pool from ShapeNet_4096_FPS_with_measured_normals.
2. Extract PointNet++ (MSG) features in batches with forced xyz-only input (3 channels).
3. Compute symmetric Cosine and L2 distance matrices using upper-triangle-only computation.
4. Evaluate retrieval with mAP, P@1, P@5, P@10.
5. Save matrices, metadata, and retrieval CSVs.
"""

import json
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
OUTPUT_DIR = PROJECT_ROOT / "results" / "final_retrieval_evaluation" / "pointnet2"

POINTNET2_CODE_DIR = PROJECT_ROOT / "models" / "PointNet2"
POINTNET2_WEIGHT = POINTNET2_CODE_DIR / "best_model_pointnet2_cls_msg.pth"


# --- Configuration ---
NUM_POINTS = 4096
NUM_CHANNELS = 6  # input files are xyz+normals
DEFAULT_POINTNET2_INPUT_CHANNELS = 3
FORCE_POINTNET2_INPUT_CHANNELS = 3  # Explicitly run PointNet++ on XYZ only.
FEATURE_BATCH_SIZE = 64
MATRIX_BATCH_SIZE = 512

K_VALUES = [1, 5, 10, 20]

EVAL_SET_FILES = OrderedDict(
    {
        "geometric": "eval_set_geometric.json",
        "semantic": "eval_set_semantic.json",
        "random": "eval_set_random.json",
    }
)


class PointNet2NormalsFeatureExtractor:
    """PointNet++ MSG wrapper configured for explicit XYZ-only input."""

    def __init__(self, model_path: Path):
        if str(POINTNET2_CODE_DIR) not in sys.path:
            sys.path.append(str(POINTNET2_CODE_DIR))

        from pointnet2_cls_msg import get_model  # pylint: disable=import-error  # pyright: ignore[reportMissingImports]

        if not model_path.exists():
            raise FileNotFoundError(f"PointNet++ weights not found: {model_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

        cleaned_state = OrderedDict()
        for key, value in state_dict.items():
            cleaned_state[key.replace("module.", "")] = value

        first_conv_key = "sa1.conv_blocks.0.0.weight"
        if first_conv_key not in cleaned_state:
            raise KeyError(f"Expected key '{first_conv_key}' not found in PointNet++ checkpoint")

        checkpoint_in_channels = int(cleaned_state[first_conv_key].shape[1])
        if checkpoint_in_channels not in {3, 6}:
            raise ValueError(
                f"Unsupported PointNet++ checkpoint input channels: {checkpoint_in_channels}. Expected 3 or 6."
            )

        self.input_channels = FORCE_POINTNET2_INPUT_CHANNELS
        if self.input_channels not in {3, 6}:
            raise ValueError(f"Unsupported FORCE_POINTNET2_INPUT_CHANNELS={self.input_channels}. Expected 3 or 6.")

        if checkpoint_in_channels != self.input_channels:
            if checkpoint_in_channels == 6 and self.input_channels == 3:
                # Convert xyz+normal checkpoint to xyz-only by dropping normal input weights.
                for key, tensor in list(cleaned_state.items()):
                    if key.startswith("sa1.conv_blocks") and key.endswith(".0.weight") and tensor.ndim == 4 and tensor.shape[1] == 6:
                        cleaned_state[key] = tensor[:, :3, :, :].contiguous()
            else:
                raise ValueError(
                    "Checkpoint/model input-channel mismatch is not supported: "
                    f"checkpoint={checkpoint_in_channels}, requested={self.input_channels}"
                )

        use_normals = self.input_channels == 6
        self.model = get_model(num_class=40, normal_channel=use_normals)

        self.model.load_state_dict(cleaned_state)
        self.model.to(self.device)
        self.model.eval()

        log.info(
            "PointNet++ MSG loaded on device=%s (checkpoint_in_channels=%d, input_channels=%d, normal_channel=%s)",
            self.device,
            checkpoint_in_channels,
            self.input_channels,
            use_normals,
        )

    def extract_features(self, clouds: np.ndarray, batch_size: int = FEATURE_BATCH_SIZE) -> torch.Tensor:
        """
        Extract features for all clouds.

        Args:
            clouds: (B, 4096, C) float32 where C is 3 (xyz) or 6 (xyz+normals).
            batch_size: inference batch size.

        Returns:
            torch.Tensor (B, 1024) on CPU.
        """
        if clouds.ndim != 3 or clouds.shape[1] != NUM_POINTS or clouds.shape[2] != self.input_channels:
            raise ValueError(f"Expected clouds shape (B, {NUM_POINTS}, {self.input_channels}), got {clouds.shape}")

        features = []
        logged_first_batch_shape = False

        with torch.no_grad():
            for start in tqdm(
                range(0, len(clouds), batch_size),
                desc="Feature extraction",
                leave=True,
            ):
                batch_np = clouds[start : start + batch_size]

                if not logged_first_batch_shape:
                    log.info("First batch tensor shape before model input: %s", tuple(batch_np.shape))
                    logged_first_batch_shape = True

                batch = torch.from_numpy(batch_np).float().to(self.device)  # (B, N, 3)
                batch = batch.transpose(1, 2).contiguous()  # (B, 3, N)

                _, l3_points = self.model(batch)
                feat = l3_points.view(batch.shape[0], -1)  # (B, 1024)
                features.append(feat.cpu())

        all_features = torch.cat(features, dim=0)
        log.info("Feature extraction completed. Feature tensor shape: %s", tuple(all_features.shape))
        return all_features


def load_eval_set(eval_json_path: Path) -> dict:
    with open(eval_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_and_load_clouds(eval_spec: dict, pointnet2_input_channels: int):
    """
    Resolve category-bound model entries to files and load clouds.

    Returns:
        clouds: np.ndarray (N, 4096, 6)
        labels: np.ndarray (N,)
        resolved_entries: list[dict]
        missing_ids: list[str]
        cat_names: list[str]
    """
    categories = eval_spec["categories"]
    if pointnet2_input_channels not in {DEFAULT_POINTNET2_INPUT_CHANNELS, NUM_CHANNELS}:
        raise ValueError(
            f"Unsupported pointnet2_input_channels={pointnet2_input_channels}. Expected {DEFAULT_POINTNET2_INPUT_CHANNELS} or {NUM_CHANNELS}."
        )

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

    for entry in resolved_entries:
        arr = np.load(entry["file_path"]).astype(np.float32)

        if arr.ndim != 2 or arr.shape[1] != NUM_CHANNELS:
            raise ValueError(f"Unexpected cloud shape for {entry['file_path']}: {arr.shape}. Expected (*, 6)")

        if arr.shape[0] < NUM_POINTS:
            raise ValueError(
                f"Point count too small for {entry['file_path']}: {arr.shape[0]} < {NUM_POINTS}"
            )

        if arr.shape[0] > NUM_POINTS:
            arr = arr[:NUM_POINTS]

        if pointnet2_input_channels == DEFAULT_POINTNET2_INPUT_CHANNELS:
            cloud = arr[:, :DEFAULT_POINTNET2_INPUT_CHANNELS]
        else:
            cloud = arr[:, :NUM_CHANNELS]

        clouds.append(cloud)
        labels.append(entry["label"])

    clouds_np = np.stack(clouds, axis=0)
    labels_np = np.asarray(labels, dtype=np.int64)

    log.info("Loaded clouds tensor shape: %s", tuple(clouds_np.shape))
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

    extractor = PointNet2NormalsFeatureExtractor(model_path=POINTNET2_WEIGHT)
    combined_metric_rows = []

    for eval_key, eval_filename in EVAL_SET_FILES.items():
        eval_path = EVAL_SETS_ROOT / eval_filename
        log.info("=" * 80)
        log.info("Processing evaluation set: %s (%s)", eval_key, eval_path.name)
        log.info("=" * 80)

        eval_spec = load_eval_set(eval_path)
        set_name = eval_spec.get("set_name", eval_key)

        clouds, labels, resolved_entries, missing_ids, cat_names = resolve_and_load_clouds(
            eval_spec,
            pointnet2_input_channels=extractor.input_channels,
        )

        if len(clouds) == 0:
            log.error("No valid clouds loaded for set=%s. Skipping.", set_name)
            continue

        if len(clouds) != 1000:
            log.warning("Loaded %d models for %s (expected 1000).", len(clouds), set_name)

        features = extractor.extract_features(clouds, batch_size=FEATURE_BATCH_SIZE)

        cosine_matrix_path = OUTPUT_DIR / f"{set_name}_PointNet2_Cosine_matrix.pt"
        l2_matrix_path = OUTPUT_DIR / f"{set_name}_PointNet2_L2_matrix.pt"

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
            "num_channels": NUM_CHANNELS,
            "pointnet2_input_channels": extractor.input_channels,
            "feature_batch_size": FEATURE_BATCH_SIZE,
            "matrix_batch_size": MATRIX_BATCH_SIZE,
            "num_expected_models": len(eval_spec.get("model_entries", [])),
            "num_loaded_models": int(len(clouds)),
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

    log.info("Experiment 40 complete.")


if __name__ == "__main__":
    main()