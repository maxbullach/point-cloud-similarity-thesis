# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 57: Anomaly Detection Redo on Anomaly-ShapeNet-v2

This experiment redoes Experiment 35 with the current metric/model stack:
  - Geometric: Chamfer, EMD (Sinkhorn), APML, Hausdorff
  - Learned: PointNet2-MSG, PointNeXt, DGCNN

Protocol:
  1) Build reference set from category/train and test set from category/test.
  2) Compute 1-NN anomaly score per test cloud:
       score(x) = min_{r in train} distance(x, r)
  3) Label rule for test files:
       filename contains "positive" -> good (0), else anomaly (1)
  4) Evaluate AUROC per category and metric/model.

Outputs:
  - results/57/auroc_scores.csv
  - results/57/anomaly_scores.csv
  - results/57/roc_curves_<category>.png
  - results/57/temp_scores_<metric_or_model>_<category>.pt
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Add project root to path
SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

sys.path.insert(0, os.path.join(str(PROJECT_ROOT), 'src'))

# Apply thesis style
from thesis_style import apply_thesis_style, METRIC_COLORS, MODEL_COLORS, FIGSIZE
apply_thesis_style()

from src.metrics.geometric import apml_torch, chamfer_distance_torch, hausdorff_distance_torch, sinkhorn_emd
from src.models import DGCNNWrapper, PointNeXtWrapper
from src.sampling import farthest_point_sampling


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


SEED = 42
NUM_POINTS = 4096

DATA_ROOT = PROJECT_ROOT / "data" / "Anomaly-ShapeNet-v2" / "dataset" / "pcd"
OUTPUT_DIR = PROJECT_ROOT / "results" / "57"

POINTNET2_CODE_DIR = PROJECT_ROOT / "models" / "PointNet2"
POINTNET2_WEIGHT = POINTNET2_CODE_DIR / "best_model_pointnet2_cls_msg.pth"

POINTNEXT_CHECKPOINT = None
POINTNEXT_CONFIG = None
DGCNN_CHECKPOINT = None

GEOMETRIC_BATCH_SIZES = {
    "CD": 64,
    "Hausdorff": 32,
    "EMD": 8,
    "APML": 16,
}
FEATURE_BATCH_SIZES = {
    "PointNet2-MSG": 64,
    "PointNeXt": 32,
    "DGCNN": 32,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RNG = np.random.default_rng(SEED)


def sanitize_name(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


def list_categories(root: Path) -> list[str]:
    if not root.exists():
        raise FileNotFoundError(f"Anomaly dataset root not found: {root}")

    cats = []
    for name in sorted(os.listdir(root)):
        train_dir = root / name / "train"
        test_dir = root / name / "test"
        if train_dir.is_dir() and test_dir.is_dir():
            cats.append(name)
    return cats


# ============================================================
# Data Loading
# ============================================================

def read_pcd_binary(filepath: Path) -> np.ndarray:
    """Read binary PCD with FIELDS x y z and return float32 array (N, 3)."""
    with open(filepath, "rb") as f:
        num_points = None
        found_data = False

        while True:
            line = f.readline()
            if not line:
                break
            text = line.decode("ascii", errors="replace").strip()
            if text.startswith("POINTS"):
                parts = text.split()
                if len(parts) >= 2:
                    num_points = int(parts[1])
            if text.startswith("DATA"):
                found_data = True
                break

        if not found_data:
            raise ValueError(f"No DATA section found in PCD file: {filepath}")
        if num_points is None or num_points <= 0:
            raise ValueError(f"Invalid POINTS header in PCD file: {filepath}")

        raw = np.frombuffer(f.read(), dtype=np.float32)

    expected = num_points * 3
    if raw.size < expected:
        raise ValueError(
            f"PCD payload too small for {filepath}: expected >= {expected} float32 values, got {raw.size}"
        )

    return raw[:expected].reshape(num_points, 3)


def normalize_point_count(points_xyz: np.ndarray, target_points: int = NUM_POINTS) -> np.ndarray:
    n = int(points_xyz.shape[0])
    if n == target_points:
        return points_xyz
    if n > target_points:
        return farthest_point_sampling(points_xyz, target_points)

    # Rare fallback path: duplicate random points if cloud is smaller than target.
    add = target_points - n
    idx = RNG.choice(n, size=add, replace=True)
    padded = np.concatenate([points_xyz, points_xyz[idx]], axis=0)
    return padded


def load_and_downsample(filepath: Path) -> np.ndarray:
    pts = read_pcd_binary(filepath)
    pts = normalize_point_count(pts, target_points=NUM_POINTS)
    return pts.astype(np.float32)


def load_category_data(category: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Returns:
      ref_clouds: (N_ref, NUM_POINTS, 3)
      test_clouds: (N_test, NUM_POINTS, 3)
      test_labels: (N_test,), good=0 anomaly=1
      test_names: file names for test samples
    """
    train_dir = DATA_ROOT / category / "train"
    test_dir = DATA_ROOT / category / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"Missing train/test directories for category: {category}")

    ref_files = sorted([f for f in os.listdir(train_dir) if f.endswith(".pcd")])
    test_files = sorted([f for f in os.listdir(test_dir) if f.endswith(".pcd")])

    if not ref_files:
        raise ValueError(f"No train .pcd files found for category: {category}")
    if not test_files:
        raise ValueError(f"No test .pcd files found for category: {category}")

    ref_clouds = np.stack([load_and_downsample(train_dir / f) for f in ref_files], axis=0)

    test_clouds_list = []
    test_labels_list = []
    test_names = []
    for fname in test_files:
        cloud = load_and_downsample(test_dir / fname)
        test_clouds_list.append(cloud)
        label = 0 if "positive" in fname.lower() else 1
        test_labels_list.append(label)
        test_names.append(fname)

    test_clouds = np.stack(test_clouds_list, axis=0)
    test_labels = np.asarray(test_labels_list, dtype=np.int64)
    return ref_clouds, test_clouds, test_labels, test_names


# ============================================================
# Checkpointing
# ============================================================

def checkpoint_path(metric_name: str, category: str) -> Path:
    return OUTPUT_DIR / f"temp_scores_{sanitize_name(metric_name)}_{sanitize_name(category)}.pt"


def load_checkpoint(metric_name: str, category: str) -> np.ndarray | None:
    path = checkpoint_path(metric_name, category)
    if not path.exists():
        return None

    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")

    if isinstance(tensor, torch.Tensor):
        out = tensor.numpy()
    else:
        out = np.asarray(tensor, dtype=np.float32)

    log.info("  Loaded checkpoint %s", path.name)
    return out.astype(np.float32)


def save_checkpoint(scores: np.ndarray, metric_name: str, category: str) -> None:
    path = checkpoint_path(metric_name, category)
    torch.save(torch.from_numpy(scores.astype(np.float32)), path)
    log.info("  Saved checkpoint %s", path.name)


# ============================================================
# Distance Computation
# ============================================================

def compute_nn_scores_geometric(
    ref_tensor: torch.Tensor,
    test_tensor: torch.Tensor,
    metric_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    metric_name: str,
    batch_size: int,
) -> np.ndarray:
    """Compute 1-NN scores: min distance from each test cloud to reference set."""
    n_test = int(test_tensor.shape[0])
    n_ref = int(ref_tensor.shape[0])
    scores = np.full(n_test, np.inf, dtype=np.float32)

    for ti in tqdm(range(n_test), desc=f"  {metric_name}", leave=False):
        query = test_tensor[ti]

        for rs in range(0, n_ref, batch_size):
            re = min(rs + batch_size, n_ref)
            bsz = re - rs

            batch_a = query.unsqueeze(0).expand(bsz, -1, -1).to(DEVICE)
            batch_b = ref_tensor[rs:re].to(DEVICE)

            with torch.no_grad():
                try:
                    dists = metric_func(batch_a, batch_b)
                except RuntimeError as exc:
                    # Fall back to pairwise computation if a metric batch OOMs.
                    if "out of memory" in str(exc).lower() and torch.cuda.is_available():
                        log.warning("OOM in %s at test=%d ref_batch=%d. Falling back to pairwise.", metric_name, ti, rs)
                        torch.cuda.empty_cache()
                        dists_parts = []
                        for k in range(bsz):
                            sa = query.unsqueeze(0).to(DEVICE)
                            sb = ref_tensor[rs + k : rs + k + 1].to(DEVICE)
                            d = metric_func(sa, sb)
                            dists_parts.append(d.detach().cpu())
                            del sa, sb, d
                        dists = torch.cat(dists_parts, dim=0)
                    else:
                        raise

            min_d = float(dists.min().item())
            if min_d < scores[ti]:
                scores[ti] = min_d

            del batch_a, batch_b, dists

        if torch.cuda.is_available() and ti % 25 == 0:
            torch.cuda.empty_cache()

    return scores


def compute_nn_scores_learned(ref_feats: torch.Tensor, test_feats: torch.Tensor) -> np.ndarray:
    """1-NN anomaly scores from cosine distance in feature space."""
    ref_feats = F.normalize(ref_feats, p=2, dim=1)
    test_feats = F.normalize(test_feats, p=2, dim=1)
    sim = torch.mm(test_feats, ref_feats.t())
    dist = 1.0 - sim
    dist = torch.clamp(dist, min=0.0, max=2.0)
    return dist.min(dim=1).values.detach().cpu().numpy().astype(np.float32)


# ============================================================
# Learned Feature Extractors
# ============================================================

class PointNet2MSGFeatureExtractor:
    """PointNet2-MSG feature extractor for XYZ clouds by zero-padding normals."""

    def __init__(self, checkpoint_path: Path):
        if str(POINTNET2_CODE_DIR) not in sys.path:
            sys.path.append(str(POINTNET2_CODE_DIR))

        module = importlib.import_module("pointnet2_cls_msg")
        model = module.get_model(num_class=40, normal_channel=True)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"PointNet2 checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
        state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
        cleaned = OrderedDict((k.replace("module.", ""), v) for k, v in state.items())

        model.load_state_dict(cleaned)
        model.to(DEVICE)
        model.eval()

        self.model = model
        self.name = "PointNet2-MSG"

    def get_batch_features(self, clouds_xyz: np.ndarray, batch_size: int = 64) -> torch.Tensor:
        if clouds_xyz.ndim != 3 or clouds_xyz.shape[2] != 3:
            raise ValueError(f"Expected shape (B, N, 3), got {clouds_xyz.shape}")

        feats = []
        with torch.no_grad():
            for i in range(0, len(clouds_xyz), batch_size):
                batch_xyz = torch.from_numpy(clouds_xyz[i : i + batch_size]).float().to(DEVICE)
                batch_xyz = batch_xyz.transpose(1, 2).contiguous()  # (B, 3, N)
                batch_6d = torch.cat([batch_xyz, torch.zeros_like(batch_xyz)], dim=1)  # (B, 6, N)
                _, global_feat = self.model(batch_6d)
                feats.append(global_feat.view(batch_6d.shape[0], -1).detach().cpu())
        return torch.cat(feats, dim=0)


class PointNeXtFeatureExtractor:
    def __init__(self):
        self.model = PointNeXtWrapper(
            checkpoint_path=POINTNEXT_CHECKPOINT,
            config_path=POINTNEXT_CONFIG,
            device=DEVICE,
        )
        self.name = "PointNeXt"

    def get_batch_features(self, clouds_xyz: np.ndarray, batch_size: int = 32) -> torch.Tensor:
        with torch.no_grad():
            return self.model.get_batch_features(clouds_xyz, batch_size=batch_size).detach().cpu()


class DGCNNFeatureExtractor:
    def __init__(self):
        self.model = DGCNNWrapper(checkpoint_path=DGCNN_CHECKPOINT, device=DEVICE)
        self.name = "DGCNN"

    def get_batch_features(self, clouds_xyz: np.ndarray, batch_size: int = 32) -> torch.Tensor:
        with torch.no_grad():
            return self.model.get_batch_features(clouds_xyz, batch_size=batch_size).detach().cpu()


# ============================================================
# Evaluation & Plotting
# ============================================================

def plot_roc_curves(category: str, metric_results: dict[str, tuple[np.ndarray, np.ndarray, float]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))

    # Use semantic colors from thesis style
    colors_map = {
        'CD': METRIC_COLORS["CD"],
        'Chamfer': METRIC_COLORS["CD"],
        'EMD': METRIC_COLORS["EMD"],
        'Hausdorff': METRIC_COLORS["HD"],
        'HD': METRIC_COLORS["HD"],
        'APML': METRIC_COLORS["APML"],
        'PointNet2-MSG': MODEL_COLORS.get("PointNet++", '#7B4F9E'),
        'PointNet++': MODEL_COLORS.get("PointNet++", '#7B4F9E'),
        'DGCNN': MODEL_COLORS.get("DGCNN", '#2A9486'),
        'PointNeXt': MODEL_COLORS.get("PointNeXt", '#D46B2A'),
    }
    
    # Default colors for unmapped metrics
    default_colors = ['#4A7FC1', '#D64040', '#D4882A', '#4E9E6B', '#7B4F9E', '#2A9486']
    color_idx = 0

    for name, (fpr, tpr, auroc) in metric_results.items():
        color = colors_map.get(name, default_colors[color_idx % len(default_colors)])
        ax.plot(fpr, tpr, lw=2.0, color=color, label=f"{name} (AUROC: {auroc:.3f})")
        color_idx += 1

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Baseline", alpha=0.7)
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title(f"ROC Curves - {category}", fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        log.warning("CUDA not available. This run may be slow, especially for EMD/APML.")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    categories = list_categories(DATA_ROOT)
    if not categories:
        raise RuntimeError(f"No categories found under {DATA_ROOT}")

    log.info("Found %d categories", len(categories))
    log.info("Device: %s", DEVICE)

    # Try to initialize learned extractors. If unavailable, continue with geometric metrics.
    learned_extractors: list[tuple[str, object]] = []

    for builder in [
        ("PointNet2-MSG", lambda: PointNet2MSGFeatureExtractor(POINTNET2_WEIGHT)),
        ("PointNeXt", lambda: PointNeXtFeatureExtractor()),
        ("DGCNN", lambda: DGCNNFeatureExtractor()),
    ]:
        name, ctor = builder
        try:
            extractor = ctor()
            learned_extractors.append((name, extractor))
            log.info("Loaded learned model: %s", name)
        except Exception as exc:
            log.warning("Skipping learned model %s due to setup/load error: %s", name, exc)

    geometric_metrics: list[tuple[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor], int]] = [
        ("CD", chamfer_distance_torch, GEOMETRIC_BATCH_SIZES["CD"]),
        ("Hausdorff", hausdorff_distance_torch, GEOMETRIC_BATCH_SIZES["Hausdorff"]),
        ("EMD", sinkhorn_emd, GEOMETRIC_BATCH_SIZES["EMD"]),
        ("APML", apml_torch, GEOMETRIC_BATCH_SIZES["APML"]),
    ]

    summary_rows: list[dict] = []
    sample_rows: list[dict] = []

    for category in categories:
        log.info("%s", "=" * 70)
        log.info("Category: %s", category)
        log.info("%s", "=" * 70)

        ref_clouds, test_clouds, test_labels, test_names = load_category_data(category)

        n_good = int((test_labels == 0).sum())
        n_anom = int((test_labels == 1).sum())
        log.info(
            "  Reference: %d | Test: %d (good: %d, anomaly: %d)",
            ref_clouds.shape[0],
            test_clouds.shape[0],
            n_good,
            n_anom,
        )

        if n_good == 0 or n_anom == 0:
            log.warning("  Skipping %s: need both good and anomaly samples for AUROC", category)
            continue

        metric_results: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

        ref_tensor = torch.from_numpy(ref_clouds)
        test_tensor = torch.from_numpy(test_clouds)

        # Geometric metrics
        for metric_name, metric_fn, batch_size in geometric_metrics:
            cached = load_checkpoint(metric_name, category)
            if cached is None:
                log.info("  Computing %s scores", metric_name)
                scores = compute_nn_scores_geometric(ref_tensor, test_tensor, metric_fn, metric_name, batch_size)
                save_checkpoint(scores, metric_name, category)
            else:
                scores = cached

            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite scores detected for {metric_name}/{category}")

            auroc = float(roc_auc_score(test_labels, scores))
            fpr, tpr, _ = roc_curve(test_labels, scores)
            metric_results[metric_name] = (fpr, tpr, auroc)
            log.info("  %s AUROC: %.4f", metric_name, auroc)

            summary_rows.append({"Category": category, "Metric": metric_name, "AUROC": auroc})
            for fname, label, score in zip(test_names, test_labels, scores):
                sample_rows.append(
                    {
                        "Category": category,
                        "Metric": metric_name,
                        "File": fname,
                        "Label": int(label),
                        "Score": float(score),
                    }
                )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Learned metrics
        for learned_name, extractor in learned_extractors:
            cached = load_checkpoint(learned_name, category)
            if cached is None:
                log.info("  Extracting features for %s", learned_name)
                feature_bs = FEATURE_BATCH_SIZES.get(learned_name, 32)
                ref_feats = extractor.get_batch_features(ref_clouds, batch_size=feature_bs)
                test_feats = extractor.get_batch_features(test_clouds, batch_size=feature_bs)
                scores_l = compute_nn_scores_learned(ref_feats, test_feats)
                save_checkpoint(scores_l, learned_name, category)
                del ref_feats, test_feats
            else:
                scores_l = cached

            if not np.isfinite(scores_l).all():
                raise ValueError(f"Non-finite scores detected for {learned_name}/{category}")

            auroc_l = float(roc_auc_score(test_labels, scores_l))
            fpr_l, tpr_l, _ = roc_curve(test_labels, scores_l)
            metric_results[learned_name] = (fpr_l, tpr_l, auroc_l)
            log.info("  %s AUROC: %.4f", learned_name, auroc_l)

            summary_rows.append({"Category": category, "Metric": learned_name, "AUROC": auroc_l})
            for fname, label, score in zip(test_names, test_labels, scores_l):
                sample_rows.append(
                    {
                        "Category": category,
                        "Metric": learned_name,
                        "File": fname,
                        "Label": int(label),
                        "Score": float(score),
                    }
                )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # ROC plot for this category
        plot_path = OUTPUT_DIR / f"roc_curves_{sanitize_name(category)}.png"
        plot_roc_curves(category, metric_results, plot_path)
        log.info("  Saved ROC plot: %s", plot_path.name)

    # Save outputs
    summary_df = pd.DataFrame(summary_rows)
    sample_df = pd.DataFrame(sample_rows)

    summary_csv = OUTPUT_DIR / "auroc_scores.csv"
    sample_csv = OUTPUT_DIR / "anomaly_scores.csv"
    summary_df.to_csv(summary_csv, index=False)
    sample_df.to_csv(sample_csv, index=False)

    log.info("Saved AUROC summary: %s", summary_csv)
    log.info("Saved per-sample scores: %s", sample_csv)

    run_info = {
        "experiment": 57,
        "dataset_root": str(DATA_ROOT),
        "num_points": NUM_POINTS,
        "seed": SEED,
        "device": str(DEVICE),
        "categories": categories,
        "metrics_geometric": [name for name, _, _ in geometric_metrics],
        "metrics_learned_loaded": [name for name, _ in learned_extractors],
    }
    with open(OUTPUT_DIR / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)

    log.info("Experiment 57 complete.")


if __name__ == "__main__":
    main()
