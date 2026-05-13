# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 35: Anomaly Detection on Anomaly-ShapeNet v2

Basic Idea:
Evaluate how well geometric and learning-based similarity measures can detect
structural anomalies (holes, bulges, concavities, missing parts) in 3D point
clouds using a Nearest-Neighbor anomaly score.

Pipeline:
  1. Load reference (train) and test point clouds from Anomaly-ShapeNet v2.
     Raw .pcd files are read and downsampled to 4096 points via Farthest Point
     Sampling (FPS).
  2. For each metric (CD, HD, EMD, APML, PointNet++ SSG, PointNet++ MSG):
     - Compute the distance of every test cloud to each reference cloud.
     - Anomaly Score = min distance to reference set (1-NN).
     - Checkpoint scores to disk after each (metric, category) pair.
  3. Evaluate with AUROC. "positive" files are label 0 (good),
     all other test files are label 1 (anomaly).

Output:
  - results/35/auroc_scores.csv
  - results/35/roc_curves_<category>.png  (one per category)
"""
import os
import sys
import logging
import json
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from collections import OrderedDict
from sklearn.metrics import roc_auc_score, roc_curve
import importlib

# Add project root and models directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, METRIC_COLORS, FIGSIZE
apply_thesis_style()

from src.metrics.geometric import (
    chamfer_distance_torch,
    hausdorff_distance_torch,
    sinkhorn_emd,
    apml_torch,
)
from src.sampling import farthest_point_sampling

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

# --- Configuration ---
NUM_POINTS = 4096

BATCH_SIZES = {
    "CD": 64,
    "Hausdorff": 32,
    "EMD": 8,
    "APML": 16,
}

script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = script_dir.parent
DATA_ROOT = PROJECT_ROOT / 'data' / 'Anomaly-ShapeNet-v2' / 'dataset' / 'pcd'
OUTPUT_DIR = PROJECT_ROOT / 'results' / '35'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Discover all categories from disk
CATEGORIES = sorted([
    d for d in os.listdir(DATA_ROOT)
    if (DATA_ROOT / d / 'train').is_dir() and (DATA_ROOT / d / 'test').is_dir()
])


# ============================================================
# Data Loading
# ============================================================

def read_pcd_binary(filepath: Path) -> np.ndarray:
    """Read a binary PCD file with FIELDS x y z and return (N, 3) float32 array."""
    with open(filepath, 'rb') as f:
        num_points = None
        while True:
            line = f.readline().decode('ascii', errors='replace').strip()
            if line.startswith('POINTS'):
                num_points = int(line.split()[1])
            if line.startswith('DATA'):
                break
        data = np.frombuffer(f.read(), dtype=np.float32)
    return data.reshape(num_points, 3)


def load_and_downsample(filepath: Path) -> np.ndarray:
    """Load a PCD file and downsample to NUM_POINTS via FPS."""
    pts = read_pcd_binary(filepath)
    if pts.shape[0] > NUM_POINTS:
        pts = farthest_point_sampling(pts, NUM_POINTS)
    return pts.astype(np.float32)


def load_category_data(category: str):
    """
    Load reference (train) and test data for a category.

    Returns:
        ref_clouds: np.ndarray (N_ref, NUM_POINTS, 3)
        test_clouds: np.ndarray (N_test, NUM_POINTS, 3)
        test_labels: np.ndarray (N_test,)  — 0 = good, 1 = anomaly
        test_names: list[str]
    """
    train_dir = DATA_ROOT / category / 'train'
    test_dir = DATA_ROOT / category / 'test'

    # --- Reference set (train = normal templates) ---
    ref_files = sorted([f for f in os.listdir(train_dir) if f.endswith('.pcd')])
    ref_clouds = np.stack([load_and_downsample(train_dir / f) for f in ref_files])

    # --- Test set ---
    test_files = sorted([f for f in os.listdir(test_dir) if f.endswith('.pcd')])
    test_clouds_list = []
    test_labels_list = []
    test_names = []
    for f in test_files:
        pc = load_and_downsample(test_dir / f)
        test_clouds_list.append(pc)
        # "positive" in filename → good (0), everything else → anomaly (1)
        label = 0 if 'positive' in f.lower() else 1
        test_labels_list.append(label)
        test_names.append(f)

    test_clouds = np.stack(test_clouds_list)
    test_labels = np.array(test_labels_list, dtype=np.int64)

    return ref_clouds, test_clouds, test_labels, test_names


# ============================================================
# Distance Computation
# ============================================================

def checkpoint_path(metric_name: str, category: str) -> Path:
    """Return the path for a checkpointed scores file."""
    return OUTPUT_DIR / f"temp_scores_{metric_name}_{category}.pt"


def load_checkpoint(metric_name: str, category: str):
    """Load checkpointed scores if they exist. Returns np.ndarray or None."""
    path = checkpoint_path(metric_name, category)
    if path.exists():
        scores = torch.load(path, map_location='cpu', weights_only=True).numpy()
        log.info(f"  Loaded checkpoint for {metric_name}/{category} from {path.name}")
        return scores
    return None


def save_checkpoint(scores: np.ndarray, metric_name: str, category: str):
    """Save scores tensor to disk as a checkpoint."""
    path = checkpoint_path(metric_name, category)
    torch.save(torch.from_numpy(scores), path)
    log.info(f"  Checkpointed {metric_name}/{category} to {path.name}")


def compute_nn_scores_geometric(ref_tensor: torch.Tensor, test_tensor: torch.Tensor,
                                metric_func, metric_name: str, batch_size: int) -> np.ndarray:
    """
    For each test cloud, compute min distance to the reference set.
    ref_tensor: (N_ref, P, 3) on CPU
    test_tensor: (N_test, P, 3) on CPU
    Returns: (N_test,) anomaly scores
    """
    n_test = test_tensor.shape[0]
    n_ref = ref_tensor.shape[0]
    scores = np.full(n_test, np.inf, dtype=np.float32)

    for ti in tqdm(range(n_test), desc=f"  {metric_name}", leave=False):
        query = test_tensor[ti]  # (P, 3)

        for rs in range(0, n_ref, batch_size):
            re = min(rs + batch_size, n_ref)
            bsz = re - rs
            batch_a = query.unsqueeze(0).expand(bsz, -1, -1).to(device)
            batch_b = ref_tensor[rs:re].to(device)

            with torch.no_grad():
                try:
                    dists = metric_func(batch_a, batch_b)  # (bsz,)
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        log.warning(f"OOM at test={ti}, ref_batch={rs}. Falling back to single-pair.")
                        torch.cuda.empty_cache()
                        dists_list = []
                        for k in range(bsz):
                            sa = query.unsqueeze(0).to(device)
                            sb = ref_tensor[rs + k:rs + k + 1].to(device)
                            d = metric_func(sa, sb)
                            dists_list.append(d.cpu())
                            del sa, sb, d
                        dists = torch.cat(dists_list)
                    else:
                        raise

            min_d = dists.min().item()
            if min_d < scores[ti]:
                scores[ti] = min_d

            del batch_a, batch_b, dists

    return scores


def load_model(module_name: str, weight_filename: str, normal_channel: bool = False):
    """Load a PointNet++ model variant."""
    module = importlib.import_module(module_name)
    model = module.get_model(num_class=40, normal_channel=normal_channel)

    weight_path = PROJECT_ROOT / 'models' / weight_filename
    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)

    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        new_state_dict[k.replace("module.", "")] = v

    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    return model


def extract_features(model, clouds_np: np.ndarray, batch_size: int = 64,
                     normal_channel: bool = False) -> torch.Tensor:
    """
    Extract 1024-dim global features from a PointNet++ model.
    clouds_np: (N, NUM_POINTS, 3)
    Returns: (N, 1024) tensor on GPU, L2-normalized.
    """
    n = clouds_np.shape[0]
    feats_list = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch = torch.from_numpy(clouds_np[i:i + batch_size]).float().to(device)
            batch = batch.transpose(1, 2)  # (B, 3, N)
            if normal_channel:
                # Pad with zero normals: (B, 3, N) → (B, 6, N)
                batch = torch.cat([batch, torch.zeros_like(batch)], dim=1)
            _, feat = model(batch)
            feats_list.append(feat.view(batch.shape[0], -1))
    feats = torch.cat(feats_list, dim=0)
    return F.normalize(feats, p=2, dim=1)


def compute_nn_scores_learned(ref_feats: torch.Tensor, test_feats: torch.Tensor) -> np.ndarray:
    """
    Compute 1-NN anomaly scores using cosine distance on precomputed features.
    ref_feats: (N_ref, D) on GPU
    test_feats: (N_test, D) on GPU
    Returns: (N_test,) anomaly scores (cosine distance)
    """
    # Cosine similarity → distance
    sim = torch.mm(test_feats, ref_feats.t())  # (N_test, N_ref)
    dist = 1.0 - sim
    dist = torch.clamp(dist, min=0.0)
    scores = dist.min(dim=1).values.cpu().numpy()
    return scores


# ============================================================
# Evaluation & Plotting
# ============================================================

def plot_roc_curves(category: str, metric_results: dict, output_path: Path):
    """
    Plot ROC curves for all metrics on a single figure.
    metric_results: {metric_name: (fpr, tpr, auroc)}
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Use semantic colors from thesis style
    colors_map = {
        'CD': METRIC_COLORS["CD"],
        'Chamfer': METRIC_COLORS["CD"],
        'EMD': METRIC_COLORS["EMD"],
        'Hausdorff': METRIC_COLORS["HD"],
        'HD': METRIC_COLORS["HD"],
        'APML': METRIC_COLORS["APML"],
        'PointNet': '#7B4F9E',
        'PointNet++': '#7B4F9E',
        'DGCNN': '#2A9486',
        'PointNeXt': '#D46B2A',
    }
    
    # Default colors for unmapped metrics
    default_colors = ['#4A7FC1', '#D64040', '#D4882A', '#4E9E6B', '#7B4F9E', '#2A9486']
    color_idx = 0

    for name, (fpr, tpr, auroc) in metric_results.items():
        # Try to get semantic color, fall back to default palette
        color = colors_map.get(name, default_colors[color_idx % len(default_colors)])
        ax.plot(fpr, tpr, color=color, lw=2.0, label=f'{name} (AUROC: {auroc:.3f})')
        color_idx += 1

    ax.plot([0, 1], [0, 1], 'k--', lw=1.2, label='Random Baseline', alpha=0.7)
    ax.set_xlabel('False Positive Rate', fontsize=13)
    ax.set_ylabel('True Positive Rate', fontsize=13)
    ax.set_title(f'ROC Curves - {category}', fontsize=14)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    if not torch.cuda.is_available():
        log.error("CUDA not available. This script requires a GPU.")
        return

    torch.set_grad_enabled(False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log.info(f"Found {len(CATEGORIES)} categories: {CATEGORIES}")
    log.info(f"Device: {device}")

    # --- Load learned models once ---
    log.info("Loading PointNet++ SSG model...")
    model_ssg = load_model("pointnet2_cls_ssg", "best_model_pointnet2_cls_ssg.pth")

    log.info("Loading PointNet++ MSG model...")
    model_msg = load_model("pointnet2_cls_msg", "best_model_pointnet2_cls_msg.pth", normal_channel=True)

    all_rows = []

    for cat in CATEGORIES:
        log.info(f"{'=' * 60}")
        log.info(f"Category: {cat}")
        log.info(f"{'=' * 60}")

        # --- Load data ---
        ref_clouds, test_clouds, test_labels, test_names = load_category_data(cat)
        n_ref = ref_clouds.shape[0]
        n_test = test_clouds.shape[0]
        n_good = int((test_labels == 0).sum())
        n_anom = int((test_labels == 1).sum())
        log.info(f"  Reference: {n_ref} | Test: {n_test} (good: {n_good}, anomaly: {n_anom})")

        if n_good == 0 or n_anom == 0:
            log.warning(f"  Skipping {cat}: need both good and anomaly samples for AUROC.")
            continue

        ref_tensor = torch.from_numpy(ref_clouds)
        test_tensor = torch.from_numpy(test_clouds)

        metric_results = {}  # name → (fpr, tpr, auroc)

        # --- Geometric metrics ---
        for metric_name, metric_func, bs in [
            ("CD", chamfer_distance_torch, BATCH_SIZES["CD"]),
            ("Hausdorff", hausdorff_distance_torch, BATCH_SIZES["Hausdorff"]),
            ("EMD", sinkhorn_emd, BATCH_SIZES["EMD"]),
            ("APML", apml_torch, BATCH_SIZES["APML"]),
        ]:
            cached = load_checkpoint(metric_name, cat)
            if cached is not None:
                scores = cached
            else:
                log.info(f"  Computing {metric_name} anomaly scores...")
                scores = compute_nn_scores_geometric(ref_tensor, test_tensor, metric_func, metric_name, bs)
                save_checkpoint(scores, metric_name, cat)
            auroc = roc_auc_score(test_labels, scores)
            fpr, tpr, _ = roc_curve(test_labels, scores)
            metric_results[metric_name] = (fpr, tpr, auroc)
            log.info(f"  {metric_name} AUROC: {auroc:.4f}")
            all_rows.append({"Category": cat, "Metric": metric_name, "AUROC": auroc})
            torch.cuda.empty_cache()

        # --- Learned metrics ---
        for model_label, model_obj, use_normals in [
            ("PointNet++ SSG", model_ssg, False),
            ("PointNet++ MSG", model_msg, True),
        ]:
            cached = load_checkpoint(model_label, cat)
            if cached is not None:
                scores_l = cached
            else:
                log.info(f"  Extracting {model_label} features...")
                ref_feats = extract_features(model_obj, ref_clouds, normal_channel=use_normals)
                test_feats = extract_features(model_obj, test_clouds, normal_channel=use_normals)
                scores_l = compute_nn_scores_learned(ref_feats, test_feats)
                save_checkpoint(scores_l, model_label, cat)
                del ref_feats, test_feats
                torch.cuda.empty_cache()

            auroc_l = roc_auc_score(test_labels, scores_l)
            fpr_l, tpr_l, _ = roc_curve(test_labels, scores_l)
            metric_results[model_label] = (fpr_l, tpr_l, auroc_l)
            log.info(f"  {model_label} AUROC: {auroc_l:.4f}")
            all_rows.append({"Category": cat, "Metric": model_label, "AUROC": auroc_l})

        # --- Plot ---
        plot_path = OUTPUT_DIR / f"roc_curves_{cat}.png"
        plot_roc_curves(cat, metric_results, plot_path)
        log.info(f"  Saved ROC plot to {plot_path.name}")

    # --- Save CSV ---
    df = pd.DataFrame(all_rows)
    csv_path = OUTPUT_DIR / "auroc_scores.csv"
    df.to_csv(csv_path, index=False)
    log.info(f"\nSaved AUROC scores to {csv_path}")
    log.info(f"\n{df.to_string(index=False)}")
    log.info("Experiment 35 complete.")


if __name__ == "__main__":
    main()
