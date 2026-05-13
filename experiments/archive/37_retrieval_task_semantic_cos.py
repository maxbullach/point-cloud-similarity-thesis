# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 37: Retrieval Task Evaluation – Semantic-COS Curated vs. Random

Basic Idea:
Evaluate retrieval performance of geometric and learning-based similarity
measures on 3D point clouds using two subset conditions:
    - Set COS (Curated): 100 models per category sampled from
        results/36/<category>/cos_clean_pool.json (semantic outlier-pruned via
        Experiment 36).
    - Set Random: 100 models per category sampled from the full pool.

Phase 1: Compute 1000x1000 pairwise distance matrices for each metric
          (CD, EMD, APML, Hausdorff, PointNet) with checkpointing.
Phase 2: Evaluate retrieval performance (mAP, P@1, P@5, P@10) per
          category and overall.

Questions:
1. Does semantic outlier pruning (Set COS) yield better retrieval performance?
2. Which metrics discriminate best between categories?
3. How do geometric vs. learning-based metrics compare?
"""
import os
import sys
import json
import logging
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Add project root and models directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'models')))

from src.metrics.geometric import (
    chamfer_distance_torch,
    hausdorff_distance_torch,
    sinkhorn_emd,
    apml_torch,
)
from src.models import PointNetSimilarity

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
log = logging.getLogger(__name__)

# --- Configuration ---
CATEGORIES = {
    "03001627": "Chair",
    "04256520": "Sofa",
    "04379243": "Table",
    "02828884": "Bench",
    "02691156": "Airplane",
    "02958343": "Car",
    "04530566": "Watercraft",
    "04090263": "Rifle",
    "03636649": "Lamp",
    "03467517": "Guitar",
}

MODELS_PER_CATEGORY = 100
NUM_POINTS = 4096
RANDOM_SEED = 42

# Batch sizes tuned for 4096-point clouds on a single GPU
BATCH_SIZES = {
    "CD": 128,
    "Hausdorff": 128,
    "APML": 16,
    "EMD": 8,
    "PointNet_Feature": 64,
}

script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = script_dir.parent
CACHE_ROOT = PROJECT_ROOT / 'data' / 'ShapeNet_4096_FPS'
SEMANTIC_POOL_ROOT = PROJECT_ROOT / 'results' / '36'
SEMANTIC_POOL_FILENAME = 'cos_clean_pool.json'
OUTPUT_DIR = PROJECT_ROOT / 'results' / '37_cos'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Geometric Metrics Registry ---
GEOMETRIC_METRICS = {
    "CD": chamfer_distance_torch,
    "Hausdorff": hausdorff_distance_torch,
    "EMD": sinkhorn_emd,
    "APML": apml_torch,
}


# ============================================================
# Phase 0: Data Preparation
# ============================================================

def get_all_model_ids(synset_id: str) -> list[str]:
    """Return sorted list of all available model IDs for a category."""
    path = CACHE_ROOT / synset_id
    return sorted(f.replace('.npy', '') for f in os.listdir(path) if f.endswith('.npy'))


def get_semantic_clean_pool(synset_id: str) -> list[str]:
    """Load COS semantic clean pool from Experiment 36 results."""
    pool_path = SEMANTIC_POOL_ROOT / synset_id / SEMANTIC_POOL_FILENAME
    with open(pool_path) as f:
        return json.load(f)


def build_dataset(set_name: str, rng: np.random.Generator):
    """
    Build a dataset of 1000 models (100 per category).

    Returns:
        clouds: np.ndarray (1000, NUM_POINTS, 3)
        labels: np.ndarray (1000,) int — category index 0..9
        model_entries: list[dict]
        cat_names: list[str] — ordered category names
    """
    log.info(f"Building {set_name} dataset...")
    all_clouds = []
    all_labels = []
    all_entries = []
    cat_names = []

    for cat_idx, (synset_id, cat_name) in enumerate(CATEGORIES.items()):
        cat_names.append(cat_name)

        if set_name == "SetSemantic":
            pool = get_semantic_clean_pool(synset_id)
        else:
            pool = get_all_model_ids(synset_id)

        if len(pool) < MODELS_PER_CATEGORY:
            raise ValueError(
                f"Pool too small for {cat_name}: {len(pool)} < {MODELS_PER_CATEGORY}"
            )

        selected = rng.choice(pool, size=MODELS_PER_CATEGORY, replace=False).tolist()

        for mid in selected:
            pc = np.load(CACHE_ROOT / synset_id / f"{mid}.npy")
            if pc.shape[0] > NUM_POINTS:
                pc = pc[:NUM_POINTS]
            all_clouds.append(pc)
            all_labels.append(cat_idx)
            all_entries.append(
                {
                    "model_id": mid,
                    "synset_id": synset_id,
                    "category": cat_name,
                    "label": cat_idx,
                }
            )

        log.info(f"  {cat_name}: sampled {MODELS_PER_CATEGORY} from pool of {len(pool)}")

    clouds = np.stack(all_clouds).astype(np.float32)  # (1000, 4096, 3)
    labels = np.array(all_labels, dtype=np.int64)
    log.info(f"{set_name} dataset ready — shape {clouds.shape}")
    return clouds, labels, all_entries, cat_names


# ============================================================
# Phase 1: Distance Matrix Computation
# ============================================================

def compute_geometric_matrix(clouds_tensor: torch.Tensor, metric_name: str,
                             metric_func, set_name: str) -> torch.Tensor:
    """
    Compute a symmetric 1000x1000 distance matrix for a geometric metric.
    Only the upper triangle is computed; then mirrored.
    """
    n = clouds_tensor.shape[0]
    matrix = torch.zeros(n, n, dtype=torch.float32)
    batch_size = BATCH_SIZES.get(metric_name, 64)
    total_pairs = n * (n - 1) // 2
    computed = 0

    log.info(f"{set_name} - {metric_name} Matrix: starting ({total_pairs} unique pairs, batch={batch_size})")

    for i in tqdm(range(n), desc=f"{set_name} {metric_name}", leave=True):
        if i == n - 1:
            break  # last row has no upper-triangle entries

        j_indices = torch.arange(i + 1, n)

        for j_start in range(0, len(j_indices), batch_size):
            j_batch = j_indices[j_start:j_start + batch_size]
            bsz = len(j_batch)

            batch_a = clouds_tensor[i].unsqueeze(0).expand(bsz, -1, -1).to(device)
            batch_b = clouds_tensor[j_batch].to(device)

            with torch.no_grad():
                try:
                    dists = metric_func(batch_a, batch_b)  # (bsz,)
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        log.warning(f"OOM at i={i}, j_start={j_start}. Falling back to single-pair.")
                        torch.cuda.empty_cache()
                        dists_list = []
                        for k in range(bsz):
                            sa = clouds_tensor[i:i + 1].to(device)
                            sb = clouds_tensor[j_batch[k]:j_batch[k] + 1].to(device)
                            d = metric_func(sa, sb)
                            dists_list.append(d.cpu())
                            del sa, sb, d
                        dists = torch.cat(dists_list)
                    else:
                        raise

            dists_cpu = dists.cpu()
            matrix[i, j_batch] = dists_cpu
            matrix[j_batch, i] = dists_cpu

            del batch_a, batch_b, dists
            computed += bsz

        if i % 50 == 0:
            pct = computed / total_pairs * 100
            log.info(f"{set_name} - {metric_name} Matrix: {pct:.1f}% computed")
            torch.cuda.empty_cache()

    log.info(f"{set_name} - {metric_name} Matrix: 100% computed")
    return matrix


def compute_pointnet_matrix(clouds_tensor: torch.Tensor, set_name: str) -> torch.Tensor:
    """
    Extract PointNet++ features and compute cosine distance matrix.
    """
    log.info(f"{set_name} - PointNet Feature extraction starting...")
    pn = PointNetSimilarity()
    batch_size = BATCH_SIZES["PointNet_Feature"]

    # get_batch_features expects (B, N, 3) numpy or tensor — returns (B, 1024) on GPU
    features = pn.get_batch_features(clouds_tensor.numpy(), batch_size=batch_size)  # (1000, 1024)
    features = F.normalize(features, p=2, dim=1)
    log.info(f"{set_name} - PointNet features extracted, shape {tuple(features.shape)}")

    sim = torch.mm(features, features.t())  # (1000, 1000)
    dist = 1.0 - sim
    dist = torch.clamp(dist, min=0.0, max=2.0)

    # Move off GPU
    dist = dist.cpu()
    log.info(f"{set_name} - PointNet distance matrix computed")
    return dist


def compute_and_save_matrices(clouds_np: np.ndarray, set_name: str):
    """
    Compute all distance matrices for a set and checkpoint each one.
    Returns dict mapping metric_name -> (1000, 1000) tensor.
    """
    clouds_tensor = torch.from_numpy(clouds_np)  # keep on CPU
    matrices = {}

    # --- Geometric metrics ---
    for metric_name, metric_func in GEOMETRIC_METRICS.items():
        save_path = OUTPUT_DIR / f"{set_name}_{metric_name}_matrix.pt"
        if save_path.exists():
            log.info(f"Loading cached {save_path.name}")
            matrices[metric_name] = torch.load(save_path, map_location='cpu', weights_only=True)
            continue

        mat = compute_geometric_matrix(clouds_tensor, metric_name, metric_func, set_name)
        torch.save(mat, save_path)
        log.info(f"Saved {save_path.name}")
        matrices[metric_name] = mat

    # --- PointNet ---
    pn_save_path = OUTPUT_DIR / f"{set_name}_PointNet_matrix.pt"
    if pn_save_path.exists():
        log.info(f"Loading cached {pn_save_path.name}")
        matrices["PointNet"] = torch.load(pn_save_path, map_location='cpu', weights_only=True)
    else:
        mat = compute_pointnet_matrix(clouds_tensor, set_name)
        torch.save(mat, pn_save_path)
        log.info(f"Saved {pn_save_path.name}")
        matrices["PointNet"] = mat

    return matrices


# ============================================================
# Phase 2: Retrieval Evaluation
# ============================================================

def compute_ap(sorted_relevant: np.ndarray) -> float:
    """
    Compute Average Precision from a boolean array of relevance
    sorted by ascending distance (closest first).
    """
    if sorted_relevant.sum() == 0:
        return 0.0
    cumsum = np.cumsum(sorted_relevant)
    precision_at_k = cumsum / np.arange(1, len(sorted_relevant) + 1)
    return float((precision_at_k * sorted_relevant).sum() / sorted_relevant.sum())


def evaluate_retrieval(matrices: dict, labels: np.ndarray,
                       cat_names: list[str], set_name: str) -> pd.DataFrame:
    """
    Compute mAP, P@1, P@5, P@10 for each metric, per category and overall.
    """
    n = len(labels)
    k_values = [1, 5, 10]
    rows = []

    for metric_name, mat in matrices.items():
        mat_np = mat.numpy() if isinstance(mat, torch.Tensor) else mat
        log.info(f"{set_name} - Evaluating retrieval for {metric_name}...")

        # Per-category accumulators
        cat_aps = {c: [] for c in range(len(cat_names))}
        cat_precisions = {c: {k: [] for k in k_values} for c in range(len(cat_names))}

        for qi in range(n):
            qi_label = labels[qi]
            dists = mat_np[qi].copy()
            dists[qi] = np.inf  # exclude self

            sorted_idx = np.argsort(dists)
            relevance = (labels[sorted_idx] == qi_label)

            ap = compute_ap(relevance)
            cat_aps[qi_label].append(ap)

            for k in k_values:
                pk = float(relevance[:k].sum()) / k
                cat_precisions[qi_label][k].append(pk)

        # Aggregate per category
        for ci, cname in enumerate(cat_names):
            row = {
                "Category": cname,
                "Metric": metric_name,
                "mAP": np.mean(cat_aps[ci]),
                "P@1": np.mean(cat_precisions[ci][1]),
                "P@5": np.mean(cat_precisions[ci][5]),
                "P@10": np.mean(cat_precisions[ci][10]),
            }
            rows.append(row)

        # Overall
        all_aps = [ap for aps in cat_aps.values() for ap in aps]
        overall_p = {k: [] for k in k_values}
        for ci in range(len(cat_names)):
            for k in k_values:
                overall_p[k].extend(cat_precisions[ci][k])

        rows.append({
            "Category": "Overall",
            "Metric": metric_name,
            "mAP": np.mean(all_aps),
            "P@1": np.mean(overall_p[1]),
            "P@5": np.mean(overall_p[5]),
            "P@10": np.mean(overall_p[10]),
        })

    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================

def main():
    if not torch.cuda.is_available():
        log.error("CUDA not available. This script requires a GPU.")
        return

    torch.set_grad_enabled(False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_SEED)

    for set_name in ["SetSemantic", "SetRandom"]:
        log.info(f"{'=' * 60}")
        log.info(
            f"Processing {set_name} "
            f"({'Semantic COS Curated' if set_name == 'SetSemantic' else 'Random'})"
        )
        log.info(f"{'=' * 60}")

        # --- Phase 0: Build dataset ---
        clouds, labels, model_entries, cat_names = build_dataset(set_name, rng)

        # Save dataset metadata for reproducibility.
        # Always rewrite so schema migrations are applied consistently.
        meta_path = OUTPUT_DIR / f"{set_name}_metadata.json"
        meta = {
            "schema_version": 2,
            "set_name": set_name,
            "pool_source": "results/36/*/cos_clean_pool.json" if set_name == "SetSemantic" else "full_category_pool",
            "models_per_category": MODELS_PER_CATEGORY,
            "num_points": NUM_POINTS,
            "seed": RANDOM_SEED,
            "categories": {sid: name for sid, name in CATEGORIES.items()},
            "model_entries": model_entries,
        }
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        log.info(f"Saved metadata to {meta_path.name}")

        # --- Phase 1: Distance matrices ---
        matrices = compute_and_save_matrices(clouds, set_name)

        # --- Phase 2: Retrieval evaluation ---
        df = evaluate_retrieval(matrices, labels, cat_names, set_name)
        csv_path = OUTPUT_DIR / f"retrieval_metrics_{set_name}.csv"
        df.to_csv(csv_path, index=False)
        log.info(f"Saved retrieval metrics to {csv_path.name}")
        log.info(f"\n{df.to_string(index=False)}\n")

    log.info("Experiment 37 complete.")


if __name__ == "__main__":
    main()
