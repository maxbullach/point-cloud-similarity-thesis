# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 45: Advanced Retrieval Mechanics Visualizations

Generates four analytical plots for final thesis reporting:
1) Outlier showcase (10x6 3D grid): extreme geometric vs semantic outliers.
2) Latent-space projection via t-SNE on precomputed SetRandom distance matrices.
3) Top-10 retrieval confusion heatmaps (normalized by query category).
4) Intra-class vs inter-class distance KDE distributions.

Plus three thesis-styled visualizations (Tasks 6, 7, 8):
5) Individual confusion matrices for all 7 similarity methods.
6) Thesis-styled intra/inter-class KDE plot (Hausdorff + PointNeXt).
7) Single query retrieval grid (7 methods × 6 columns).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import os
import sys
from pathlib import Path as PathlibPath

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from matplotlib.colors import LogNorm, PowerNorm
from sklearn.manifold import TSNE

# Add project root to sys.path for thesis_style import
PROJECT_ROOT_PATH = PathlibPath(__file__).resolve().parent.parent
if str(PROJECT_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_PATH))

from src.thesis_style import CATEGORY_COLORS, METRIC_COLORS, MODEL_COLORS, apply_thesis_style, save_figure


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = PROJECT_ROOT / "results" / "final_retrieval_evaluation" / "plots"

OUTLIER_CD_ROOT = PROJECT_ROOT / "results" / "32"
OUTLIER_COS_ROOT = PROJECT_ROOT / "results" / "36"

SETRANDOM_HAUSDORFF_MATRIX = PROJECT_ROOT / "results" / "final_retrieval_evaluation" / "geometric" / "SetRandom_Hausdorff_matrix.pt"
SETRANDOM_HAUSDORFF_METADATA = PROJECT_ROOT / "results" / "final_retrieval_evaluation" / "geometric" / "SetRandom_metadata.json"

SETRANDOM_POINTNEXT_MATRIX_CANDIDATES = [
    PROJECT_ROOT / "results" / "retrieval_results" / "pointnext" / "SetRandom_PointNeXt_Cosine_matrix.pt",
    PROJECT_ROOT / "results" / "final_retrieval_evaluation" / "pointnext" / "SetRandom_PointNeXt_Cosine_matrix.pt",
]
SETRANDOM_POINTNEXT_METADATA_CANDIDATES = [
    PROJECT_ROOT / "results" / "retrieval_results" / "pointnext" / "SetRandom_metadata.json",
    PROJECT_ROOT / "results" / "final_retrieval_evaluation" / "pointnext" / "SetRandom_metadata.json",
]

POINTCLOUD_CANDIDATE_ROOTS = [
    PROJECT_ROOT / "data" / "ShapeNet_4096_FPS",
    PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_with_normals",
]

SYNSET_TO_CATEGORY = {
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

CATEGORY_ORDER = [
    "Chair",
    "Sofa",
    "Table",
    "Bench",
    "Airplane",
    "Car",
    "Watercraft",
    "Rifle",
    "Lamp",
    "Guitar",
]


# Style is applied globally via apply_thesis_style() in main()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
        return np.asarray(arr)

    if suffix == ".pt":
        payload = torch.load(path, map_location="cpu")
        if isinstance(payload, torch.Tensor):
            return payload.detach().cpu().numpy()
        if isinstance(payload, np.ndarray):
            return payload
        if isinstance(payload, dict):
            for key in ["distance_matrix", "matrix", "distances", "data", "arr"]:
                value = payload.get(key)
                if isinstance(value, torch.Tensor):
                    return value.detach().cpu().numpy()
                if isinstance(value, np.ndarray):
                    return value
        raise ValueError(f"Unsupported .pt payload schema in {path}")

    raise ValueError(f"Unsupported file type for array loading: {path}")


def infer_shapenet_layout(root: Path, synset_ids: Sequence[str]) -> Path:
    if not synset_ids:
        return root
    if (root / synset_ids[0]).is_dir():
        return root
    nested = root / root.name
    if (nested / synset_ids[0]).is_dir():
        return nested
    return root


def resolve_pointcloud_path(model_id: str, synset_id: str | None, fallback_file_path: str | None) -> Path | None:
    if fallback_file_path is not None:
        p = Path(fallback_file_path)
        if p.exists():
            return p

    if synset_id is None:
        return None

    for root in POINTCLOUD_CANDIDATE_ROOTS:
        candidate_root = infer_shapenet_layout(root, [synset_id])
        candidate = candidate_root / synset_id / f"{model_id}.npy"
        if candidate.exists():
            return candidate
    return None


def entries_from_metadata(metadata_path: Path) -> List[dict]:
    meta = load_json(metadata_path)
    entries: List[dict] = []

    if "resolved_entries" in meta:
        for item in meta["resolved_entries"]:
            model_id = str(item["model_id"])
            synset_id = item.get("synset_id")
            category = item.get("category")
            file_path = resolve_pointcloud_path(model_id, synset_id, item.get("file_path"))
            entries.append(
                {
                    "model_id": model_id,
                    "synset_id": synset_id,
                    "category": category,
                    "file_path": file_path,
                }
            )
        return entries

    categories = meta.get("categories", {})
    if "model_entries" in meta and categories:
        for item in meta["model_entries"]:
            model_id = str(item.get("model_id", "")).strip()
            synset_id = str(item.get("synset_id", "")).strip()
            if not model_id or not synset_id:
                raise ValueError(f"Invalid model entry in {metadata_path}: {item}")
            if synset_id not in categories:
                raise ValueError(f"Unknown synset_id in {metadata_path}: {synset_id}")

            category = categories[synset_id]
            file_path = resolve_pointcloud_path(model_id, synset_id, None)
            entries.append(
                {
                    "model_id": model_id,
                    "synset_id": synset_id,
                    "category": category,
                    "file_path": file_path,
                }
            )
        return entries

    raise ValueError(
        f"Unsupported metadata schema in {metadata_path}. "
        "Expected 'resolved_entries' or strict 'model_entries'."
    )


def normalize_cloud(arr: np.ndarray) -> np.ndarray:
    xyz = arr[:, :3].astype(np.float64)
    xyz = xyz - np.mean(xyz, axis=0, keepdims=True)
    scale = float(np.max(np.linalg.norm(xyz, axis=1)))
    if scale > 0:
        xyz = xyz / scale
    return xyz


def prepare_plot_points(arr: np.ndarray) -> np.ndarray:
    xyz = normalize_cloud(arr)
    plot_points = xyz[:, [0, 2, 1]]
    return plot_points[::3]


def apply_equal_3d_axes(ax, points_xyz: np.ndarray) -> None:
    mins = points_xyz.min(axis=0)
    maxs = points_xyz.max(axis=0)
    center = (mins + maxs) / 2.0
    half_range = float(np.max(maxs - mins) / 2.0)
    if half_range <= 0:
        half_range = 1e-6
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1, 1, 1))


def enforce_distance_matrix(mat: np.ndarray, expected_size: int = 1000) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Distance matrix must be square, got shape={mat.shape}")

    if expected_size is not None and mat.shape != (expected_size, expected_size):
        raise ValueError(f"Expected {expected_size}x{expected_size} matrix, got {mat.shape}")

    mat = np.triu(mat) + np.triu(mat, 1).T
    np.fill_diagonal(mat, 0.0)
    return mat


def select_pointnext_setrandom_sources(expected_size: int = 1000) -> Tuple[Path, Path]:
    for matrix_path, metadata_path in zip(
        SETRANDOM_POINTNEXT_MATRIX_CANDIDATES,
        SETRANDOM_POINTNEXT_METADATA_CANDIDATES,
    ):
        if not matrix_path.exists() or not metadata_path.exists():
            continue
        try:
            mat = load_array(matrix_path)
        except Exception:
            continue
        if mat.ndim == 2 and mat.shape == (expected_size, expected_size):
            return matrix_path, metadata_path

    for matrix_path, metadata_path in zip(
        SETRANDOM_POINTNEXT_MATRIX_CANDIDATES,
        SETRANDOM_POINTNEXT_METADATA_CANDIDATES,
    ):
        if matrix_path.exists() and metadata_path.exists():
            return matrix_path, metadata_path

    raise FileNotFoundError("Could not find any valid SetRandom PointNeXt matrix+metadata source")


def build_shared_setrandom_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pointnext_matrix_path, pointnext_metadata_path = select_pointnext_setrandom_sources(expected_size=1000)

    hausdorff_raw = load_array(SETRANDOM_HAUSDORFF_MATRIX)
    pointnext_raw = load_array(pointnext_matrix_path)

    hausdorff = enforce_distance_matrix(hausdorff_raw, expected_size=1000)
    pointnext = enforce_distance_matrix(pointnext_raw, expected_size=1000)

    pointnext_entries = entries_from_metadata(pointnext_metadata_path)
    if len(pointnext_entries) != 1000:
        raise ValueError(
            f"Expected 1000 entries in {pointnext_metadata_path}, got {len(pointnext_entries)}"
        )
    labels = np.asarray([e.get("category", "Unknown") for e in pointnext_entries], dtype=object)
    return hausdorff, pointnext, labels


def plot_outlier_showcase_grid(save_path: Path) -> None:
    category_to_synset = {v: k for k, v in SYNSET_TO_CATEGORY.items()}

    fig = plt.figure(figsize=(6, 20))
    n_rows = len(CATEGORY_ORDER)
    n_cols = 2
    left_margin = 0.005
    right_margin = 0.92

    for row_idx, category in enumerate(CATEGORY_ORDER):
        synset_id = category_to_synset[category]
        cd_ids = load_json(OUTLIER_CD_ROOT / synset_id / "outliers.json")[-1:]
        cos_ids = load_json(OUTLIER_COS_ROOT / synset_id / "cos_outliers.json")[-1:]

        row_models = [(str(model_id), "#ff7f0e") for model_id in cd_ids] + [
            (str(model_id), "#9467bd") for model_id in cos_ids
        ]

        if len(row_models) < n_cols:
            row_models = row_models + [("", "#bbbbbb")] * (n_cols - len(row_models))

        for col_idx, (model_id, color) in enumerate(row_models):
            ax = fig.add_subplot(n_rows, n_cols, row_idx * n_cols + col_idx + 1, projection="3d")

            if model_id:
                cloud_path = resolve_pointcloud_path(model_id, synset_id, None)
                if cloud_path is not None and cloud_path.exists():
                    pts = prepare_plot_points(np.load(cloud_path))
                    ax.scatter(
                        pts[:, 0],
                        pts[:, 1],
                        pts[:, 2],
                        s=4,
                        c=color,
                        edgecolors="none",
                        depthshade=True,
                        alpha=0.7,
                    )
                    apply_equal_3d_axes(ax, pts)

            ax.view_init(elev=15, azim=-45)
            ax.set_axis_off()

            if col_idx == 1:
                ax.text2D(
                    1.1,
                    0.5,
                    category,
                    transform=ax.transAxes,
                    fontsize=28,
                    va="center",
                    ha="left",
                    rotation=270,
                )

    fig.subplots_adjust(wspace=-0.25, hspace=-0.15, left=left_margin, right=right_margin, top=0.99, bottom=0.01)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def scatter_categories(ax: plt.Axes, coords: np.ndarray, labels: np.ndarray, title: str) -> None:
    color_lookup = {cat: CATEGORY_COLORS.get(cat + "s", CATEGORY_COLORS.get(cat, "#1f77b4")) for cat in CATEGORY_ORDER}

    for cat in CATEGORY_ORDER:
        idx = np.where(labels == cat)[0]
        if idx.size == 0:
            continue
        ax.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=15,
            alpha=0.9,
            color=color_lookup[cat],
            edgecolor="white",
            linewidth=0.3,
            label=cat,
        )

    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(alpha=0.2)


def plot_tsne_projection(hausdorff: np.ndarray, pointnext: np.ndarray, labels: np.ndarray, save_path: Path) -> None:
    tsne = TSNE(n_components=2, metric="precomputed", init="random", random_state=42)
    hausdorff_2d = tsne.fit_transform(hausdorff)

    tsne = TSNE(n_components=2, metric="precomputed", init="random", random_state=42)
    pointnext_2d = tsne.fit_transform(pointnext)

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    scatter_categories(axes[0], hausdorff_2d, labels, "")
    scatter_categories(axes[1], pointnext_2d, labels, "")

    handles, legend_labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=5, frameon=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def top10_confusion(matrix: np.ndarray, labels: np.ndarray) -> np.ndarray:
    cat_to_idx = {cat: i for i, cat in enumerate(CATEGORY_ORDER)}
    conf = np.zeros((len(CATEGORY_ORDER), len(CATEGORY_ORDER)), dtype=np.float64)

    for query_idx in range(matrix.shape[0]):
        query_cat = labels[query_idx]
        if query_cat not in cat_to_idx:
            continue
        order = np.argsort(matrix[query_idx])
        order = order[order != query_idx][:10]
        row = cat_to_idx[query_cat]

        for target_idx in order:
            pred_cat = labels[target_idx]
            if pred_cat not in cat_to_idx:
                continue
            col = cat_to_idx[pred_cat]
            conf[row, col] += 1.0

    row_sums = conf.sum(axis=1, keepdims=True)
    nonzero = row_sums[:, 0] > 0
    conf[nonzero] = conf[nonzero] / row_sums[nonzero]
    return conf


def plot_top10_confusion_matrices(
    hausdorff: np.ndarray,
    pointnext: np.ndarray,
    labels: np.ndarray,
    save_path: Path,
) -> None:
    haus_conf = top10_confusion(hausdorff, labels)
    pn_conf = top10_confusion(pointnext, labels)
    eps = 1e-4
    haus_conf_plot = np.where(haus_conf <= 0.0, eps, haus_conf)
    pn_conf_plot = np.where(pn_conf <= 0.0, eps, pn_conf)

    fig, axes = plt.subplots(1, 2, figsize=(24, 10))

    # Build conditional annotation arrays: only show percentages > 1%
    haus_annot = np.full(haus_conf.shape, "", dtype=object)
    pn_annot = np.full(pn_conf.shape, "", dtype=object)
    for i in range(haus_conf.shape[0]):
        for j in range(haus_conf.shape[1]):
            if haus_conf[i, j] > 0.01:
                haus_annot[i, j] = f"{haus_conf[i, j]:.1%}"
            if pn_conf[i, j] > 0.01:
                pn_annot[i, j] = f"{pn_conf[i, j]:.1%}"

    sns.heatmap(
        haus_conf_plot,
        ax=axes[0],
        cmap="viridis",
        norm=LogNorm(vmin=0.001, vmax=1.0),
        annot=haus_annot,
        fmt="",
        linewidths=0.0,
        xticklabels=CATEGORY_ORDER,
        yticklabels=CATEGORY_ORDER,
        cbar_kws={"label": "Normalized Retrieval Share"},
    )
    # Draw crisp separators between tiles using minor ticks + grid
    ax0 = axes[0]
    ax0.set_xticks(np.arange(haus_conf.shape[1] + 1) - 0.5, minor=True)
    ax0.set_yticks(np.arange(haus_conf.shape[0] + 1) - 0.5, minor=True)
    ax0.grid(which="minor", color="white", linewidth=1.0)
    ax0.tick_params(which="minor", bottom=False, left=False)
    # Ensure annotation text is legible
    for text in ax0.texts:
        text.set_fontsize(9)
        text.set_color("black")
    axes[0].set_xlabel("Retrieved Category")
    axes[0].set_ylabel("Query Category")

    sns.heatmap(
        pn_conf_plot,
        ax=axes[1],
        cmap="viridis",
        norm=LogNorm(vmin=0.001, vmax=1.0),
        annot=pn_annot,
        fmt="",
        linewidths=0.0,
        xticklabels=CATEGORY_ORDER,
        yticklabels=CATEGORY_ORDER,
        cbar_kws={"label": "Normalized Retrieval Share"},
    )
    ax1 = axes[1]
    ax1.set_xticks(np.arange(pn_conf.shape[1] + 1) - 0.5, minor=True)
    ax1.set_yticks(np.arange(pn_conf.shape[0] + 1) - 0.5, minor=True)
    ax1.grid(which="minor", color="white", linewidth=1.0)
    ax1.tick_params(which="minor", bottom=False, left=False)
    for text in ax1.texts:
        text.set_fontsize(9)
        text.set_color("black")
    axes[1].set_xlabel("Retrieved Category")
    axes[1].set_ylabel("Query Category")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def split_intra_inter_upper_triangle(matrix: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    triu_i, triu_j = np.triu_indices(matrix.shape[0], k=1)
    dists = matrix[triu_i, triu_j]
    same = labels[triu_i] == labels[triu_j]
    intra = dists[same]
    inter = dists[~same]
    return intra, inter


def plot_intra_inter_kde(hausdorff: np.ndarray, pointnext: np.ndarray, labels: np.ndarray, save_path: Path) -> None:
    h_intra, h_inter = split_intra_inter_upper_triangle(hausdorff, labels)
    p_intra, p_inter = split_intra_inter_upper_triangle(pointnext, labels)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8), sharey=True)

    sns.kdeplot(
        x=h_intra,
        fill=True,
        color=METRIC_COLORS["CD"],
        label="Intra-Class (Same Category)",
        ax=axes[0],
        alpha=0.35,
    )
    sns.kdeplot(
        x=h_inter,
        fill=True,
        color=METRIC_COLORS["EMD"],
        label="Inter-Class (Different Categories)",
        ax=axes[0],
        alpha=0.35,
    )
    if h_intra.size > 0:
        axes[0].axvline(
            float(np.mean(h_intra)),
            color=METRIC_COLORS["CD"],
            linestyle="--",
            linewidth=2.0,
            alpha=0.95,
            label="Mean Intra-Class",
        )
    if h_inter.size > 0:
        axes[0].axvline(
            float(np.mean(h_inter)),
            color=METRIC_COLORS["EMD"],
            linestyle="--",
            linewidth=2.0,
            alpha=0.95,
            label="Mean Inter-Class",
        )
    axes[0].set_xlabel("Distance")
    axes[0].set_ylabel("Density")
    axes[0].set_ylim(0.0, 18.0)
    axes[0].legend()

    sns.kdeplot(
        x=p_intra,
        fill=True,
        color=MODEL_COLORS["PointNeXt"],
        label="Intra-Class (Same Category)",
        ax=axes[1],
        alpha=0.35,
    )
    sns.kdeplot(
        x=p_inter,
        fill=True,
        color=METRIC_COLORS["HD"],
        label="Inter-Class (Different Categories)",
        ax=axes[1],
        alpha=0.35,
    )
    if p_intra.size > 0:
        axes[1].axvline(
            float(np.mean(p_intra)),
            color=MODEL_COLORS["PointNeXt"],
            linestyle="--",
            linewidth=2.0,
            alpha=0.95,
            label="Mean Intra-Class",
        )
    if p_inter.size > 0:
        axes[1].axvline(
            float(np.mean(p_inter)),
            color=METRIC_COLORS["HD"],
            linestyle="--",
            linewidth=2.0,
            alpha=0.95,
            label="Mean Inter-Class",
        )
    axes[1].set_xlabel("Distance")
    axes[1].set_ylabel("Density")
    axes[1].set_ylim(0.0, 18.0)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ─ THESIS-STYLED VISUALIZATIONS (Tasks 6, 7, 8) ────────────────────────────

def build_all_setrandom_distance_matrices() -> Tuple[Dict[str, np.ndarray], np.ndarray, List[dict]]:
    """
    Load all 7 distance matrices (4 geometric + 3 learned) for SetRandom set.
    Returns: (matrices_dict, labels, entries)
    """
    pointnext_matrix_path, pointnext_metadata_path = select_pointnext_setrandom_sources(expected_size=1000)

    matrices: Dict[str, np.ndarray] = {}

    # Load geometric metrics
    geom_dir = PROJECT_ROOT / "results" / "final_retrieval_evaluation" / "geometric"
    for metric_name, metric_key in [
        ("Chamfer Distance", "CD"),
        ("Earth Mover Distance", "EMD"),
        ("Hausdorff Distance", "HD"),
        ("APML", "APML"),
    ]:
        matrix_path = geom_dir / f"SetRandom_{metric_key}_matrix.pt"
        if matrix_path.exists():
            raw = load_array(matrix_path)
            matrices[metric_key] = enforce_distance_matrix(raw, expected_size=1000)

    # Load learned models
    for model_name, matrix_file_prefix in [
        ("PointNet++", "PointNet2"),
        ("DGCNN", "DGCNN"),
        ("PointNeXt", "PointNeXt"),
    ]:
        model_dir = PROJECT_ROOT / "results" / "final_retrieval_evaluation" / model_name.lower()
        matrix_path = model_dir / f"SetRandom_{matrix_file_prefix}_Cosine_matrix.pt"
        if matrix_path.exists():
            raw = load_array(matrix_path)
            matrices[model_name] = enforce_distance_matrix(raw, expected_size=1000)

    # Load metadata and build labels/entries from PointNeXt
    pointnext_entries = entries_from_metadata(pointnext_metadata_path)
    if len(pointnext_entries) != 1000:
        raise ValueError(f"Expected 1000 entries, got {len(pointnext_entries)}")

    labels = np.asarray([e.get("category", "Unknown") for e in pointnext_entries], dtype=object)

    return matrices, labels, pointnext_entries


def plot_confusion_matrix_thesis(
    method_name: str,
    distance_matrix: np.ndarray,
    labels: np.ndarray,
    category_order: List[str],
    save_path: Path,
) -> None:
    """
    Task 7: Generate individual confusion matrix for a single similarity method.

    Args:
        method_name: Name of method (e.g., "CD", "PointNeXt")
        distance_matrix: (N, N) distance matrix
        labels: (N,) array of category labels
        category_order: Canonical category ordering
        save_path: Output PDF path
    """
    # Compute top-10 retrieval confusion
    n = distance_matrix.shape[0]
    confusion = np.zeros((len(category_order), len(category_order)), dtype=np.float64)

    for query_idx in range(n):
        query_cat = labels[query_idx]
        if query_cat not in category_order:
            continue

        dists = distance_matrix[query_idx, :]
        top10_idx = np.argsort(dists)[:11]  # Include self
        top10_idx = top10_idx[top10_idx != query_idx][:10]

        query_pos = category_order.index(query_cat)
        for retrieved_idx in top10_idx:
            retrieved_cat = labels[retrieved_idx]
            if retrieved_cat in category_order:
                retrieved_pos = category_order.index(retrieved_cat)
                confusion[query_pos, retrieved_pos] += 1.0

    # Normalize by query category count and by top-10 size to get true percentages.
    # After this, each row sums to 1.0 (100%).
    for query_pos, query_cat in enumerate(category_order):
        query_count = np.sum(labels == query_cat)
        if query_count > 0:
            confusion[query_pos, :] /= (query_count * 10.0)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8.5))
    max_value = float(np.max(confusion)) if confusion.size else 1.0
    im = ax.imshow(
        confusion,
        cmap="viridis",
        aspect="auto",
        norm=PowerNorm(gamma=0.35, vmin=0.0, vmax=max_value),
    )

    ax.set_xticks(np.arange(len(category_order)))
    ax.set_yticks(np.arange(len(category_order)))
    ax.set_xticklabels(category_order, rotation=45, ha="right", fontsize=11)
    ax.set_yticklabels(category_order, fontsize=11)
    ax.set_xlabel("Retrieved Category", fontsize=12)
    ax.set_ylabel("Query Category", fontsize=12)

    # Disable major grid lines (which split tile centers), then draw separators
    # only on cell boundaries.
    n_cat = len(category_order)
    ax.grid(False)
    ax.set_xticks(np.arange(n_cat + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_cat + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Annotate true percentages > 1% with contrast-aware text color.
    for i in range(n_cat):
        for j in range(n_cat):
            val = confusion[i, j]
            if val > 0.01:
                rgba = im.cmap(im.norm(val))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = "black" if luminance > 0.5 else "white"
                ax.text(j, i, f"{val * 100.0:.1f}%", ha="center", va="center", fontsize=9, color=text_color)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Share of Top-10 Retrievals", fontsize=11)

    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)


def plot_intra_inter_kde_thesis(
    hausdorff: np.ndarray,
    pointnext: np.ndarray,
    labels: np.ndarray,
    save_path: Path,
) -> None:
    """
    Task 6: Thesis-styled two-subplot KDE plot (Hausdorff + PointNeXt).
    Uses blue for intra-class, red for inter-class, with dashed mean lines.
    """
    h_intra, h_inter = split_intra_inter_upper_triangle(hausdorff, labels)
    p_intra, p_inter = split_intra_inter_upper_triangle(pointnext, labels)

    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharey=True)

    # Hausdorff Distance (left)
    sns.kdeplot(x=h_intra, fill=True, color="#2B5CE6", label="Intra-Class", ax=axes[0], alpha=0.4)
    sns.kdeplot(x=h_inter, fill=True, color="#D63030", label="Inter-Class", ax=axes[0], alpha=0.4)
    if h_intra.size > 0:
        axes[0].axvline(float(np.mean(h_intra)), color="#2B5CE6", linestyle="--", linewidth=2.0, alpha=0.9)
    if h_inter.size > 0:
        axes[0].axvline(float(np.mean(h_inter)), color="#D63030", linestyle="--", linewidth=2.0, alpha=0.9)
    axes[0].set_xlabel("Distance", fontsize=11)
    axes[0].set_ylabel("Density", fontsize=11)
    axes[0].legend(loc="upper right", fontsize=10)

    # PointNeXt (right)
    sns.kdeplot(x=p_intra, fill=True, color="#2B5CE6", label="Intra-Class", ax=axes[1], alpha=0.4)
    sns.kdeplot(x=p_inter, fill=True, color="#D63030", label="Inter-Class", ax=axes[1], alpha=0.4)
    if p_intra.size > 0:
        axes[1].axvline(float(np.mean(p_intra)), color="#2B5CE6", linestyle="--", linewidth=2.0, alpha=0.9)
    if p_inter.size > 0:
        axes[1].axvline(float(np.mean(p_inter)), color="#D63030", linestyle="--", linewidth=2.0, alpha=0.9)
    axes[1].set_xlabel("Distance", fontsize=11)
    axes[1].legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)


def find_best_splitting_query(
    distance_matrices: Dict[str, np.ndarray],
    labels: np.ndarray,
    entries: List[dict],
    n_candidates: int = 50,
) -> Tuple[str, str]:
    """
    Task 8: Find query that maximally splits method rankings using Jaccard distance.

    Returns: (model_id, category) of best query
    """
    method_names = list(distance_matrices.keys())
    if len(method_names) < 2:
        raise ValueError(f"Need at least 2 methods, got {len(method_names)}")

    n = distance_matrices[method_names[0]].shape[0]
    candidate_indices = random.sample(range(n), min(n_candidates, n))

    best_query_idx = None
    best_mean_disagreement = -1.0

    for query_idx in candidate_indices:
        # Compute top-5 rankings for all methods
        rankings: Dict[str, List[int]] = {}
        for method_name, dist_matrix in distance_matrices.items():
            dists = dist_matrix[query_idx, :]
            # Get top-5 excluding self
            top5_idx = np.argsort(dists)[:6]
            top5_idx = [i for i in top5_idx if i != query_idx][:5]
            rankings[method_name] = top5_idx

        # Compute pairwise Jaccard distances
        jaccard_distances = []
        method_list = list(rankings.keys())
        for i in range(len(method_list)):
            for j in range(i+1, len(method_list)):
                set_i = set(rankings[method_list[i]])
                set_j = set(rankings[method_list[j]])
                intersection = len(set_i & set_j)
                union = len(set_i | set_j)
                jaccard_dist = 1.0 - (intersection / union) if union > 0 else 0.0
                jaccard_distances.append(jaccard_dist)

        mean_disagreement = float(np.mean(jaccard_distances)) if jaccard_distances else 0.0

        if mean_disagreement > best_mean_disagreement:
            best_mean_disagreement = mean_disagreement
            best_query_idx = query_idx

    if best_query_idx is None:
        best_query_idx = candidate_indices[0]

    query_model_id = entries[best_query_idx]["model_id"]
    query_category = entries[best_query_idx]["category"]

    return query_model_id, query_category


def plot_retrieval_grid_thesis(
    query_model_id: str,
    query_category: str,
    distance_matrices: Dict[str, np.ndarray],
    entries: List[dict],
    save_path: Path,
    n_retrievals: int = 5,
) -> None:
    """
    Task 8: Thesis-styled retrieval grid (7 methods × 6 columns: query + top-5).
    Renders 3D point clouds with color coding: blue=query, green=correct, red=incorrect.
    """
    # Find query entry index
    query_idx = None
    for idx, entry in enumerate(entries):
        if entry["model_id"] == query_model_id:
            query_idx = idx
            break

    if query_idx is None:
        raise ValueError(f"Query model {query_model_id} not found in entries")

    # Load query point cloud
    query_path = entries[query_idx]["file_path"]
    if query_path is None or not query_path.exists():
        raise ValueError(f"Query point cloud not found: {query_path}")

    query_cloud = normalize_cloud(load_array(query_path))
    query_points = query_cloud[:, [0, 2, 1]][::3]  # Prepare for plotting

    # Get method names and retrieve top-N for each
    method_names = sorted(distance_matrices.keys())
    retrieved_indices: Dict[str, List[int]] = {}

    for method_name in method_names:
        dist_matrix = distance_matrices[method_name]
        dists = dist_matrix[query_idx, :]
        top_idx = np.argsort(dists)[:n_retrievals+1]
        top_idx = [i for i in top_idx if i != query_idx][:n_retrievals]
        retrieved_indices[method_name] = top_idx

    # Create figure grid
    n_methods = len(method_names)
    n_cols = n_retrievals + 1

    fig = plt.figure(figsize=(14, 3.5 * n_methods))

    for row, method_name in enumerate(method_names):
        # Query column
        ax = fig.add_subplot(n_methods, n_cols, row * n_cols + 1, projection="3d")
        ax.scatter(*query_points.T, c="#1f77b4", s=20, alpha=0.6)
        apply_equal_3d_axes(ax, query_points)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.text2D(0.5, -0.15, query_category, transform=ax.transAxes, ha="center", fontsize=10)

        # Retrieved columns
        for col, retrieved_idx in enumerate(retrieved_indices[method_name]):
            ax = fig.add_subplot(n_methods, n_cols, row * n_cols + col + 2, projection="3d")

            retrieved_path = entries[retrieved_idx]["file_path"]
            if retrieved_path is not None and retrieved_path.exists():
                retrieved_cloud = normalize_cloud(load_array(retrieved_path))
                retrieved_points = retrieved_cloud[:, [0, 2, 1]][::3]
            else:
                retrieved_points = np.array([[0, 0, 0]])

            # Color: green if same category, red if different
            is_correct = entries[retrieved_idx]["category"] == query_category
            color = "#2ca02c" if is_correct else "#d62728"

            ax.scatter(*retrieved_points.T, c=color, s=20, alpha=0.6)
            apply_equal_3d_axes(ax, retrieved_points)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            ax.text2D(0.5, -0.15, entries[retrieved_idx]["category"], transform=ax.transAxes, ha="center", fontsize=10)

        # Method label on left
        fig.text(0.02, 0.5 + (n_methods - 1 - row) * (1.0 / n_methods) - 0.025, method_name,
                rotation=90, va="center", fontsize=12, fontweight="bold")

    fig.tight_layout(rect=[0.04, 0, 1, 1])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", format="pdf")
    plt.close(fig)


def main() -> None:
    apply_thesis_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    outlier_path = PLOTS_DIR / "12_outlier_showcase_10x2.pdf"
    tsne_path = PLOTS_DIR / "13_tsne_setrandom_hausdorff_vs_pointnext.pdf"
    confusion_path = PLOTS_DIR / "14_top10_retrieval_confusion_setrandom.pdf"
    kde_path = PLOTS_DIR / "15_intra_vs_inter_distance_kde_setrandom.pdf"
    thesis_confusion_paths: List[Path] = []

    plot_outlier_showcase_grid(outlier_path)

    hausdorff, pointnext, labels = build_shared_setrandom_data()
    plot_tsne_projection(hausdorff, pointnext, labels, tsne_path)
    plot_top10_confusion_matrices(hausdorff, pointnext, labels, confusion_path)
    plot_intra_inter_kde(hausdorff, pointnext, labels, kde_path)

    distance_matrices, thesis_labels, thesis_entries = build_all_setrandom_distance_matrices()
    for method_name in sorted(distance_matrices.keys()):
        thesis_confusion_path = PLOTS_DIR / f"16_thesis_confusion_setrandom_{method_name}.pdf"
        plot_confusion_matrix_thesis(
            method_name=method_name,
            distance_matrix=distance_matrices[method_name],
            labels=thesis_labels,
            category_order=CATEGORY_ORDER,
            save_path=thesis_confusion_path,
        )
        thesis_confusion_paths.append(thesis_confusion_path)

    thesis_kde_path = PLOTS_DIR / "17_thesis_intra_inter_kde_setrandom.pdf"
    plot_intra_inter_kde_thesis(
        hausdorff=hausdorff,
        pointnext=pointnext,
        labels=thesis_labels,
        save_path=thesis_kde_path,
    )

    best_query_model_id, best_query_category = find_best_splitting_query(
        distance_matrices=distance_matrices,
        labels=thesis_labels,
        entries=thesis_entries,
    )
    thesis_retrieval_path = PLOTS_DIR / f"18_thesis_retrieval_grid_setrandom_{best_query_model_id}.pdf"
    plot_retrieval_grid_thesis(
        query_model_id=best_query_model_id,
        query_category=best_query_category,
        distance_matrices=distance_matrices,
        entries=thesis_entries,
        save_path=thesis_retrieval_path,
    )

    print("Saved plots to:")
    print(f"  - {outlier_path}")
    print(f"  - {tsne_path}")
    print(f"  - {confusion_path}")
    print(f"  - {kde_path}")
    for path in thesis_confusion_paths:
        print(f"  - {path}")
    print(f"  - {thesis_kde_path}")
    print(f"  - {thesis_retrieval_path}")


if __name__ == "__main__":
    main()
