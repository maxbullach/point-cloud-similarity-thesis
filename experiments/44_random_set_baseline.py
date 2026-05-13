# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 44: Baseline Retrieval Performance (Random Set)

Generates five comprehensive visualizations for final thesis reporting on SetRandom:
1) Per-Category mAP Heatmap (10×7): Categories × Measures
2) t-SNE Comparison (2 subplots): Hausdorff vs. PointNeXt, colored by category
3) Intra- vs. Inter-Class Distance KDE (1 plot): Hausdorff + PointNeXt combined
4) Top-10 Retrieval Confusion Matrix (10×10): PointNeXt only, row-normalized
5) Top-10 Retrieval Examples Grid (3 queries × 5 measures × 10 results): 3D point cloud thumbnails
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
import pandas as pd
import seaborn as sns
import torch
from matplotlib.colors import LogNorm
from sklearn.manifold import TSNE

# Add project root to sys.path for thesis_style import
PROJECT_ROOT_PATH = PathlibPath(__file__).resolve().parent.parent
if str(PROJECT_ROOT_PATH) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT_PATH))

from src.thesis_style import CATEGORY_COLORS, METRIC_COLORS, MODEL_COLORS, apply_thesis_style, save_figure

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FINAL_ROOT = PROJECT_ROOT / "results" / "final_retrieval_evaluation"
PLOTS_DIR = FINAL_ROOT / "plots"
POINTCLOUD_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS"

SET_NAME = "SetRandom"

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

ML_MODELS = {
	"pointnet2": "PointNet2",
	"pointnext": "PointNeXt",
	"dgcnn": "DGCNN",
}

BASELINE_METRICS = ["CD", "EMD", "Hausdorff", "APML"]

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

FURNITURE_SYNSETS = ["03001627", "04256520", "04379243", "02828884"]  # Chair, Sofa, Table, Bench
VEHICLE_SYNSETS = ["02691156", "02958343", "04530566"]  # Airplane, Car, Watercraft
FILIGREE_SYNSETS = ["04090263", "03636649", "03467517"]  # Rifle, Lamp, Guitar


def load_json(path: Path) -> dict:
	with path.open("r", encoding="utf-8") as f:
		return json.load(f)


def load_distance_matrix(path: Path) -> np.ndarray:
	data = torch.load(path, map_location="cpu")
	if isinstance(data, torch.Tensor):
		mat = data
	elif isinstance(data, dict):
		for key in ["distance_matrix", "matrix", "distances"]:
			if key in data and isinstance(data[key], torch.Tensor):
				mat = data[key]
				break
		else:
			raise ValueError(f"Unsupported .pt dict schema in {path}")
	else:
		raise ValueError(f"Unsupported .pt payload type in {path}: {type(data)}")
	return mat.detach().cpu().numpy().astype(np.float64)


def entries_from_metadata(metadata_path: Path, pointcloud_root: Path) -> List[dict]:
	meta = load_json(metadata_path)
	categories = meta.get("categories", {})
	entries: List[dict] = []

	if "resolved_entries" in meta:
		for e in meta["resolved_entries"]:
			model_id = e["model_id"]
			synset_id = e.get("synset_id")
			category = e.get("category")
			if synset_id is None and category is not None:
				inv = {v: k for k, v in categories.items()}
				synset_id = inv.get(category)
			file_path = pointcloud_root / str(synset_id) / f"{model_id}.npy" if synset_id else None
			entries.append(
				{
					"model_id": model_id,
					"synset_id": synset_id,
					"category": category,
					"file_path": file_path,
				}
			)
		return entries

	if "model_entries" in meta and categories:
		for e in meta["model_entries"]:
			model_id = str(e.get("model_id", "")).strip()
			synset_id = str(e.get("synset_id", "")).strip()
			if not model_id or not synset_id:
				raise ValueError(f"Invalid model entry in {metadata_path}: {e}")
			if synset_id not in categories:
				raise ValueError(f"Unknown synset_id in {metadata_path}: {synset_id}")
			entries.append(
				{
					"model_id": model_id,
					"synset_id": synset_id,
					"category": categories[synset_id],
					"file_path": pointcloud_root / synset_id / f"{model_id}.npy",
				}
			)
		return entries

	raise ValueError(
		f"Unsupported metadata schema in {metadata_path}. "
		"Expected 'resolved_entries' or strict 'model_entries'."
	)


def precision_at_k(matrix: np.ndarray, labels: Sequence[str], k: int) -> Tuple[float, Dict[str, float]]:
	n = matrix.shape[0]
	if n == 0:
		return float("nan"), {}
	labels_arr = np.asarray(labels)

	per_query = []
	category_scores: Dict[str, List[float]] = {}
	for i in range(n):
		row = matrix[i]
		order = np.argsort(row)
		order = order[order != i]
		top = order[: min(k, len(order))]
		if len(top) == 0:
			continue
		correct = (labels_arr[top] == labels_arr[i]).astype(np.float64)
		score = float(correct.mean())
		per_query.append(score)
		category_scores.setdefault(labels_arr[i], []).append(score)

	overall = float(np.mean(per_query)) if per_query else float("nan")
	by_cat = {k_cat: float(np.mean(v)) for k_cat, v in category_scores.items()}
	return overall, by_cat


def scatter_categories(ax: plt.Axes, coords: np.ndarray, labels: np.ndarray) -> None:
	"""Scatter plot colored by category."""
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


def split_intra_inter_upper_triangle(matrix: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
	"""Split distance matrix upper triangle into intra-class and inter-class distances."""
	triu_i, triu_j = np.triu_indices(matrix.shape[0], k=1)
	dists = matrix[triu_i, triu_j]
	same = labels[triu_i] == labels[triu_j]
	intra = dists[same]
	inter = dists[~same]
	return intra, inter


def top10_confusion(matrix: np.ndarray, labels: np.ndarray) -> np.ndarray:
	"""Compute top-10 retrieval confusion matrix (row-normalized)."""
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


# ==================== VIZ 1: Per-Category mAP Heatmap ====================

def plot_map_heatmap(
	geometric_matrices: Dict[str, np.ndarray],
	ml_matrices: Dict[str, np.ndarray],
	labels: np.ndarray,
	save_path: Path,
) -> None:
	"""
	Create 10×7 heatmap: Categories × Measures.
	Measures: CD, EMD, Hausdorff, APML, PointNet2, PointNeXt, DGCNN.
	"""
	print(f"Generating mAP heatmap... {save_path}")
	measures_order = ["CD", "EMD", "Hausdorff", "APML", "PointNet2", "PointNeXt", "DGCNN"]
	data = []

	for cat in CATEGORY_ORDER:
		row = []
		for measure in measures_order:
			if measure in geometric_matrices:
				mat = geometric_matrices[measure]
				_, by_cat = precision_at_k(mat, labels, k=10)
				score = by_cat.get(cat, float("nan"))
			elif measure in ml_matrices:
				mat = ml_matrices[measure]
				_, by_cat = precision_at_k(mat, labels, k=10)
				score = by_cat.get(cat, float("nan"))
			else:
				score = float("nan")
			row.append(score)
		data.append(row)

	df = pd.DataFrame(data, columns=measures_order, index=CATEGORY_ORDER)

	fig, ax = plt.subplots(figsize=(14, 10))
	sns.heatmap(
		df,
		ax=ax,
		cmap="viridis",
		annot=True,
		fmt=".3f",
		cbar_kws={"label": "mAP (P@10)"},
		vmin=0.0,
		vmax=1.0,
	)
	ax.set_xlabel("Measure")
	ax.set_ylabel("Category")
	fig.tight_layout()
	fig.savefig(save_path, dpi=300, bbox_inches="tight")
	plt.close(fig)
	print(f"  ✓ Saved: {save_path}")


# ==================== VIZ 2: t-SNE Comparison ====================

def plot_tsne_comparison(
	hausdorff_matrix: np.ndarray,
	pointnext_matrix: np.ndarray,
	labels: np.ndarray,
	save_path: Path,
) -> None:
	"""Create 2-subplot t-SNE plot: Hausdorff vs. PointNeXt."""
	print(f"Generating t-SNE comparison... {save_path}")

	tsne_h = TSNE(n_components=2, metric="precomputed", init="random", random_state=42)
	hausdorff_2d = tsne_h.fit_transform(hausdorff_matrix)
	print(f"  Hausdorff t-SNE fit complete")

	tsne_p = TSNE(n_components=2, metric="precomputed", init="random", random_state=42)
	pointnext_2d = tsne_p.fit_transform(pointnext_matrix)
	print(f"  PointNeXt t-SNE fit complete")

	fig, axes = plt.subplots(1, 2, figsize=(20, 9))

	scatter_categories(axes[0], hausdorff_2d, labels)
	axes[0].set_title("Hausdorff Distance Space", fontsize=14, pad=10)

	scatter_categories(axes[1], pointnext_2d, labels)
	axes[1].set_title("PointNeXt Latent Space", fontsize=14, pad=10)

	handles, legend_labels = axes[1].get_legend_handles_labels()
	fig.legend(handles, legend_labels, loc="lower center", ncol=5, frameon=True, fontsize=11)
	fig.tight_layout(rect=(0, 0.08, 1, 1))
	fig.savefig(save_path, dpi=300, bbox_inches="tight")
	plt.close(fig)
	print(f"  ✓ Saved: {save_path}")


# ==================== VIZ 3: Intra/Inter-Class KDE ====================

def plot_kde_intra_inter(
	hausdorff_matrix: np.ndarray,
	pointnext_matrix: np.ndarray,
	labels: np.ndarray,
	save_path: Path,
) -> None:
	"""Create combined KDE plot: intra-class vs inter-class for both metrics."""
	print(f"Generating KDE intra/inter plot... {save_path}")

	h_intra, h_inter = split_intra_inter_upper_triangle(hausdorff_matrix, labels)
	p_intra, p_inter = split_intra_inter_upper_triangle(pointnext_matrix, labels)

	fig, axes = plt.subplots(1, 2, figsize=(18, 7))

	# Hausdorff
	sns.kdeplot(
		x=h_intra,
		fill=True,
		color=METRIC_COLORS.get("CD", "#1f77b4"),
		label="Intra-Class (Same Category)",
		ax=axes[0],
		alpha=0.35,
	)
	sns.kdeplot(
		x=h_inter,
		fill=True,
		color=METRIC_COLORS.get("EMD", "#ff7f0e"),
		label="Inter-Class (Different Categories)",
		ax=axes[0],
		alpha=0.35,
	)
	if h_intra.size > 0:
		axes[0].axvline(
			float(np.mean(h_intra)),
			color=METRIC_COLORS.get("CD", "#1f77b4"),
			linestyle="--",
			linewidth=2.0,
			alpha=0.95,
		)
	if h_inter.size > 0:
		axes[0].axvline(
			float(np.mean(h_inter)),
			color=METRIC_COLORS.get("EMD", "#ff7f0e"),
			linestyle="--",
			linewidth=2.0,
			alpha=0.95,
		)
	axes[0].set_title("Hausdorff Distance", fontsize=13, pad=8)
	axes[0].set_xlabel("Distance")
	axes[0].set_ylabel("Density")
	axes[0].legend(fontsize=10)
	axes[0].grid(alpha=0.2)

	# PointNeXt
	pn_color = MODEL_COLORS.get("PointNeXt", "#2ca02c")
	inter_color = METRIC_COLORS.get("HD", "#d62728")
	sns.kdeplot(
		x=p_intra,
		fill=True,
		color=pn_color,
		label="Intra-Class (Same Category)",
		ax=axes[1],
		alpha=0.35,
	)
	sns.kdeplot(
		x=p_inter,
		fill=True,
		color=inter_color,
		label="Inter-Class (Different Categories)",
		ax=axes[1],
		alpha=0.35,
	)
	if p_intra.size > 0:
		axes[1].axvline(
			float(np.mean(p_intra)),
			color=pn_color,
			linestyle="--",
			linewidth=2.0,
			alpha=0.95,
		)
	if p_inter.size > 0:
		axes[1].axvline(
			float(np.mean(p_inter)),
			color=inter_color,
			linestyle="--",
			linewidth=2.0,
			alpha=0.95,
		)
	axes[1].set_title("PointNeXt Embeddings", fontsize=13, pad=8)
	axes[1].set_xlabel("Distance")
	axes[1].set_ylabel("Density")
	axes[1].legend(fontsize=10)
	axes[1].grid(alpha=0.2)

	fig.tight_layout()
	fig.savefig(save_path, dpi=300, bbox_inches="tight")
	plt.close(fig)
	print(f"  ✓ Saved: {save_path}")


# ==================== VIZ 4: Top-10 Confusion Matrix ====================

def plot_confusion_matrix(
	pointnext_matrix: np.ndarray,
	labels: np.ndarray,
	save_path: Path,
) -> None:
	"""Create 10×10 confusion matrix for PointNeXt top-10 retrieval."""
	print(f"Generating confusion matrix... {save_path}")

	conf = top10_confusion(pointnext_matrix, labels)
	eps = 1e-4
	conf_plot = np.where(conf <= 0.0, eps, conf)

	fig, ax = plt.subplots(figsize=(12, 10))
	sns.heatmap(
		conf_plot,
		ax=ax,
		cmap="viridis",
		norm=LogNorm(vmin=0.001, vmax=1.0),
		annot=True,
		fmt=".1%",
		xticklabels=CATEGORY_ORDER,
		yticklabels=CATEGORY_ORDER,
		cbar_kws={"label": "Normalized Retrieval Share"},
	)
	ax.set_xlabel("Retrieved Category")
	ax.set_ylabel("Query Category")
	fig.tight_layout()
	fig.savefig(save_path, dpi=300, bbox_inches="tight")
	plt.close(fig)
	print(f"  ✓ Saved: {save_path}")


# ==================== VIZ 5: Top-10 Retrieval Grid ====================

def normalize_pointcloud(pts: np.ndarray) -> np.ndarray:
	"""Normalize point cloud to unit sphere."""
	pts = pts[:, :3].astype(np.float32)
	center = np.mean(pts, axis=0, keepdims=True)
	pts = pts - center
	scale = np.max(np.linalg.norm(pts, axis=1))
	if scale > 1e-6:
		pts = pts / scale
	return pts


def plot_retrieval_grid(
	matrices_dict: Dict[str, np.ndarray],
	entries: List[dict],
	labels_arr: np.ndarray,
	save_path: Path,
) -> None:
	"""
	Create 3-row × (5 measures × 10 results) grid of 3D point cloud thumbnails.
	Rows: Furniture (Chair), Vehicle (Airplane), Filigree (Guitar) examples.
	Columns: Top-10 results for each of 5 measures (CD, EMD, PointNet2, PointNeXt, DGCNN).
	"""
	print(f"Generating retrieval grid... {save_path}")
	np.random.seed(42)
	random.seed(42)

	# Select 3 query models: one from Furniture, Vehicle, Filigree
	furniture_models = [e for e in entries if e["synset_id"] in FURNITURE_SYNSETS]
	vehicle_models = [e for e in entries if e["synset_id"] in VEHICLE_SYNSETS]
	filigree_models = [e for e in entries if e["synset_id"] in FILIGREE_SYNSETS]

	queries = []
	if furniture_models:
		queries.append(random.choice(furniture_models))
	if vehicle_models:
		queries.append(random.choice(vehicle_models))
	if filigree_models:
		queries.append(random.choice(filigree_models))

	if len(queries) < 3:
		print(f"  Warning: Could only find {len(queries)} query categories. Proceeding with available.")

	measures_order = ["CD", "EMD", "PointNet2", "PointNeXt", "DGCNN"]
	n_rows = len(queries)
	n_cols = len(measures_order) * 11  # 1 query + 10 results per measure
	fig = plt.figure(figsize=(n_cols * 0.4, n_rows * 0.5))

	# Build entry index for fast lookup
	entry_by_id = {e["model_id"]: (idx, e) for idx, e in enumerate(entries)}

	for row_idx, query_entry in enumerate(queries):
		query_idx = entry_by_id[query_entry["model_id"]][0]
		query_label = labels_arr[query_idx]

		for col_idx, measure in enumerate(measures_order):
			if measure not in matrices_dict:
				print(f"  Skipping {measure} (not loaded)")
				continue

			matrix = matrices_dict[measure]
			distances = matrix[query_idx]
			order = np.argsort(distances)
			order = order[order != query_idx][:10]

			# Plot query in first subplot of this measure
			subplot_idx = row_idx * n_cols + col_idx * 11 + 1
			ax = fig.add_subplot(n_rows, n_cols, subplot_idx, projection="3d")
			ax.set_facecolor("lightgray")

			query_path = query_entry["file_path"]
			if query_path and query_path.exists():
				pts = normalize_pointcloud(np.load(query_path))
				ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, c="blue", alpha=0.6)
			ax.set_xlim(-1, 1)
			ax.set_ylim(-1, 1)
			ax.set_zlim(-1, 1)
			ax.set_axis_off()

			# Plot top-10 results
			for result_rank, result_idx in enumerate(order):
				subplot_idx = row_idx * n_cols + col_idx * 11 + result_rank + 2
				ax = fig.add_subplot(n_rows, n_cols, subplot_idx, projection="3d")

				result_label = labels_arr[result_idx]
				is_correct = result_label == query_label
				frame_color = "green" if is_correct else "red"
				ax.set_facecolor(frame_color if is_correct else "#ffcccc")

				result_entry = entries[result_idx]
				result_path = result_entry["file_path"]
				if result_path and result_path.exists():
					pts = normalize_pointcloud(np.load(result_path))
					ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, c="darkblue", alpha=0.6)
				ax.set_xlim(-1, 1)
				ax.set_ylim(-1, 1)
				ax.set_zlim(-1, 1)
				ax.set_axis_off()

	fig.tight_layout(pad=0.1, w_pad=0.01, h_pad=0.01)
	fig.savefig(save_path, dpi=150, bbox_inches="tight")
	plt.close(fig)
	print(f"  ✓ Saved: {save_path}")


# ==================== Main ====================

def main() -> None:
	apply_thesis_style()
	PLOTS_DIR.mkdir(parents=True, exist_ok=True)

	print("\n" + "=" * 80)
	print("EXPERIMENT 44: Baseline Retrieval Performance (Random Set)")
	print("=" * 80)

	# ---- Load SetRandom Data ----
	print("\n[1/8] Loading SetRandom metadata and distance matrices...")

	# Load metadata
	geometric_meta_path = FINAL_ROOT / "geometric" / f"{SET_NAME}_metadata.json"
	entries = entries_from_metadata(geometric_meta_path, POINTCLOUD_ROOT)
	labels_arr = np.array([e["category"] for e in entries])
	print(f"  ✓ Loaded {len(entries)} entries across {len(np.unique(labels_arr))} categories")

	# Load geometric matrices
	geometric_matrices = {}
	for metric in BASELINE_METRICS:
		matrix_path = FINAL_ROOT / "geometric" / f"{SET_NAME}_{metric}_matrix.pt"
		if matrix_path.exists():
			geometric_matrices[metric] = load_distance_matrix(matrix_path)
			print(f"  ✓ Loaded {metric}: {geometric_matrices[metric].shape}")
		else:
			print(f"  ⚠ {metric} not found: {matrix_path}")

	# Load ML model matrices
	ml_matrices = {}
	for model_key, model_name in ML_MODELS.items():
		model_dir = FINAL_ROOT / model_key
		matrix_path = model_dir / f"{SET_NAME}_{model_name}_Cosine_matrix.pt"
		if matrix_path.exists():
			ml_matrices[model_name] = load_distance_matrix(matrix_path)
			print(f"  ✓ Loaded {model_name}: {ml_matrices[model_name].shape}")
		else:
			print(f"  ⚠ {model_name} not found: {matrix_path}")

	# ---- Generate Visualizations ----
	print("\n[2/8] Generating Visualization 1: Per-Category mAP Heatmap...")
	plot_map_heatmap(geometric_matrices, ml_matrices, labels_arr, PLOTS_DIR / "44_map_heatmap_setrand.pdf")

	print("\n[3/8] Generating Visualization 2: t-SNE Comparison...")
	if "Hausdorff" in geometric_matrices and "PointNeXt" in ml_matrices:
		plot_tsne_comparison(
			geometric_matrices["Hausdorff"],
			ml_matrices["PointNeXt"],
			labels_arr,
			PLOTS_DIR / "44_tsne_hausdorff_vs_pointnext_setrand.pdf",
		)
	else:
		print("  ✗ Skipped: Hausdorff or PointNeXt matrix missing")

	print("\n[4/8] Generating Visualization 3: Intra/Inter-Class KDE...")
	if "Hausdorff" in geometric_matrices and "PointNeXt" in ml_matrices:
		plot_kde_intra_inter(
			geometric_matrices["Hausdorff"],
			ml_matrices["PointNeXt"],
			labels_arr,
			PLOTS_DIR / "44_kde_intra_inter_setrand.pdf",
		)
	else:
		print("  ✗ Skipped: Hausdorff or PointNeXt matrix missing")

	print("\n[5/8] Generating Visualization 4: Top-10 Confusion Matrix (PointNeXt)...")
	if "PointNeXt" in ml_matrices:
		plot_confusion_matrix(
			ml_matrices["PointNeXt"],
			labels_arr,
			PLOTS_DIR / "44_confusion_top10_pointnext_setrand.pdf",
		)
	else:
		print("  ✗ Skipped: PointNeXt matrix missing")

	print("\n[6/8] Generating Visualization 5: Top-10 Retrieval Grid...")
	# Combine all available matrices for grid (use CD, EMD, PointNet2, PointNeXt, DGCNN)
	grid_matrices = {}
	for metric in ["CD", "EMD"]:
		if metric in geometric_matrices:
			grid_matrices[metric] = geometric_matrices[metric]
	for model_name in ["PointNet2", "PointNeXt", "DGCNN"]:
		if model_name in ml_matrices:
			grid_matrices[model_name] = ml_matrices[model_name]

	if len(grid_matrices) >= 5:
		plot_retrieval_grid(
			grid_matrices,
			entries,
			labels_arr,
			PLOTS_DIR / "44_top10_grid_setrand.pdf",
		)
	else:
		print(f"  ✗ Skipped: Need ≥5 measures, found {len(grid_matrices)}")

	print("\n[7/8] Summary of Generated Plots:")
	for plot_file in sorted(PLOTS_DIR.glob("44_*.pdf")):
		print(f"  ✓ {plot_file.name}")

	print("\n[8/8] Experiment 44 Complete!")
	print("=" * 80 + "\n")


if __name__ == "__main__":
	main()
