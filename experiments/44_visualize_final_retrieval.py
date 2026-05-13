# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 44: Final Retrieval Visualization Suite

Generates summary and qualitative plots for final retrieval evaluation:
		out_path = PLOTS_DIR / "06_overall_map_heatmap_all_datasets.pdf",
2) All-method grouped bar charts (ML + classical baselines).
3) Precision@k decay line plot on SetSemantic.
4) Per-category mAP heatmap on SetSemantic.
5) Top-10 qualitative retrieval grid from a chosen query.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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

# Add project root to sys.path for thesis_style import
PROJECT_ROOT_PATH = PathlibPath(__file__).resolve().parent.parent
if str(PROJECT_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_PATH))

from src.thesis_style import METRIC_COLORS, MODEL_COLORS, apply_thesis_style, save_figure, HATCH_STYLES
import matplotlib.colors as mcolors


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FINAL_ROOT = PROJECT_ROOT / "results" / "final_retrieval_evaluation"
PLOTS_DIR = FINAL_ROOT / "plots"
BASELINE_47_ROOT = FINAL_ROOT / "geometric"
POINTCLOUD_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS"
MEDOID_32_ROOT = PROJECT_ROOT / "results" / "32"
MEDOID_36_ROOT = PROJECT_ROOT / "results" / "36"

SET_ORDER = ["SetGeometric", "SetSemantic", "SetRandom"]
SET_LABELS = {
	"SetGeometric": "SetGeometric",
	"SetSemantic": "SetSemantic",
	"SetRandom": "SetRandom",
}
LINE_K_VALUES = [1, 5, 10, 20]
BAR_COLUMNS = ["mAP", "P@1"]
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
	"pointnet2": "PointNet++",
	"dgcnn": "DGCNN",
	"pointnext": "PointNeXt",
}

ML_MODELS_ORDERED = ["PointNet++", "DGCNN", "PointNeXt"]
# Mapping from display names to file names (for loading existing matrix files)
ML_MODELS_FILE_NAMES = {
	"PointNet++": "PointNet2",
	"DGCNN": "DGCNN",
	"PointNeXt": "PointNeXt",
}
BASELINE_METRICS = ["CD", "EMD", "HD", "APML"]
BASELINE_METRICS_ORDERED = ["CD", "EMD", "HD", "APML"]
# Mapping from display names to file names for metrics
BASELINE_METRICS_FILE_NAMES = {
	"CD": "CD",
	"EMD": "EMD",
	"HD": "Hausdorff",
	"APML": "APML",
}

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

ML_MATRIX_BY_SET = {
	"SetGeometric": "SetGeometric_{model}_Cosine_matrix.pt",
	"SetSemantic": "SetSemantic_{model}_Cosine_matrix.pt",
	"SetRandom": "SetRandom_{model}_Cosine_matrix.pt",
}

BASELINE_SET_NAME_MAP = {
	"SetA": "SetGeometric",
	"SetCos": "SetSemantic",
	"SetRandom": "SetRandom",
}


# Style is applied globally via apply_thesis_style() in main()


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


def infer_shapenet_layout(root: Path, synset_ids: Sequence[str]) -> Path:
	if not synset_ids:
		return root
	if (root / synset_ids[0]).is_dir():
		return root
	nested = root / "ShapeNet_4096_FPS"
	if (nested / synset_ids[0]).is_dir():
		return nested
	return root


def build_model_index(pointcloud_root: Path, categories: Dict[str, str]) -> Dict[str, dict]:
	root = infer_shapenet_layout(pointcloud_root, list(categories.keys()))
	model_index: Dict[str, dict] = {}

	for synset_id, category_name in categories.items():
		synset_dir = root / synset_id
		if not synset_dir.exists():
			continue
		for npy_path in synset_dir.glob("*.npy"):
			model_id = npy_path.stem
			if model_id not in model_index:
				model_index[model_id] = {
					"model_id": model_id,
					"synset_id": synset_id,
					"category": category_name,
					"file_path": npy_path,
				}
	return model_index


def entries_from_metadata(metadata_path: Path, pointcloud_root: Path) -> List[dict]:
	meta = load_json(metadata_path)
	categories = meta.get("categories", {})
	entries: List[dict] = []

	if "resolved_entries" in meta:
		raw_root = infer_shapenet_layout(pointcloud_root, list(categories.keys()))
		for e in meta["resolved_entries"]:
			model_id = e["model_id"]
			synset_id = e.get("synset_id")
			category = e.get("category")
			if synset_id is None and category is not None:
				inv = {v: k for k, v in categories.items()}
				synset_id = inv.get(category)
			file_path = raw_root / str(synset_id) / f"{model_id}.npy" if synset_id else None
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
		raw_root = infer_shapenet_layout(pointcloud_root, list(categories.keys()))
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
					"file_path": raw_root / synset_id / f"{model_id}.npy",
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


def build_ml_overall_df() -> pd.DataFrame:
	rows = []
	for model_key, model_name in ML_MODELS.items():
		csv_path = FINAL_ROOT / model_key / "retrieval_metrics_all_sets.csv"
		df = pd.read_csv(csv_path)
		df = df[(df["Category"] == "Overall") & (df["DistanceMetric"] == "Cosine")].copy()

		for set_name in SET_ORDER:
			row = df[df["Set"] == set_name]
			if row.empty:
				continue
			row = row.iloc[0]
			# Use file name mapping to load the correct matrix file
			file_model_name = ML_MODELS_FILE_NAMES[model_name]
			matrix_path = FINAL_ROOT / model_key / ML_MATRIX_BY_SET[set_name].format(model=file_model_name)
			meta_path = FINAL_ROOT / model_key / f"{set_name}_metadata.json"
			entries = entries_from_metadata(meta_path, POINTCLOUD_ROOT)
			labels = [e.get("category") for e in entries]
			mat = load_distance_matrix(matrix_path)
			p20, _ = precision_at_k(mat, labels, 20)

			rows.append(
				{
					"Dataset": set_name,
					"Method": model_name,
					"mAP": float(row["mAP"]),
					"P@1": float(row["P@1"]),
					"P@5": float(row["P@5"]),
					"P@10": float(row["P@10"]),
					"P@20": p20,
				}
			)

	return pd.DataFrame(rows)


def build_baseline_overall_df() -> pd.DataFrame:
	metric_rows = []

	csv_path = BASELINE_47_ROOT / "retrieval_metrics_all_sets.csv"
	df = pd.read_csv(csv_path)
	df = df[df["Category"] == "Overall"].copy()

	metric_col = "Metric" if "Metric" in df.columns else "DistanceMetric"

	for _, row in df.iterrows():
		raw_set_name = str(row["Set"])
		set_name = BASELINE_SET_NAME_MAP.get(raw_set_name)
		if set_name is None:
			continue

		metric = str(row[metric_col])
		# Map file metric name to display metric name
		metric_display = "HD" if metric == "Hausdorff" else metric
		if metric_display not in BASELINE_METRICS_ORDERED:
			continue

		metric_rows.append(
			{
				"Dataset": set_name,
				"Method": metric_display,
				"mAP": float(row["mAP"]),
				"P@1": float(row["P@1"]),
				"P@5": float(row["P@5"]),
				"P@10": float(row["P@10"]),
				"P@20": float(row["P@20"]) if "P@20" in row else float("nan"),
			}
		)

	return pd.DataFrame(metric_rows)


def _desaturate(hex_color: str, factor: float = 0.1) -> str:
	"""Desaturate a hex color by blending with gray; factor in [0, 1]."""
	r, g, b = mcolors.to_rgb(hex_color)
	gray = (r + g + b) / 3.0
	r = r * (1.0 - factor) + gray * factor
	g = g * (1.0 - factor) + gray * factor
	b = b * (1.0 - factor) + gray * factor
	return mcolors.to_hex((r, g, b))


def _darken(hex_color: str, factor: float = 0.10) -> str:
	"""Return hex_color darkened by factor (0–1), per style guide Section 6."""
	r, g, b = mcolors.to_rgb(hex_color)
	return mcolors.to_hex((r * (1 - factor), g * (1 - factor), b * (1 - factor)))


def plot_grouped_bars(
    df: pd.DataFrame,
    methods: Sequence[str],
    save_path: Path,
    title_prefix: str,
    metric_columns: Sequence[str],
	fixed_ylim: Optional[Tuple[float, float]] = None,
    method_colors: Optional[Dict[str, Tuple[float, float, float]]] = None,
) -> None:
	fig, axes = plt.subplots(1, len(metric_columns), figsize=(7 * len(metric_columns), 5), sharey=False)
	color_lookup = {
		"PointNet2": MODEL_COLORS["PointNet++"],
		"PointNet++": MODEL_COLORS["PointNet++"],
		"PointNeXt": MODEL_COLORS["PointNeXt"],
		"DGCNN": MODEL_COLORS["DGCNN"],
		"CD": METRIC_COLORS["CD"],
		"EMD": METRIC_COLORS["EMD"],
		"APML": METRIC_COLORS["APML"],
		"Hausdorff": METRIC_COLORS["HD"],
		"HD": METRIC_COLORS["HD"],
	}
	if method_colors is not None:
		color_lookup.update(method_colors)

	for i, metric_name in enumerate(metric_columns):
		ax = axes[i]
		pivot = (
			df.pivot_table(index="Dataset", columns="Method", values=metric_name, aggfunc="mean")
			.reindex(SET_ORDER)
			.reindex(columns=methods)
		)

		x = np.arange(len(SET_ORDER), dtype=np.float64)
		width = 0.82 / max(len(methods), 1)

		for j, method in enumerate(methods):
			vals = pivot[method].to_numpy()
			# Add gap between models (j < 3) and metrics (j >= 3)
			n_models = 3
			gap = 0.03  # gap in data units
			if j < n_models:
				# Models: positions 0, 1, 2 as usual
				offset_within_group = j * width
			else:
				# Metrics: shifted right by gap + cumulative model width
				offset_within_group = n_models * width + gap + (j - n_models) * width
			offsets = x - 0.41 + width / 2.0 + offset_within_group
			bar_color = color_lookup.get(method, "#888888")
			ax.bar(
				offsets,
				vals,
				width=width,
				label=method,
				color=bar_color,
				edgecolor=_darken(bar_color),
				linewidth=0.5,
				hatch=HATCH_STYLES[j % len(HATCH_STYLES)],
			)

		flat_vals = pivot.to_numpy().reshape(-1)
		flat_vals = flat_vals[~np.isnan(flat_vals)]
		if fixed_ylim is not None:
			ax.set_ylim(fixed_ylim[0], fixed_ylim[1])
		elif flat_vals.size:
			min_val = float(np.min(flat_vals))
			max_val = float(np.max(flat_vals))
			bottom = max(0.01, min_val - 0.05)
			top = min(1.02, max(1.0, max_val + 0.03))
			ax.set_ylim(bottom, top)

		ax.set_xticks(x)
		ax.set_xticklabels([SET_LABELS.get(name, name) for name in SET_ORDER], rotation=0, ha="center")
		ax.tick_params(axis="x", labelsize=11, colors="#333333")
		ax.set_title(metric_name)
		ax.set_axisbelow(True)
		ax.grid(False)
		ax.yaxis.grid(True, color="#EEEEEE", linewidth=0.8)
		ax.spines["top"].set_visible(False)
		ax.spines["right"].set_visible(False)

		if i == 0:
			ax.set_ylabel("Score")

	handles, labels = axes[0].get_legend_handles_labels()
	fig.legend(
		handles,
		labels,
		loc="upper center",
		bbox_to_anchor=(0.5, 1.03),
		ncol=min(len(methods), 7),
		frameon=True,
	)
	fig.tight_layout(rect=(0, 0.02, 1, 0.92))
	fig.savefig(save_path, dpi=300, bbox_inches="tight")
	plt.close(fig)


def build_setsemantic_precision_df(ml_df: pd.DataFrame, baseline_df: pd.DataFrame) -> pd.DataFrame:
	keep_methods = ML_MODELS_ORDERED + BASELINE_METRICS_ORDERED
	all_df = pd.concat([ml_df, baseline_df], ignore_index=True)
	all_df = all_df[all_df["Dataset"] == "SetSemantic"].copy()
	# Rename methods to match style guide
	all_df["Method"] = all_df["Method"].replace("Hausdorff", "HD")
	all_df = all_df[all_df["Method"].isin(keep_methods)]
	return all_df


def plot_precision_decay_setsemantic(df: pd.DataFrame, save_path: Path) -> None:
	methods = ML_MODELS_ORDERED + BASELINE_METRICS_ORDERED
	fig, ax = plt.subplots(figsize=(9, 6))
	markers = ["o", "s", "D", "^", "v", "P", "X"]
	color_lookup = {
		"PointNet2": MODEL_COLORS["PointNet++"],
		"PointNet++": MODEL_COLORS["PointNet++"],
		"PointNeXt": MODEL_COLORS["PointNeXt"],
		"DGCNN": MODEL_COLORS["DGCNN"],
		"CD": METRIC_COLORS["CD"],
		"EMD": METRIC_COLORS["EMD"],
		"APML": METRIC_COLORS["APML"],
		"Hausdorff": METRIC_COLORS["HD"],
		"HD": METRIC_COLORS["HD"],
	}
	all_y: List[float] = []

	for i, method in enumerate(methods):
		row = df[df["Method"] == method]
		if row.empty:
			continue
		row = row.iloc[0]
		y = [float(row[f"P@{k}"]) for k in LINE_K_VALUES]
		all_y.extend(y)
		ax.plot(
			LINE_K_VALUES,
			y,
			marker=markers[i % len(markers)],
			linewidth=2.0,
			markersize=7,
			label=method,
			color=color_lookup[method],
		)

	ax.set_xlabel("$k$")
	ax.set_ylabel("Precision")
	ax.set_xticks(LINE_K_VALUES)
	if all_y:
		min_val = float(np.min(all_y))
		max_val = float(np.max(all_y))
		bottom = max(0.01, min_val - 0.05)
		top = min(1.02, max(1.0, max_val + 0.03))
		ax.set_ylim(bottom, top)
	ax.grid(axis="y", alpha=0.3)
	ax.legend(frameon=True, ncol=2)
	fig.tight_layout()
	fig.savefig(save_path, dpi=300, bbox_inches="tight")
	plt.close(fig)


SET_TO_DISPLAY_NAME = {
	"SetGeometric": "SetGeometric",
	"SetSemantic": "SetSemantic",
	"SetRandom": "SetRandom",
}

SET_TO_BASLINE_NAME = {
	"SetGeometric": "SetA",
	"SetSemantic": "SetCos",
	"SetRandom": "SetRandom",
}


def build_set_category_heatmap_df(set_name: str) -> pd.DataFrame:
	rows = []
	if set_name not in SET_TO_DISPLAY_NAME:
		raise ValueError(f"Unsupported set_name: {set_name}")

	for model_key, model_name in ML_MODELS.items():
		csv_path = FINAL_ROOT / model_key / f"retrieval_metrics_{set_name}.csv"
		df = pd.read_csv(csv_path)
		df = df[(df["DistanceMetric"] == "Cosine") & (df["Category"] != "Overall")].copy()
		for _, row in df.iterrows():
			rows.append({"Category": row["Category"], "Method": model_name, "mAP": float(row["mAP"])})

	baseline_csv = BASELINE_47_ROOT / "retrieval_metrics_all_sets.csv"
	bdf = pd.read_csv(baseline_csv)
	metric_col = "Metric" if "Metric" in bdf.columns else "DistanceMetric"
	bdf = bdf[
		(bdf["Set"] == SET_TO_BASLINE_NAME[set_name]) &
		(bdf[metric_col].isin(BASELINE_METRICS_FILE_NAMES.values())) &
		(bdf["Category"] != "Overall")
	].copy()
	for _, row in bdf.iterrows():
		metric_name = row[metric_col]
		if metric_name == "Hausdorff":
			metric_name = "HD"
		rows.append({"Category": row["Category"], "Method": metric_name, "mAP": float(row["mAP"])})

	heat_df = pd.DataFrame(rows)
	methods = ML_MODELS_ORDERED + BASELINE_METRICS_ORDERED
	return (
		heat_df.pivot_table(index="Category", columns="Method", values="mAP", aggfunc="mean")
		.reindex(index=CATEGORY_ORDER)
		.reindex(columns=methods)
	)


def build_setsemantic_heatmap_df() -> pd.DataFrame:
	return build_set_category_heatmap_df("SetSemantic")


def plot_heatmap(heatmap_df: pd.DataFrame, save_path: Path) -> None:
	fig, ax = plt.subplots(figsize=(12, 8))
	sns.heatmap(
		heatmap_df,
		annot=True,
		fmt=".3f",
		cmap="viridis",
		cbar_kws={"label": "mAP"},
		linewidths=0.8,
		linecolor="white",
		ax=ax,
	)
	# Add thick white line separator between models and metrics
	separator_x = len(ML_MODELS_ORDERED)
	ax.axvline(x=separator_x, color="white", linewidth=2.5, zorder=10)
	ax.set_xlabel("Model / Metric")
	ax.set_ylabel("ShapeNet Category")
	fig.tight_layout()
	fig.savefig(save_path, dpi=300, bbox_inches="tight")
	plt.close(fig)


def build_overall_map_heatmap_df(ml_df: pd.DataFrame, baseline_df: pd.DataFrame) -> pd.DataFrame:
	all_df = pd.concat([ml_df, baseline_df], ignore_index=True)
	methods = ML_MODELS_ORDERED + BASELINE_METRICS_ORDERED
	return (
		all_df.pivot_table(index="Dataset", columns="Method", values="mAP", aggfunc="mean")
		.reindex(index=SET_ORDER)
		.reindex(columns=methods)
	)


def plot_overall_map_heatmap(heatmap_df: pd.DataFrame, save_path: Path) -> None:
	fig, ax = plt.subplots(figsize=(12, 5.8))
	sns.heatmap(
		heatmap_df,
		annot=True,
		fmt=".3f",
		cmap="viridis",
		cbar_kws={"label": "mAP"},
		linewidths=0.8,
		linecolor="white",
		ax=ax,
	)
	# Add thick white line separator between models and metrics
	separator_x = len(ML_MODELS_ORDERED)
	ax.axvline(x=separator_x, color="white", linewidth=2.5, zorder=10)
	ax.set_xlabel("Model / Metric")
	ax.set_ylabel("Dataset")
	fig.tight_layout()
	fig.savefig(save_path, dpi=300, bbox_inches="tight")
	plt.close(fig)


def resolve_query_id(entries: Sequence[dict], target_category: Optional[str], explicit_query_id: Optional[str]) -> str:
	if explicit_query_id is not None:
		return explicit_query_id
	for e in entries:
		if target_category is None or e.get("category") == target_category:
			return str(e["model_id"])
	raise ValueError("Could not choose a query_id from metadata entries")


def normalize_cloud(arr: np.ndarray) -> np.ndarray:
	xyz = arr[:, :3].astype(np.float64)
	xyz = xyz - np.mean(xyz, axis=0, keepdims=True)
	scale = np.max(np.linalg.norm(xyz, axis=1))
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


def plot_top10_retrieval_grid(
	query_id: str,
	target_category: str,
	distance_matrix: np.ndarray,
	entries: Sequence[dict],
	save_path: Path,
	n_retrievals: int = 10,
) -> None:
	idx_by_model_id = {str(e["model_id"]): i for i, e in enumerate(entries)}
	if query_id not in idx_by_model_id:
		raise ValueError(f"query_id {query_id} not found in metadata entries")

	q_idx = idx_by_model_id[query_id]
	row = distance_matrix[q_idx]
	order = np.argsort(row)
	order = [idx for idx in order if idx != q_idx]
	top_idx = order[:n_retrievals]

	fig = plt.figure(figsize=(26, 4))
	n_cols = n_retrievals + 1

	# Query subplot
	q_entry = entries[q_idx]
	q_cloud = np.load(q_entry["file_path"])
	q_plot_xyz = prepare_plot_points(q_cloud)
	ax_q = fig.add_subplot(1, n_cols, 1, projection="3d")
	ax_q.scatter(
		q_plot_xyz[:, 0],
		q_plot_xyz[:, 1],
		q_plot_xyz[:, 2],
		s=2,
		c="#1f77b4",
		edgecolors="none",
		depthshade=True,
		alpha=0.7,
	)
	apply_equal_3d_axes(ax_q, q_plot_xyz)
	ax_q.view_init(elev=15, azim=-45)
	ax_q.set_axis_off()

	# Retrieval subplots
	for i, idx in enumerate(top_idx, start=2):
		e = entries[idx]
		cloud = np.load(e["file_path"])
		plot_xyz = prepare_plot_points(cloud)
		is_correct = e.get("category") == target_category
		color = "#2ca02c" if is_correct else "#d62728"

		ax = fig.add_subplot(1, n_cols, i, projection="3d")
		ax.scatter(
			plot_xyz[:, 0],
			plot_xyz[:, 1],
			plot_xyz[:, 2],
			s=2,
			c=color,
			edgecolors="none",
			depthshade=True,
			alpha=0.7,
		)
		apply_equal_3d_axes(ax, plot_xyz)
		ax.view_init(elev=15, azim=-45)
		ax.set_axis_off()

	fig.tight_layout()
	fig.savefig(save_path, dpi=300, bbox_inches="tight")
	plt.close(fig)


def run_large_setrandom_retrieval_grids() -> List[Path]:
	def render_setrandom_grid(
		source: dict,
		query_id_by_category: Dict[str, str],
		title: str,
		out_path: Path,
	) -> Path:
		eval_model = source["eval_model"]
		entries = source["entries"]
		matrix = source["matrix"]
		id_to_index = source["id_to_index"]

		fig = plt.figure(figsize=(25, 20))
		n_rows = len(CATEGORY_ORDER)
		n_cols = 11

		for row_idx, category in enumerate(CATEGORY_ORDER):
			query_model_id = query_id_by_category.get(category)
			if query_model_id is None or query_model_id not in id_to_index:
				continue

			q_idx = id_to_index[query_model_id]
			q_entry = entries[q_idx]
			q_points = prepare_plot_points(np.load(q_entry["file_path"]))

			ax_q = fig.add_subplot(n_rows, n_cols, row_idx * n_cols + 1, projection="3d")
			ax_q.scatter(
				q_points[:, 0],
				q_points[:, 1],
				q_points[:, 2],
				s=2,
				c="#1f77b4",
				edgecolors="none",
				depthshade=True,
				alpha=0.7,
			)
			apply_equal_3d_axes(ax_q, q_points)
			ax_q.view_init(elev=15, azim=-45)
			ax_q.set_axis_off()
			ax_q.text2D(
				-0.1,
				0.5,
				category,
				transform=ax_q.transAxes,
				fontsize=28,
				va="center",
				ha="right",
				rotation=90,
			)

			order = np.argsort(matrix[q_idx])
			order = [idx for idx in order if idx != q_idx][:10]

			for col_offset, idx in enumerate(order, start=2):
				e = entries[idx]
				plot_points = prepare_plot_points(np.load(e["file_path"]))
				color = "#2ca02c" if e.get("category") == category else "#d62728"

				ax = fig.add_subplot(n_rows, n_cols, row_idx * n_cols + col_offset, projection="3d")
				ax.scatter(
					plot_points[:, 0],
					plot_points[:, 1],
					plot_points[:, 2],
					s=2,
					c=color,
					edgecolors="none",
					depthshade=True,
					alpha=0.7,
				)
				apply_equal_3d_axes(ax, plot_points)
				ax.view_init(elev=15, azim=-45)
				ax.set_axis_off()
				if color == "#d62728":
					actual_category_name = str(e.get("category", "Unknown"))
					ax.text2D(
						0.5,
						-0.15,
						f"{actual_category_name}",
						transform=ax.transAxes,
						ha="center",
						va="top",
						fontsize=14,
						color="firebrick",
					)

		fig.subplots_adjust(wspace=0.0, hspace=0.3, left=0.06, right=0.995, top=0.96, bottom=0.01)
		fig.savefig(out_path, dpi=300, bbox_inches="tight")
		plt.close(fig)
		return out_path

	def load_setrandom_source(eval_model: str, matrix_path: Path, metadata_path: Path) -> dict:
		all_entries = entries_from_metadata(metadata_path, POINTCLOUD_ROOT)
		keep_idx = [i for i, e in enumerate(all_entries) if e.get("file_path") is not None and Path(e["file_path"]).exists()]
		entries = [all_entries[i] for i in keep_idx]
		matrix_full = load_distance_matrix(matrix_path)
		matrix = matrix_full[np.ix_(keep_idx, keep_idx)] if len(keep_idx) != matrix_full.shape[0] else matrix_full
		labels = np.asarray([e.get("category") for e in entries], dtype=object)
		id_to_index = {str(e["model_id"]): i for i, e in enumerate(entries)}
		id_to_category = {str(e["model_id"]): e.get("category") for e in entries}
		return {
			"eval_model": eval_model,
			"entries": entries,
			"matrix": matrix,
			"labels": labels,
			"id_to_index": id_to_index,
			"id_to_category": id_to_category,
		}

	def query_p_at_10(source: dict, query_idx: int, target_category: str) -> float:
		row = source["matrix"][query_idx]
		order = np.argsort(row)
		order = order[order != query_idx]
		top = order[:10]
		if len(top) == 0:
			return 0.0
		return float(np.mean(source["labels"][top] == target_category))

	pointnext_source = load_setrandom_source(
		eval_model="PointNeXt",
		matrix_path=FINAL_ROOT / "pointnext" / "SetRandom_PointNeXt_Cosine_matrix.pt",
		metadata_path=FINAL_ROOT / "pointnext" / "SetRandom_metadata.json",
	)
	hausdorff_source = load_setrandom_source(
		eval_model="Hausdorff",
		matrix_path=BASELINE_47_ROOT / "SetRandom_Hausdorff_matrix.pt",
		metadata_path=BASELINE_47_ROOT / "SetRandom_metadata.json",
	)

	shared_ids = set(pointnext_source["id_to_index"].keys()) & set(hausdorff_source["id_to_index"].keys())
	optimal_query_id_by_category: Dict[str, str] = {}

	for category in CATEGORY_ORDER:
		candidates = [
			model_id
			for model_id in shared_ids
			if pointnext_source["id_to_category"].get(model_id) == category
			and hausdorff_source["id_to_category"].get(model_id) == category
		]
		if not candidates:
			continue

		best_model_id: Optional[str] = None
		best_delta = -1e9
		for model_id in candidates:
			q_idx_pointnext = pointnext_source["id_to_index"][model_id]
			q_idx_hausdorff = hausdorff_source["id_to_index"][model_id]
			p10_pointnext = query_p_at_10(pointnext_source, q_idx_pointnext, category)
			p10_hausdorff = query_p_at_10(hausdorff_source, q_idx_hausdorff, category)
			delta = p10_pointnext - p10_hausdorff
			if delta > best_delta:
				best_delta = delta
				best_model_id = model_id

		if best_model_id is not None:
			optimal_query_id_by_category[category] = best_model_id

	random_query_id_by_category: Dict[str, str] = {}
	for category in CATEGORY_ORDER:
		candidates = [
			model_id
			for model_id in shared_ids
			if pointnext_source["id_to_category"].get(model_id) == category
			and hausdorff_source["id_to_category"].get(model_id) == category
		]
		if candidates:
			random_query_id_by_category[category] = random.choice(candidates)

	outputs: List[Path] = []
	for source in [pointnext_source, hausdorff_source]:
		eval_model = source["eval_model"]
		if eval_model == "PointNeXt":
			intelligent_out = PLOTS_DIR / "07_top10_grid_setrandom_pointnext.pdf"
			random_out = PLOTS_DIR / "10_top10_grid_setrandom_pointnext_random.pdf"
		elif eval_model == "Hausdorff":
			intelligent_out = PLOTS_DIR / "08_top10_grid_setrandom_hausdorff.pdf"
			random_out = PLOTS_DIR / "11_top10_grid_setrandom_hausdorff_random.pdf"
		else:
			intelligent_out = PLOTS_DIR / f"top10_grid_SetRandom_{eval_model}.pdf"
			random_out = PLOTS_DIR / f"top10_grid_SetRandom_{eval_model}_random.pdf"

		outputs.append(
			render_setrandom_grid(
				source=source,
				query_id_by_category=optimal_query_id_by_category,
				title="SetRandom Top-10 Retrieval Grid | Model: {eval_model}",
				out_path=intelligent_out,
			)
		)
		outputs.append(
			render_setrandom_grid(
				source=source,
				query_id_by_category=random_query_id_by_category,
				title="SetRandom Top-10 Retrieval Grid (Random Queries) | Model: {eval_model}",
				out_path=random_out,
			)
		)

	return outputs


def run_medoid_comparison_grid() -> Path:
	root = infer_shapenet_layout(POINTCLOUD_ROOT, list(SYNSET_TO_CATEGORY.keys()))
	fig = plt.figure(figsize=(6, 20))
	n_rows = len(CATEGORY_ORDER)

	category_to_synset = {v: k for k, v in SYNSET_TO_CATEGORY.items()}

	for row_idx, category in enumerate(CATEGORY_ORDER):
		synset_id = category_to_synset[category]

		geom_json = MEDOID_32_ROOT / synset_id / "medoid_info.json"
		sem_json = MEDOID_36_ROOT / synset_id / "cos_medoid_info.json"
		geom_info = load_json(geom_json)
		sem_info = load_json(sem_json)

		geom_cloud = np.load(root / synset_id / f"{geom_info['medoid_id']}.npy")
		sem_cloud = np.load(root / synset_id / f"{sem_info['medoid_id']}.npy")
		geom_points = prepare_plot_points(geom_cloud)
		sem_points = prepare_plot_points(sem_cloud)

		ax_left = fig.add_subplot(n_rows, 2, row_idx * 2 + 1, projection="3d")
		ax_left.scatter(
			geom_points[:, 0],
			geom_points[:, 1],
			geom_points[:, 2],
			s=4,
			c="#ff7f0e",
			edgecolors="none",
			depthshade=True,
			alpha=0.7,
		)
		apply_equal_3d_axes(ax_left, geom_points)
		ax_left.view_init(elev=15, azim=-45)
		ax_left.set_axis_off()
		ax_left.text2D(
			-0.1,
			0.5,
			category,
			transform=ax_left.transAxes,
			fontsize=28,
			va="center",
			ha="right",
			rotation=90,
		)

		ax_right = fig.add_subplot(n_rows, 2, row_idx * 2 + 2, projection="3d")
		ax_right.scatter(
			sem_points[:, 0],
			sem_points[:, 1],
			sem_points[:, 2],
			s=4,
			c="#9467bd",
			edgecolors="none",
			depthshade=True,
			alpha=0.7,
		)
		apply_equal_3d_axes(ax_right, sem_points)
		ax_right.view_init(elev=15, azim=-45)
		ax_right.set_axis_off()

	fig.subplots_adjust(wspace=-0.25, hspace=-0.15, left=0.08, right=0.995, top=0.99, bottom=0.01)
	out_path = PLOTS_DIR / "09_medoid_comparison_grid_10x2.pdf"
	fig.savefig(out_path, dpi=300, bbox_inches="tight")
	plt.close(fig)
	return out_path


def run_qualitative_plot(
	model_key: str,
	dataset: str,
	target_category: str,
	query_id: Optional[str],
) -> Path:
	if model_key not in ML_MODELS:
		raise ValueError(f"model_key must be one of: {list(ML_MODELS.keys())}")
	model_name = ML_MODELS[model_key]

	# Use file name mapping to load the correct matrix file
	file_model_name = ML_MODELS_FILE_NAMES[model_name]
	matrix_path = FINAL_ROOT / model_key / ML_MATRIX_BY_SET[dataset].format(model=file_model_name)
	metadata_path = FINAL_ROOT / model_key / f"{dataset}_metadata.json"

	entries = entries_from_metadata(metadata_path, POINTCLOUD_ROOT)
	entries = [e for e in entries if e.get("file_path") is not None and Path(e["file_path"]).exists()]
	matrix = load_distance_matrix(matrix_path)

	# Keep matrix aligned with filtered entries.
	if len(entries) != matrix.shape[0]:
		meta_entries_all = entries_from_metadata(metadata_path, POINTCLOUD_ROOT)
		keep_idx = [i for i, e in enumerate(meta_entries_all) if e.get("file_path") is not None and Path(e["file_path"]).exists()]
		matrix = matrix[np.ix_(keep_idx, keep_idx)]

	chosen_query_id = resolve_query_id(entries, target_category, query_id)
	out_path = PLOTS_DIR / f"07_qualitative_top10_retrieval_{model_key}_{dataset}_{chosen_query_id}.pdf"
	plot_top10_retrieval_grid(
		query_id=chosen_query_id,
		target_category=target_category,
		distance_matrix=matrix,
		entries=entries,
		save_path=out_path,
		n_retrievals=10,
	)
	return out_path


def main() -> None:
	parser = argparse.ArgumentParser(description="Generate final retrieval visualizations")
	parser.add_argument("--query-id", type=str, default=None, help="Optional query model ID for qualitative plot")
	parser.add_argument("--target-category", type=str, default="Lamp", help="Target category for qualitative coloring")
	parser.add_argument(
		"--qual-model",
		type=str,
		default="pointnext",
		choices=list(ML_MODELS.keys()),
		help="ML model used for qualitative retrieval grid",
	)
	parser.add_argument(
		"--qual-dataset",
		type=str,
		default="SetSemantic",
		choices=SET_ORDER,
		help="Dataset split used for qualitative retrieval grid",
	)
	args = parser.parse_args()

	apply_thesis_style()
	PLOTS_DIR.mkdir(parents=True, exist_ok=True)

	ml_df = build_ml_overall_df()
	baseline_df = build_baseline_overall_df()

	plot_grouped_bars(
		ml_df,
		methods=ML_MODELS_ORDERED,
		save_path=PLOTS_DIR / "01_ml_metrics_bar_chart.pdf",
		title_prefix="ML Models: mAP and Precision@k Across Datasets",
		metric_columns=BAR_COLUMNS,
		fixed_ylim=(0.5, 1.0),
		method_colors={
			"PointNet++": "#56B4E9",
			"DGCNN": "#009E73",
			"PointNeXt": "#0072B2",
		},
	)

	all_df = pd.concat([ml_df, baseline_df], ignore_index=True)
	all_methods = ML_MODELS_ORDERED + BASELINE_METRICS_ORDERED
	# Custom palette (desaturated) with clear grouping: ML (cool) vs geometric (red -> yellow).
	ml_colors = [_desaturate(c) for c in ["#56B4E9", "#009E73", "#0072B2"]]
	geo_colors = [_desaturate(c) for c in ["#B33939", "#D55E00", "#E69F00", "#F0E442"]]
	method_colors = {
		**{name: ml_colors[i] for i, name in enumerate(ML_MODELS_ORDERED)},
		**{name: geo_colors[i] for i, name in enumerate(BASELINE_METRICS_ORDERED)},
	}
	plot_grouped_bars(
		baseline_df,
		methods=BASELINE_METRICS_ORDERED,
		save_path=PLOTS_DIR / "02_geometric_metrics_bar_chart.pdf",
		title_prefix="Geometric Metrics: mAP and Precision@k Across Datasets",
		metric_columns=BAR_COLUMNS,
		method_colors={name: geo_colors[i] for i, name in enumerate(BASELINE_METRICS_ORDERED)},
	)

	plot_grouped_bars(
		all_df,
		methods=all_methods,
		save_path=PLOTS_DIR / "03_all_metrics_bar_chart.pdf",
		title_prefix="All Methods: mAP and Precision@k Across Datasets",
		metric_columns=BAR_COLUMNS,
		fixed_ylim=(0.5, 1.0),
		method_colors=method_colors,
	)

	setsemantic_df = build_setsemantic_precision_df(ml_df, baseline_df)
	plot_precision_decay_setsemantic(
		setsemantic_df,
		save_path=PLOTS_DIR / "04_precision_decay_setsemantic.pdf",
	)

	heatmap_df = build_setsemantic_heatmap_df()
	plot_heatmap(
		heatmap_df,
		save_path=PLOTS_DIR / "05_per_category_map_heatmap_setsemantic.pdf",
	)

	setgeometric_heatmap_df = build_set_category_heatmap_df("SetGeometric")
	plot_heatmap(
		setgeometric_heatmap_df,
		save_path=PLOTS_DIR / "05_per_category_map_heatmap_setgeometric.pdf",
	)

	setrandom_heatmap_df = build_set_category_heatmap_df("SetRandom")
	plot_heatmap(
		setrandom_heatmap_df,
		save_path=PLOTS_DIR / "05_per_category_map_heatmap_setrandom.pdf",
	)

	overall_heatmap_df = build_overall_map_heatmap_df(ml_df, baseline_df)
	plot_overall_map_heatmap(
		overall_heatmap_df,
		save_path=PLOTS_DIR / "06_overall_map_heatmap_all_datasets.pdf",
	)

	large_grid_paths = run_large_setrandom_retrieval_grids()
	medoid_grid_path = run_medoid_comparison_grid()

	print("Saved plots to:")
	print(f"  - {PLOTS_DIR / '01_ml_metrics_bar_chart.pdf'}")
	print(f"  - {PLOTS_DIR / '02_geometric_metrics_bar_chart.pdf'}")
	print(f"  - {PLOTS_DIR / '03_all_metrics_bar_chart.pdf'}")
	print(f"  - {PLOTS_DIR / '04_precision_decay_setsemantic.pdf'}")
	print(f"  - {PLOTS_DIR / '05_per_category_map_heatmap_setsemantic.pdf'}")
	print(f"  - {PLOTS_DIR / '05_per_category_map_heatmap_setgeometric.pdf'}")
	print(f"  - {PLOTS_DIR / '05_per_category_map_heatmap_setrandom.pdf'}")
	print(f"  - {PLOTS_DIR / '06_overall_map_heatmap_all_datasets.pdf'}")
	for path in large_grid_paths:
		print(f"  - {path}")
	print(f"  - {medoid_grid_path}")


if __name__ == "__main__":
	main()
