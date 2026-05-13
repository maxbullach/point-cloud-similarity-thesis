# This file was written by Max Bullach with assistance from GitHub Copilot.

import argparse
import json
import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# Fix Qt conflict between cv2 and matplotlib
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = ""
os.environ["QT_QPA_PLATFORM"] = "xcb"

import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from sklearn.manifold import TSNE
import tkinter as tk
from tkinter import ttk


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class DistanceRegistry:
    """Discovers all available distance methods, datasets, and metric types from the filesystem."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir
        self.catalog = self._scan_methods()

    def _scan_methods(self) -> Dict[str, Dict[str, List[str]]]:
        """
        Build catalog: {method: {dataset: [metric_types]}}
        """
        catalog: Dict[str, Dict[str, List[str]]] = {}
        method_dirs = [d for d in self.base_dir.iterdir() if d.is_dir() and d.name != "plots"]

        for method_dir in sorted(method_dirs):
            method = method_dir.name
            datasets: Dict[str, List[str]] = {}

            # Find all matrix files and parse them
            matrix_files = list(method_dir.glob("*_matrix.pt"))
            if not matrix_files:
                continue

            for matrix_file in matrix_files:
                # Parse filename: {Dataset}_{MetricType}_matrix.pt (geometric)
                #            or {Dataset}_{Method}_{MetricType}_matrix.pt (others)
                parts = matrix_file.stem.replace("_matrix", "").split("_")

                if method == "geometric":
                    # Format: SetRandom_APML
                    if len(parts) >= 2:
                        dataset = "_".join(parts[:-1])  # e.g., SetRandom
                        metric_type = parts[-1]  # e.g., APML
                else:
                    # Format: SetRandom_PointNeXt_L2 -> extract SetRandom and L2
                    if len(parts) >= 3:
                        dataset = parts[0]  # e.g., SetRandom
                        metric_type = parts[-1]  # e.g., L2 or Cosine
                    else:
                        continue

                if dataset not in datasets:
                    datasets[dataset] = []
                if metric_type not in datasets[dataset]:
                    datasets[dataset].append(metric_type)

            if datasets:
                catalog[method] = {ds: sorted(metrics) for ds, metrics in datasets.items()}

        return catalog

    def get_methods(self) -> List[str]:
        return sorted(self.catalog.keys())

    def get_datasets(self, method: str) -> List[str]:
        if method not in self.catalog:
            raise ValueError(f"Unknown distance method: {method}")
        return sorted(self.catalog[method].keys())

    def get_metric_types(self, method: str, dataset: str) -> List[str]:
        if method not in self.catalog:
            raise ValueError(f"Unknown distance method: {method}")
        if dataset not in self.catalog[method]:
            raise ValueError(f"Unknown dataset: {dataset} for method {method}")
        return sorted(self.catalog[method][dataset])

    def validate(self, method: str, dataset: str, metric_type: str) -> bool:
        try:
            return metric_type in self.get_metric_types(method, dataset)
        except ValueError:
            return False


def _load_distance_matrix(
    method_dir: Path, method: str, dataset: str, metric_type: str
) -> np.ndarray:
    """Load distance matrix for given method, dataset, and metric type."""
    if method == "geometric":
        # Format: {Dataset}_{MetricType}_matrix.pt
        matrix_path = method_dir / f"{dataset}_{metric_type}_matrix.pt"
    else:
        # Format: {Dataset}_{Method}_{MetricType}_matrix.pt
        method_name = method.capitalize() if method != "dgcnn" else "DGCNN"
        if method == "pointnet2":
            method_name = "PointNet2"
        elif method == "pointnext":
            method_name = "PointNeXt"
        matrix_path = method_dir / f"{dataset}_{method_name}_{metric_type}_matrix.pt"

    if not matrix_path.exists():
        raise FileNotFoundError(f"Distance matrix not found: {matrix_path}")

    matrix = torch.load(matrix_path, map_location="cpu")
    if not isinstance(matrix, torch.Tensor):
        raise TypeError(f"Expected tensor in {matrix_path}, got {type(matrix)}")
    matrix_np = matrix.detach().cpu().numpy().astype(np.float32)
    if matrix_np.ndim != 2 or matrix_np.shape[0] != matrix_np.shape[1]:
        raise ValueError(
            f"Distance matrix must be square, got shape {matrix_np.shape} in {matrix_path}"
        )
    return matrix_np


def _extract_entries_from_metadata(metadata: dict, metadata_path: Path) -> List[dict]:
    model_entries = metadata.get("model_entries")
    if isinstance(model_entries, list) and model_entries:
        return model_entries

    eval_json = metadata.get("eval_json")
    if isinstance(eval_json, str) and eval_json:
        eval_path = Path(eval_json)
        if not eval_path.is_absolute():
            eval_path = (metadata_path.parent / eval_path).resolve()
        if eval_path.exists():
            eval_data = _load_json(eval_path)
            eval_entries = eval_data.get("model_entries")
            if isinstance(eval_entries, list) and eval_entries:
                return eval_entries

    resolved_entries = metadata.get("resolved_entries")
    if isinstance(resolved_entries, list) and resolved_entries:
        return resolved_entries

    raise ValueError(
        "Metadata does not contain usable entries. Expected 'model_entries' "
        "or fallback 'resolved_entries'."
    )


def _align_entries_to_matrix(metadata: dict, raw_entries: Sequence[dict], n_models: int) -> List[dict]:
    entries = list(raw_entries)
    if len(entries) == n_models:
        return entries

    resolved_entries = metadata.get("resolved_entries")
    if isinstance(resolved_entries, list) and len(resolved_entries) == n_models:
        return list(resolved_entries)

    missing_ids = metadata.get("missing_model_ids")
    if isinstance(missing_ids, list) and len(entries) - len(missing_ids) == n_models:
        missing_set = set(missing_ids)
        filtered = [entry for entry in entries if entry.get("model_id") not in missing_set]
        if len(filtered) == n_models:
            return filtered

    if len(entries) > n_models:
        return entries[:n_models]

    raise ValueError(
        f"Could not align metadata entries ({len(entries)}) to matrix size ({n_models})."
    )


def project_distances_tsne(distance_matrix: np.ndarray) -> np.ndarray:
    tsne = TSNE(
        n_components=2,
        metric="precomputed",
        perplexity=30,
        random_state=42,
        init="random",
    )
    coords = tsne.fit_transform(distance_matrix)
    coords = (coords - coords.min(axis=0)) / (coords.max(axis=0) - coords.min(axis=0) + 1e-8)
    return coords


def _resolve_point_cloud_path(entry: dict, points_root: Path) -> Path:
    model_id = str(entry.get("model_id", "")).strip()
    category = str(entry.get("category", "")).strip()
    synset_id = str(entry.get("synset_id", "")).strip()
    file_path = entry.get("file_path")

    candidates: List[Path] = []
    if synset_id:
        candidates.append(points_root / synset_id / f"{model_id}.npy")
    if category:
        candidates.append(points_root / category / f"{model_id}.npy")
    if isinstance(file_path, str) and file_path:
        candidates.append(Path(file_path))

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Could not find point cloud for model_id={model_id}. Checked: "
        + ", ".join(str(c) for c in candidates)
    )


def _sanitize_filename_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "unknown"


def _detail_default_filename(
    category: str,
    category_id: str,
    model_id: str,
    method: str,
    dataset: str,
    metric_type: str,
) -> str:
    return (
        "detail__id-{id}__cat-{cat}__catid-{catid}__method-{method}"
        "__set-{dataset}__metric-{metric}.png"
    ).format(
        id=_sanitize_filename_part(model_id),
        cat=_sanitize_filename_part(category),
        catid=_sanitize_filename_part(category_id),
        method=_sanitize_filename_part(method),
        dataset=_sanitize_filename_part(dataset),
        metric=_sanitize_filename_part(metric_type),
    ).replace('.png', '.pdf')


def create_detail_plot(
    idx: int, entries: Sequence[dict], points_root: Path, method: str, dataset: str, metric_type: str
) -> plt.Figure:
    entry = entries[idx]
    category = str(entry.get("category", "Unknown"))
    category_id = str(entry.get("synset_id", "Unknown"))
    model_id = str(entry.get("model_id", "Unknown"))

    point_path = _resolve_point_cloud_path(entry, points_root)
    points = np.load(point_path)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Invalid point cloud shape {points.shape} in {point_path}")

    points_xyz = points[:, :3]
    points_xyz = points_xyz[:, [0, 2, 1]]

    # Enforce equal scale across X/Y/Z so objects are not visually squashed.
    mins = points_xyz.min(axis=0)
    maxs = points_xyz.max(axis=0)
    center = (mins + maxs) / 2.0
    half_range = float(np.max(maxs - mins) / 2.0)
    if half_range <= 0:
        half_range = 1e-6

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        points_xyz[:, 0],
        points_xyz[:, 1],
        points_xyz[:, 2],
        s=2,
        depthshade=True,
        alpha=0.8,
        edgecolors="none",
    )
    ax.view_init(elev=15, azim=-45)
    ax.set_xlim(center[0] - half_range, center[0] + half_range)
    ax.set_ylim(center[1] - half_range, center[1] + half_range)
    ax.set_zlim(center[2] - half_range, center[2] + half_range)
    ax.set_box_aspect((1, 1, 1))
    ax.grid(False)
    ax.set_axis_off()
    title = f"Category: {category} | ID: {model_id}\nDistance: {method}/{dataset}/{metric_type}"
    fig.suptitle(title, fontsize=12, fontweight="bold")

    # Make the toolbar Save action propose a stable, informative default filename.
    default_name = _detail_default_filename(
        category,
        category_id,
        model_id,
        method,
        dataset,
        metric_type,
    )
    fig.set_label(default_name)
    fig.canvas.get_default_filename = lambda: default_name

    fig.tight_layout()
    return fig



class DistanceExplorer:
    """Explorer for a single distance method visualization on a given matplotlib axis."""

    def __init__(
        self,
        ax: plt.Axes,
        coords: np.ndarray,
        entries: Sequence[dict],
        categories: Sequence[str],
        points_root: Path,
        method: str,
        dataset: str,
        metric_type: str,
        on_point_selected: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.ax = ax
        self.coords = coords
        self.entries = list(entries)
        self.categories = list(categories)
        self.points_root = points_root
        self.method = method
        self.dataset = dataset
        self.metric_type = metric_type
        self.on_point_selected = on_point_selected
        self.detail_fig: Optional[plt.Figure] = None
        self._click_cid: Optional[int] = None
        self._highlight_artist = None
        self._model_id_to_idx: Dict[str, int] = {}

        for idx, entry in enumerate(self.entries):
            model_id = str(entry.get("model_id", "")).strip()
            if model_id and model_id not in self._model_id_to_idx:
                self._model_id_to_idx[model_id] = idx

        self._setup_plot()
        self._click_cid = self.ax.figure.canvas.mpl_connect(
            "button_press_event",
            lambda event: self._on_click(event),
        )

    def _setup_plot(self) -> None:
        unique_categories = sorted(set(self.categories))
        cmap = plt.colormaps.get_cmap("tab20")
        n_colors = max(1, len(unique_categories))
        color_map: Dict[str, Tuple[float, float, float, float]] = {
            cat: cmap(i / n_colors) for i, cat in enumerate(unique_categories)
        }
        colors = [color_map[cat] for cat in self.categories]

        self.scatter = self.ax.scatter(
            self.coords[:, 0],
            self.coords[:, 1],
            c=colors,
            s=45,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.4,
            marker="o",
        )

        self.ax.set_xlabel("t-SNE component 1")
        self.ax.set_ylabel("t-SNE component 2")
        title = f"{self.method.upper()} / {self.dataset} / {self.metric_type}"
        self.ax.set_title(title, fontsize=11)
        self.ax.grid(True, alpha=0.3)

        legend_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor=color_map[cat],
                markeredgecolor="white",
                markersize=8,
                label=cat,
            )
            for cat in unique_categories
        ]
        self.ax.legend(handles=legend_handles, title="ShapeNet category", loc="best", fontsize=8)

    def _on_click(self, event) -> None:
        # Ignore click-to-detail while toolbar tools (pan/zoom) are active.
        toolbar = getattr(self.ax.figure.canvas, "toolbar", None)
        toolbar_mode = getattr(toolbar, "mode", "") if toolbar is not None else ""
        if toolbar_mode:
            return

        if getattr(event, "button", None) != 1:
            return

        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return

        dists = np.sqrt(
            (self.coords[:, 0] - event.xdata) ** 2 + (self.coords[:, 1] - event.ydata) ** 2
        )
        idx = int(np.argmin(dists))

        if self.detail_fig is not None:
            plt.close(self.detail_fig)

        self.detail_fig = create_detail_plot(
            idx, self.entries, self.points_root, self.method, self.dataset, self.metric_type
        )
        self.detail_fig.show()

        if self.on_point_selected is not None:
            model_id = str(self.entries[idx].get("model_id", "")).strip()
            if model_id:
                self.on_point_selected(model_id)

    def highlight_model(self, model_id: Optional[str]) -> None:
        if self._highlight_artist is not None:
            self._highlight_artist.remove()
            self._highlight_artist = None

        if not model_id:
            self.ax.figure.canvas.draw_idle()
            return

        idx = self._model_id_to_idx.get(model_id)
        if idx is None:
            self.ax.figure.canvas.draw_idle()
            return

        self._highlight_artist = self.ax.scatter(
            [self.coords[idx, 0]],
            [self.coords[idx, 1]],
            s=280,
            facecolors="none",
            edgecolors="black",
            linewidths=2.2,
            marker="o",
            zorder=20,
        )
        self.ax.figure.canvas.draw_idle()

    def dispose(self) -> None:
        if self._click_cid is not None:
            self.ax.figure.canvas.mpl_disconnect(self._click_cid)
            self._click_cid = None


class DualDistanceExplorer:
    """Side-by-side explorer for comparing two distance methods."""

    def __init__(
        self,
        method1: str,
        dataset1: str,
        metric_type1: str,
        method2: str,
        dataset2: str,
        metric_type2: str,
        registry: DistanceRegistry,
        eval_dir: Path,
        points_root: Path,
    ) -> None:
        self.left = {"method": method1, "dataset": dataset1, "metric": metric_type1}
        self.right = {"method": method2, "dataset": dataset2, "metric": metric_type2}
        self.registry = registry
        self.eval_dir = eval_dir
        self.points_root = points_root

        self.fig, (self.ax1, self.ax2) = plt.subplots(1, 2, figsize=(20, 9))
        self.explorer1: Optional[DistanceExplorer] = None
        self.explorer2: Optional[DistanceExplorer] = None
        self._control_window: Optional[tk.Toplevel] = None
        self._vars: Dict[str, Dict[str, tk.StringVar]] = {}
        self._boxes: Dict[str, Dict[str, ttk.Combobox]] = {}
        self._view_mode_var: Optional[tk.StringVar] = None
        self._selected_model_id: Optional[str] = None

        self._left_rect_compare = [0.06, 0.14, 0.41, 0.79]
        self._right_rect_compare = [0.55, 0.14, 0.41, 0.79]
        self._left_rect_single = [0.08, 0.14, 0.88, 0.79]

        self._render_side("left")
        self._render_side("right")
        self._apply_view_mode("Compare")
        self._update_main_default_filename()
        self._build_controls()

    def _state(self, side: str) -> Dict[str, str]:
        return self.left if side == "left" else self.right

    def _axis(self, side: str) -> plt.Axes:
        return self.ax1 if side == "left" else self.ax2

    def _explorer(self, side: str) -> Optional[DistanceExplorer]:
        return self.explorer1 if side == "left" else self.explorer2

    def _set_explorer(self, side: str, explorer: DistanceExplorer) -> None:
        if side == "left":
            self.explorer1 = explorer
        else:
            self.explorer2 = explorer

    def _render_side(self, side: str) -> None:
        state = self._state(side)
        ax = self._axis(side)
        existing = self._explorer(side)
        if existing is not None:
            existing.dispose()

        method = state["method"]
        dataset = state["dataset"]
        metric_type = state["metric"]

        method_dir = self.eval_dir / method
        distance_matrix = _load_distance_matrix(method_dir, method, dataset, metric_type)
        metadata_path = method_dir / f"{dataset}_metadata.json"
        metadata = _load_json(metadata_path)
        raw_entries = _extract_entries_from_metadata(metadata, metadata_path)
        entries = _align_entries_to_matrix(metadata, raw_entries, distance_matrix.shape[0])
        categories = [str(entry.get("category", "Unknown")) for entry in entries]
        coords = project_distances_tsne(distance_matrix)

        ax.clear()
        explorer = DistanceExplorer(
            ax,
            coords,
            entries,
            categories,
            self.points_root,
            method,
            dataset,
            metric_type,
            on_point_selected=lambda model_id, s=side: self._on_point_selected(s, model_id),
        )
        self._set_explorer(side, explorer)
        self._sync_highlight()

    def _sync_highlight(self) -> None:
        if self.explorer1 is not None:
            self.explorer1.highlight_model(self._selected_model_id)
        if self.explorer2 is not None:
            self.explorer2.highlight_model(self._selected_model_id)

    def _clear_selection(self) -> None:
        self._selected_model_id = None
        self._sync_highlight()
        self.fig.canvas.draw_idle()

    def _on_point_selected(self, side: str, model_id: str) -> None:
        _ = side
        self._selected_model_id = model_id
        self._sync_highlight()

    def _main_default_filename(self) -> str:
        mode = "Compare"
        if self._view_mode_var is not None:
            mode = self._view_mode_var.get() or "Compare"

        left = self.left
        right = self.right
        if mode == "Single":
            return (
                "explorer__mode-Single__left-{lm}_{ls}_{lmt}.pdf".format(
                    lm=_sanitize_filename_part(left["method"]),
                    ls=_sanitize_filename_part(left["dataset"]),
                    lmt=_sanitize_filename_part(left["metric"]),
                )
            )

        return (
            "explorer__mode-{mode}__left-{lm}_{ls}_{lmt}__right-{rm}_{rs}_{rmt}.pdf".format(
                mode=_sanitize_filename_part(mode),
                lm=_sanitize_filename_part(left["method"]),
                ls=_sanitize_filename_part(left["dataset"]),
                lmt=_sanitize_filename_part(left["metric"]),
                rm=_sanitize_filename_part(right["method"]),
                rs=_sanitize_filename_part(right["dataset"]),
                rmt=_sanitize_filename_part(right["metric"]),
            )
        )

    def _update_main_default_filename(self) -> None:
        default_name = self._main_default_filename()
        self.fig.set_label(default_name)
        self.fig.canvas.get_default_filename = lambda: default_name

    def _apply_view_mode(self, mode: str) -> None:
        if mode == "Single":
            self.ax1.set_position(self._left_rect_single)
            self.ax2.set_visible(False)
            if "right" in self._boxes:
                for box in self._boxes["right"].values():
                    box.configure(state="disabled")
        else:
            self.ax1.set_position(self._left_rect_compare)
            self.ax2.set_position(self._right_rect_compare)
            self.ax2.set_visible(True)
            if "right" in self._boxes:
                for box in self._boxes["right"].values():
                    box.configure(state="readonly")

        self._update_main_default_filename()
        self.fig.canvas.draw_idle()

    def _on_view_mode_change(self, _event=None) -> None:
        if self._view_mode_var is None:
            return
        self._apply_view_mode(self._view_mode_var.get())

    def _build_controls(self) -> None:
        manager = getattr(self.fig.canvas, "manager", None)
        parent_window = getattr(manager, "window", None)

        if isinstance(parent_window, (tk.Tk, tk.Toplevel)):
            self._control_window = tk.Toplevel(parent_window)
        else:
            self._control_window = tk.Tk()

        self._control_window.title("Distance Explorer Controls")
        self._control_window.geometry("760x240")
        self._control_window.resizable(False, False)

        top_bar = ttk.Frame(self._control_window)
        top_bar.grid(row=0, column=0, columnspan=2, padx=10, pady=(10, 4), sticky="ew")
        ttk.Label(top_bar, text="View mode").grid(row=0, column=0, sticky="w")
        self._view_mode_var = tk.StringVar(value="Compare")
        view_box = ttk.Combobox(
            top_bar,
            textvariable=self._view_mode_var,
            values=["Compare", "Single"],
            state="readonly",
            width=14,
        )
        view_box.grid(row=0, column=1, sticky="w", padx=(8, 0))
        view_box.bind("<<ComboboxSelected>>", self._on_view_mode_change)

        clear_button = ttk.Button(top_bar, text="Deselect point", command=self._clear_selection)
        clear_button.grid(row=0, column=2, sticky="w", padx=(16, 0))

        for col, side in enumerate(("left", "right")):
            frame = ttk.LabelFrame(
                self._control_window,
                text=f"{side.capitalize()} panel",
                padding=(10, 8),
            )
            frame.grid(row=1, column=col, padx=10, pady=10, sticky="nsew")
            self._build_side_controls(frame, side)

        self._control_window.columnconfigure(0, weight=1)
        self._control_window.columnconfigure(1, weight=1)
        self._apply_view_mode(self._view_mode_var.get())

    def _build_side_controls(self, frame: ttk.LabelFrame, side: str) -> None:
        state = self._state(side)
        methods = self.registry.get_methods()
        datasets = self.registry.get_datasets(state["method"])
        metrics = self.registry.get_metric_types(state["method"], state["dataset"])

        vars_side = {
            "method": tk.StringVar(value=state["method"]),
            "dataset": tk.StringVar(value=state["dataset"]),
            "metric": tk.StringVar(value=state["metric"]),
        }
        self._vars[side] = vars_side

        ttk.Label(frame, text="Method").grid(row=0, column=0, sticky="w", pady=4)
        ttk.Label(frame, text="Dataset").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Label(frame, text="Metric").grid(row=2, column=0, sticky="w", pady=4)

        method_box = ttk.Combobox(
            frame,
            textvariable=vars_side["method"],
            values=methods,
            state="readonly",
            width=20,
        )
        dataset_box = ttk.Combobox(
            frame,
            textvariable=vars_side["dataset"],
            values=datasets,
            state="readonly",
            width=20,
        )
        metric_box = ttk.Combobox(
            frame,
            textvariable=vars_side["metric"],
            values=metrics,
            state="readonly",
            width=20,
        )

        method_box.grid(row=0, column=1, sticky="ew", pady=4)
        dataset_box.grid(row=1, column=1, sticky="ew", pady=4)
        metric_box.grid(row=2, column=1, sticky="ew", pady=4)

        frame.columnconfigure(1, weight=1)

        boxes_side = {"method": method_box, "dataset": dataset_box, "metric": metric_box}
        self._boxes[side] = boxes_side

        method_box.bind("<<ComboboxSelected>>", lambda _e, s=side: self._on_method_change(s))
        dataset_box.bind("<<ComboboxSelected>>", lambda _e, s=side: self._on_dataset_change(s))
        metric_box.bind("<<ComboboxSelected>>", lambda _e, s=side: self._on_metric_change(s))

    def _sync_side_controls(self, side: str) -> None:
        state = self._state(side)
        datasets = self.registry.get_datasets(state["method"])
        metrics = self.registry.get_metric_types(state["method"], state["dataset"])

        self._boxes[side]["dataset"]["values"] = datasets
        self._boxes[side]["metric"]["values"] = metrics

        self._vars[side]["method"].set(state["method"])
        self._vars[side]["dataset"].set(state["dataset"])
        self._vars[side]["metric"].set(state["metric"])

    def _on_method_change(self, side: str) -> None:
        state = self._state(side)
        method = self._vars[side]["method"].get()
        if state["method"] == method:
            return
        state["method"] = method

        datasets = self.registry.get_datasets(method)
        if state["dataset"] not in datasets:
            state["dataset"] = datasets[0]

        metrics = self.registry.get_metric_types(method, state["dataset"])
        if state["metric"] not in metrics:
            state["metric"] = metrics[0]

        self._render_side(side)
        self._sync_side_controls(side)
        self._update_main_default_filename()
        self.fig.canvas.draw_idle()

    def _on_dataset_change(self, side: str) -> None:
        state = self._state(side)
        dataset = self._vars[side]["dataset"].get()
        if state["dataset"] == dataset:
            return
        state["dataset"] = dataset

        metrics = self.registry.get_metric_types(state["method"], dataset)
        if state["metric"] not in metrics:
            state["metric"] = metrics[0]

        self._render_side(side)
        self._sync_side_controls(side)
        self._update_main_default_filename()
        self.fig.canvas.draw_idle()

    def _on_metric_change(self, side: str) -> None:
        state = self._state(side)
        metric = self._vars[side]["metric"].get()
        if state["metric"] == metric:
            return
        state["metric"] = metric

        self._render_side(side)
        self._update_main_default_filename()
        self.fig.canvas.draw_idle()

    def show(self) -> None:
        plt.show()



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive t-SNE explorer for distance method comparison"
    )
    parser.add_argument(
        "--method1",
        type=str,
        default="pointnext",
        help="Distance method for left plot (default: pointnext)",
    )
    parser.add_argument(
        "--set1",
        type=str,
        default="SetRandom",
        help="Dataset for left plot (default: SetRandom)",
    )
    parser.add_argument(
        "--metric1",
        type=str,
        default="L2",
        help="Metric type for left plot (default: L2)",
    )
    parser.add_argument(
        "--method2",
        type=str,
        default="geometric",
        help="Distance method for right plot (default: geometric)",
    )
    parser.add_argument(
        "--set2",
        type=str,
        default="SetRandom",
        help="Dataset for right plot (default: SetRandom)",
    )
    parser.add_argument(
        "--metric2",
        type=str,
        default="APML",
        help="Metric type for right plot (default: APML)",
    )

    args = parser.parse_args()

    # Setup paths
    project_root = Path(__file__).resolve().parents[2]
    eval_dir = project_root / "results" / "final_retrieval_evaluation"
    points_root = project_root / "data" / "ShapeNet_4096_FPS"

    if not eval_dir.exists():
        raise FileNotFoundError(f"Evaluation directory not found: {eval_dir}")
    if not points_root.exists():
        raise FileNotFoundError(f"Point cloud directory not found: {points_root}")

    # Discover available distance methods
    registry = DistanceRegistry(eval_dir)
    available_methods = registry.get_methods()
    print(f"Available distance methods: {available_methods}")

    # Validate left plot arguments
    if args.method1 not in available_methods:
        raise ValueError(
            f"Invalid method1: {args.method1}. Available: {available_methods}"
        )
    available_sets1 = registry.get_datasets(args.method1)
    if args.set1 not in available_sets1:
        raise ValueError(
            f"Invalid set1: {args.set1} for method1 {args.method1}. Available: {available_sets1}"
        )
    available_metrics1 = registry.get_metric_types(args.method1, args.set1)
    if args.metric1 not in available_metrics1:
        raise ValueError(
            f"Invalid metric1: {args.metric1} for method1 {args.method1}/{args.set1}. "
            f"Available: {available_metrics1}"
        )

    # Validate right plot arguments
    if args.method2 not in available_methods:
        raise ValueError(
            f"Invalid method2: {args.method2}. Available: {available_methods}"
        )
    available_sets2 = registry.get_datasets(args.method2)
    if args.set2 not in available_sets2:
        raise ValueError(
            f"Invalid set2: {args.set2} for method2 {args.method2}. Available: {available_sets2}"
        )
    available_metrics2 = registry.get_metric_types(args.method2, args.set2)
    if args.metric2 not in available_metrics2:
        raise ValueError(
            f"Invalid metric2: {args.metric2} for method2 {args.method2}/{args.set2}. "
            f"Available: {available_metrics2}"
        )

    print(f"\nLoading distance matrices:")
    print(f"  Left:  {args.method1} / {args.set1} / {args.metric1}")
    print(f"  Right: {args.method2} / {args.set2} / {args.metric2}")

    # Create and display dual explorer
    explorer = DualDistanceExplorer(
        method1=args.method1,
        dataset1=args.set1,
        metric_type1=args.metric1,
        method2=args.method2,
        dataset2=args.set2,
        metric_type2=args.metric2,
        registry=registry,
        eval_dir=eval_dir,
        points_root=points_root,
    )
    explorer.show()


if __name__ == "__main__":
    main()
