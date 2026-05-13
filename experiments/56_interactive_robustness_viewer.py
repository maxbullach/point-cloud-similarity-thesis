# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 56: Interactive Robustness Viewer

A lightweight desktop viewer modeled after src/util/interactive_tsne_explorer.py.
It uses Tkinter controls and a Matplotlib 3D canvas to compare the same model
under four conditions:
  - Clean (ShapeNet_4096_FPS_with_measured_normals)
  - Jittered
  - Shifted
  - Rotated

UI:
  - Category dropdown
  - Model ID dropdown filtered by category

The selected model is shown as a 2x2 grid of interactive 3D scatter plots.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

# Use the same desktop-interactive style as the t-SNE utility.
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import numpy as np
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from tkinter import ttk


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent

EVAL_SET_PATH = PROJECT_ROOT / "data" / "evaluation_sets" / "eval_set_random.json"
DATASETS = {
    "clean": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_with_measured_normals",
    "jittered": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_jittered",
    "shifted": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_shifted",
    "rotated": PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_rotated",
}
PLOT_ORDER = [
    ("clean", "Clean"),
    ("jittered", "Jittered"),
    ("shifted", "Shifted"),
    ("rotated", "Rotated"),
]
PREFERRED_SYNSETS = ["02958343", "02691156"]  # car, airplane
POINT_SIZE = 2.8
AXIS_PADDING = 0.08


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object at {path}")
    return data


def _cloud_path(dataset_root: Path, synset_id: str, model_id: str) -> Path:
    return dataset_root / synset_id / f"{model_id}.npy"


def _load_xyz(path: Path) -> np.ndarray:
    points = np.load(path).astype(np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Unexpected point cloud shape for {path}: {points.shape}")
    return points[:, :3]


def _exists_in_all_datasets(synset_id: str, model_id: str) -> bool:
    return all(_cloud_path(root, synset_id, model_id).exists() for root in DATASETS.values())


def build_index(eval_spec: dict[str, Any]) -> tuple[dict[str, str], dict[str, list[str]]]:
    categories = eval_spec.get("categories", {})
    model_entries = eval_spec.get("model_entries", [])

    if not isinstance(categories, dict) or not categories:
        raise ValueError("Expected non-empty 'categories' in eval set JSON.")
    if not isinstance(model_entries, list) or not model_entries:
        raise ValueError("Expected non-empty 'model_entries' in eval set JSON.")

    synset_to_name = {str(synset_id): str(category_name) for synset_id, category_name in categories.items()}
    models_by_synset: dict[str, list[str]] = {synset: [] for synset in synset_to_name}

    seen: set[tuple[str, str]] = set()
    for entry in model_entries:
        synset_id = str(entry.get("synset_id", "")).strip()
        model_id = str(entry.get("model_id", "")).strip()
        if not synset_id or not model_id:
            continue
        if synset_id not in synset_to_name:
            continue
        pair = (synset_id, model_id)
        if pair in seen:
            continue
        seen.add(pair)

        if _exists_in_all_datasets(synset_id, model_id):
            models_by_synset[synset_id].append(model_id)

    for synset_id in models_by_synset:
        models_by_synset[synset_id].sort()

    synset_to_name = {
        synset_id: name for synset_id, name in synset_to_name.items() if models_by_synset.get(synset_id)
    }
    models_by_synset = {synset_id: models_by_synset[synset_id] for synset_id in synset_to_name}

    if not synset_to_name:
        raise RuntimeError("No model IDs found that exist in all four datasets.")

    return synset_to_name, models_by_synset


def choose_default_model(models_by_synset: dict[str, list[str]]) -> tuple[str, str]:
    for preferred_synset in PREFERRED_SYNSETS:
        if preferred_synset in models_by_synset and models_by_synset[preferred_synset]:
            return preferred_synset, models_by_synset[preferred_synset][0]

    first_synset = next(iter(models_by_synset))
    return first_synset, models_by_synset[first_synset][0]


def compute_shared_cubic_limits(clouds: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.concatenate(list(clouds.values()), axis=0)
    mins = stacked.min(axis=0)
    maxs = stacked.max(axis=0)

    center = (mins + maxs) / 2.0
    max_span = float(np.max(maxs - mins))
    if max_span <= 0:
        max_span = 1e-6

    half_range = 0.5 * max_span * (1.0 + 2.0 * AXIS_PADDING)
    lower = center - half_range
    upper = center + half_range
    return lower, upper


def style_3d_axes(ax: plt.Axes, title: str, lower: np.ndarray, upper: np.ndarray) -> None:
    ax.set_title(title, fontsize=12)
    ax.set_xlim(lower[0], upper[0])
    ax.set_ylim(lower[1], upper[1])
    ax.set_zlim(lower[2], upper[2])
    ax.set_box_aspect((1.0, 1.0, 1.0))
    ax.view_init(elev=18, azim=-55)
    ax.grid(True, alpha=0.18)
    ax.set_xlabel("x", fontsize=8, labelpad=-2)
    ax.set_ylabel("y", fontsize=8, labelpad=-2)
    ax.set_zlabel("z", fontsize=8, labelpad=-2)
    ax.tick_params(axis="both", which="major", labelsize=7, pad=0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.pane.set_facecolor((0.96, 0.96, 0.96, 1.0))
            axis.pane.set_edgecolor((0.75, 0.75, 0.75, 1.0))
        except Exception:
            pass


class RobustnessViewer:
    def __init__(self, synset_to_name: dict[str, str], models_by_synset: dict[str, list[str]]) -> None:
        self.synset_to_name = synset_to_name
        self.models_by_synset = models_by_synset
        self.selected_synset, self.selected_model = choose_default_model(models_by_synset)

        self.root = tk.Tk()
        self.root.title("Experiment 56: Interactive Robustness Viewer")
        self.root.geometry("1400x1000")

        self.category_var = tk.StringVar(value=self.selected_synset)
        self.model_var = tk.StringVar(value=self.selected_model)
        self._updating_controls = False

        self._build_controls()
        self._build_canvas()
        self.refresh()

    def _build_controls(self) -> None:
        controls = ttk.Frame(self.root, padding=10)
        controls.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(controls, text="Category").grid(row=0, column=0, sticky="w")
        self.category_box = ttk.Combobox(
            controls,
            textvariable=self.category_var,
            state="readonly",
            width=36,
            values=self._category_options(),
        )
        self.category_box.grid(row=0, column=1, padx=(8, 20), sticky="w")
        self.category_box.bind("<<ComboboxSelected>>", self._on_category_change)

        ttk.Label(controls, text="Model ID").grid(row=0, column=2, sticky="w")
        self.model_box = ttk.Combobox(
            controls,
            textvariable=self.model_var,
            state="readonly",
            width=48,
        )
        self.model_box.grid(row=0, column=3, padx=(8, 20), sticky="w")
        self.model_box.bind("<<ComboboxSelected>>", self._on_model_change)

        self.status_var = tk.StringVar(value="")
        ttk.Label(controls, textvariable=self.status_var).grid(row=1, column=0, columnspan=4, sticky="w", pady=(8, 0))

        controls.columnconfigure(4, weight=1)

        self._sync_model_box()

    def _build_canvas(self) -> None:
        self.figure = plt.Figure(figsize=(15, 10), dpi=100)
        self.axes = [
            self.figure.add_subplot(2, 2, 1, projection="3d"),
            self.figure.add_subplot(2, 2, 2, projection="3d"),
            self.figure.add_subplot(2, 2, 3, projection="3d"),
            self.figure.add_subplot(2, 2, 4, projection="3d"),
        ]
        self.figure.subplots_adjust(left=0.03, right=0.99, bottom=0.03, top=0.93, wspace=0.06, hspace=0.12)

        self.canvas = FigureCanvasTkAgg(self.figure, master=self.root)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, self.root)
        toolbar.update()
        self.canvas._tkcanvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def _category_options(self) -> list[str]:
        return [f"{name} ({synset})" for synset, name in sorted(self.synset_to_name.items(), key=lambda item: item[1].lower())]

    def _parse_selected_category(self, display_value: str) -> str:
        if "(" in display_value and display_value.endswith(")"):
            return display_value.rsplit("(", 1)[-1][:-1].strip()
        return display_value.strip()

    def _sync_model_box(self) -> None:
        models = self.models_by_synset.get(self.selected_synset, [])
        self.model_box["values"] = models
        if self.selected_model not in models:
            self.selected_model = models[0]
        self.model_var.set(self.selected_model)

    def _on_category_change(self, _event=None) -> None:
        if self._updating_controls:
            return
        display_value = self.category_var.get()
        synset_id = self._parse_selected_category(display_value)
        if synset_id not in self.models_by_synset:
            return
        self.selected_synset = synset_id
        self._sync_model_box()
        self.refresh()

    def _on_model_change(self, _event=None) -> None:
        if self._updating_controls:
            return
        model_id = self.model_var.get().strip()
        if not model_id:
            return
        self.selected_model = model_id
        self.refresh()

    def _load_condition_clouds(self) -> dict[str, np.ndarray]:
        clouds = {}
        for key, root in DATASETS.items():
            path = _cloud_path(root, self.selected_synset, self.selected_model)
            if not path.exists():
                raise FileNotFoundError(f"Missing point cloud: {path}")
            clouds[key] = _load_xyz(path)
        return clouds

    def refresh(self) -> None:
        try:
            clouds = self._load_condition_clouds()
        except Exception as exc:
            log.exception("Failed to load point clouds")
            self.status_var.set(f"Error: {exc}")
            return

        category_name = self.synset_to_name.get(self.selected_synset, self.selected_synset)
        self.status_var.set(
            f"Viewing {category_name} ({self.selected_synset}) | Model {self.selected_model}"
        )

        title = f"{category_name} | {self.selected_model}"
        self.figure.suptitle(title, fontsize=14, fontweight="bold", y=0.98)

        shared_lower, shared_upper = compute_shared_cubic_limits(clouds)

        for ax, (key, label) in zip(self.axes, PLOT_ORDER):
            ax.clear()
            points = clouds[key]
            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                s=POINT_SIZE,
                alpha=0.9,
                edgecolors="none",
            )
            style_3d_axes(ax, label, shared_lower, shared_upper)

        self.figure.tight_layout(rect=[0, 0, 1, 0.95])
        self.canvas.draw_idle()

    def run(self) -> None:
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive robustness viewer for point clouds.")
    return parser.parse_args()


def main() -> None:
    _ = parse_args()

    if not EVAL_SET_PATH.exists():
        raise FileNotFoundError(f"Missing eval set file: {EVAL_SET_PATH}")

    eval_spec = _load_json(EVAL_SET_PATH)
    synset_to_name, models_by_synset = build_index(eval_spec)

    app = RobustnessViewer(synset_to_name, models_by_synset)
    log.info("Starting interactive viewer")
    app.run()


if __name__ == "__main__":
    main()
