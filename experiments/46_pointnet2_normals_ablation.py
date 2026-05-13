# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 46: PointNet2 Normals Ablation on SetRandom

Evaluates retrieval performance on SetRandom with PointNet2-MSG variants using
both measured normals (Experiment 48) and estimated normals (Experiment 38) as
separate 6D input sources.

Evaluates variants:
    A) measured_normals_6d: xyz + measured normals (normal_channel=True)
    B) estimated_normals_6d: xyz + estimated normals (normal_channel=True)
    C) zeroed_normals_6d: xyz + zero normals (normal_channel=True)
    D) xyz_only_3d: xyz only (normal_channel=False)
    E) random_normals_6d: xyz + random unit normals (normal_channel=True)

For each variant:
1. Extract latent features.
2. Compute cosine distance matrix (upper-triangle computation).
3. Evaluate retrieval metrics: mAP, P@1, P@5, P@10, P@20.
4. Save matrix and metadata.

Outputs:
    - results/46/pointnet2_ablation_metrics.csv
    - results/46/pointnet2_ablation_barchart.png
"""

from __future__ import annotations

import importlib
import argparse
import json
import logging
import os
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# Ensure project root is on sys.path so `src` can be imported when the
# script is executed directly from the `experiments/` directory. Python
# sets sys.path[0] to the script's directory (experiments/), so the
# top-level `src/` package may not be discoverable without this.
import sys
SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.thesis_style import apply_thesis_style, sweep_colors, save_figure, HATCH_STYLES

# Apply global thesis style before any plotting
apply_thesis_style()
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
MEASURED_NORMALS_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_with_measured_normals"
# Correct path to the estimated normals folder (was missing "_estimated_")
ESTIMATED_NORMALS_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_with_estimated_normals"
EVAL_SET_PATH = PROJECT_ROOT / "data" / "evaluation_sets" / "eval_set_random.json"
OUTPUT_DIR = PROJECT_ROOT / "results" / "46"

POINTNET2_CODE_DIR = PROJECT_ROOT / "models" / "PointNet2"
POINTNET2_WEIGHT = POINTNET2_CODE_DIR / "best_model_pointnet2_cls_msg.pth"


# --- Configuration ---
NUM_POINTS = 4096
NUM_CHANNELS_INPUT = 6
FEATURE_BATCH_SIZE = 64
MATRIX_BATCH_SIZE = 512
K_VALUES = [1, 5, 10, 20]


@dataclass(frozen=True)
class VariantConfig:
    key: str
    name: str
    normal_channel: bool
    normals_root: Path
    source_experiment: int | None
    input_mode: str


VARIANTS = [
    VariantConfig(
        key="measured_normals_6d",
        name="Variant A: Measured Normals",
        normal_channel=True,
        normals_root=MEASURED_NORMALS_ROOT,
        source_experiment=48,
        input_mode="xyz+measured_normals",
    ),
    VariantConfig(
        key="estimated_normals_6d",
        name="Variant B: Estimated Normals",
        normal_channel=True,
        normals_root=ESTIMATED_NORMALS_ROOT,
        source_experiment=38,
        input_mode="xyz+estimated_normals",
    ),
    VariantConfig(
        key="zeroed_normals_6d",
        name="Variant C: Zeroed Normals",
        normal_channel=True,
        normals_root=MEASURED_NORMALS_ROOT,
        source_experiment=48,
        input_mode="xyz+zero_normals",
    ),
    VariantConfig(
        key="xyz_only_3d",
        name="Variant D: XYZ Only",
        normal_channel=False,
        normals_root=MEASURED_NORMALS_ROOT,
        source_experiment=48,
        input_mode="xyz_only",
    ),
    VariantConfig(
        key="random_normals_6d",
        name="Variant E: Random Normals",
        normal_channel=True,
        normals_root=MEASURED_NORMALS_ROOT,
        source_experiment=48,
        input_mode="xyz+random_unit_normals",
    ),
]


def get_effective_normals_root(normals_root: Path, categories: dict) -> Path:
    """
    Resolve the actual root that contains per-synset folders.

    Some setups store files directly under ShapeNet_4096_FPS_with_measured_normals/<synset>,
    while others add one extra nesting level:
    ShapeNet_4096_FPS_with_measured_normals/ShapeNet_4096_FPS/<synset>.
    """
    category_ids = list(categories.keys())
    if not category_ids:
        return normals_root

    direct_hit = (normals_root / category_ids[0]).is_dir()
    nested_root = normals_root / "ShapeNet_4096_FPS"
    nested_hit = (nested_root / category_ids[0]).is_dir()

    if direct_hit:
        return normals_root
    if nested_hit:
        return nested_root

    log.warning(
        "Could not verify normals root layout for category=%s. Falling back to %s",
        category_ids[0],
        normals_root,
    )
    return normals_root


def load_eval_set(eval_json_path: Path) -> dict:
    with open(eval_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_entries_strict_v2(
    categories: dict,
    model_entries: list,
    effective_normals_root: Path,
):
    cat_items = list(categories.items())
    cat_lookup = {synset_id: (cat_idx, cat_name) for cat_idx, (synset_id, cat_name) in enumerate(cat_items)}

    resolved_entries = []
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

        file_path = effective_normals_root / synset_id / f"{model_id}.npy"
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

    return resolved_entries


def _resolve_entries_legacy(
    categories: dict,
    model_ids: list,
    effective_normals_root: Path,
):
    cat_items = list(categories.items())
    resolved_entries = []
    missing_ids = []

    for model_id in model_ids:
        matches = []
        for cat_idx, (synset_id, cat_name) in enumerate(cat_items):
            candidate = effective_normals_root / synset_id / f"{model_id}.npy"
            if candidate.exists():
                matches.append((cat_idx, synset_id, cat_name, candidate))

        if len(matches) == 0:
            missing_ids.append(model_id)
            continue

        if len(matches) > 1:
            log.warning(
                "Model ID found in multiple categories, using first match: model_id=%s matches=%s",
                model_id,
                [m[1] for m in matches],
            )

        cat_idx, synset_id, cat_name, file_path = matches[0]
        resolved_entries.append(
            {
                "model_id": model_id,
                "label": cat_idx,
                "synset_id": synset_id,
                "category": cat_name,
                "file_path": str(file_path),
            }
        )

    return resolved_entries, missing_ids


def resolve_and_load_clouds(eval_spec: dict, normals_root: Path):
    """
    Resolve model entries to files and load clouds.

    Returns:
        clouds: np.ndarray (N, 4096, 6)
        labels: np.ndarray (N,)
        resolved_entries: list[dict]
        missing_ids: list[str]
        cat_names: list[str]
    """
    categories = eval_spec["categories"]
    effective_normals_root = get_effective_normals_root(normals_root, categories)
    log.info("Using normals root: %s", effective_normals_root)

    cat_items = list(categories.items())
    cat_names = [name for _, name in cat_items]

    model_entries = eval_spec.get("model_entries")
    if isinstance(model_entries, list):
        resolved_entries = _resolve_entries_strict_v2(
            categories=categories,
            model_entries=model_entries,
            effective_normals_root=effective_normals_root,
        )
        missing_ids = []
    else:
        model_ids = eval_spec.get("model_ids")
        if not isinstance(model_ids, list):
            raise ValueError("Evaluation set must contain either 'model_entries' (v2) or 'model_ids' (legacy).")
        resolved_entries, missing_ids = _resolve_entries_legacy(
            categories=categories,
            model_ids=model_ids,
            effective_normals_root=effective_normals_root,
        )
        if missing_ids:
            log.warning("Total missing model IDs: %d", len(missing_ids))

    clouds = []
    labels = []

    for entry in resolved_entries:
        arr = np.load(entry["file_path"]).astype(np.float32)

        if arr.ndim != 2 or arr.shape[1] != NUM_CHANNELS_INPUT:
            raise ValueError(
                f"Unexpected cloud shape for {entry['file_path']}: {arr.shape}. Expected (*, {NUM_CHANNELS_INPUT})"
            )

        if arr.shape[0] < NUM_POINTS:
            raise ValueError(
                f"Point count too small for {entry['file_path']}: {arr.shape[0]} < {NUM_POINTS}"
            )

        if arr.shape[0] > NUM_POINTS:
            arr = arr[:NUM_POINTS]

        clouds.append(arr)
        labels.append(entry["label"])

    if not clouds:
        empty_clouds = np.empty((0, NUM_POINTS, NUM_CHANNELS_INPUT), dtype=np.float32)
        empty_labels = np.empty((0,), dtype=np.int64)
        log.warning("No clouds could be loaded after ID resolution.")
        return empty_clouds, empty_labels, resolved_entries, missing_ids, cat_names

    clouds_np = np.stack(clouds, axis=0)
    labels_np = np.asarray(labels, dtype=np.int64)

    log.info("Loaded clouds tensor shape: %s", tuple(clouds_np.shape))
    return clouds_np, labels_np, resolved_entries, missing_ids, cat_names


def adapt_checkpoint_state_for_model(model: torch.nn.Module, checkpoint_state: dict) -> tuple[dict, list[str]]:
    """
    Adapt checkpoint keys and shape-mismatch edge cases for variant loading.

    For XYZ-only MSG (normal_channel=False), the first SA block expects 3 fewer
    input channels than normals-enabled MSG. When this pattern is detected,
    the checkpoint tensor is sliced on the input-channel axis.
    """
    model_state = model.state_dict()
    cleaned_state = OrderedDict((k.replace("module.", ""), v) for k, v in checkpoint_state.items())

    adapted_state = OrderedDict()
    notes = []

    for key, target_tensor in model_state.items():
        source_tensor = cleaned_state.get(key)
        if source_tensor is None:
            continue

        if source_tensor.shape == target_tensor.shape:
            adapted_state[key] = source_tensor
            continue

        # Handle MSG normals->xyz-only first-layer conv adaptation.
        if (
            source_tensor.ndim == 4
            and target_tensor.ndim == 4
            and source_tensor.shape[0] == target_tensor.shape[0]
            and source_tensor.shape[2:] == target_tensor.shape[2:]
            and source_tensor.shape[1] == target_tensor.shape[1] + 3
        ):
            adapted_state[key] = source_tensor[:, : target_tensor.shape[1], :, :]
            notes.append(
                f"Sliced checkpoint weight for {key}: {tuple(source_tensor.shape)} -> {tuple(target_tensor.shape)}"
            )

    return adapted_state, notes


class PointNet2VariantExtractor:
    """PointNet2-MSG feature extractor supporting normals-enabled and xyz-only variants."""

    def __init__(self, checkpoint_path: Path, normal_channel: bool):
        if str(POINTNET2_CODE_DIR) not in sys.path:
            sys.path.append(str(POINTNET2_CODE_DIR))

        module = importlib.import_module("pointnet2_cls_msg")
        get_model = module.get_model

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.normal_channel = normal_channel
        self.model = get_model(num_class=40, normal_channel=normal_channel)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"PointNet2 MSG weights not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint

        adapted_state, notes = adapt_checkpoint_state_for_model(self.model, state_dict)
        missing, unexpected = self.model.load_state_dict(adapted_state, strict=False)

        if notes:
            for note in notes:
                log.info("%s", note)
        if missing:
            log.warning("Missing keys while loading checkpoint (normal_channel=%s): %d", normal_channel, len(missing))
        if unexpected:
            log.warning("Unexpected keys while loading checkpoint (normal_channel=%s): %d", normal_channel, len(unexpected))

        self.model.to(self.device)
        self.model.eval()

        log.info(
            "PointNet2 MSG loaded on device=%s with normal_channel=%s",
            self.device,
            self.normal_channel,
        )

    def extract_features(self, clouds: np.ndarray, variant_key: str, batch_size: int = FEATURE_BATCH_SIZE) -> torch.Tensor:
        """
        Extract features for a given variant.

        Args:
            clouds: (B, 4096, 6) float32.
            variant_key: one of {original_6d, zeroed_normals_6d, xyz_only_3d, random_normals_6d}.
            batch_size: inference batch size.

        Returns:
            torch.Tensor (B, 1024) on CPU.
        """
        if clouds.ndim != 3 or clouds.shape[1] != NUM_POINTS or clouds.shape[2] != NUM_CHANNELS_INPUT:
            raise ValueError(f"Expected clouds shape (B, {NUM_POINTS}, {NUM_CHANNELS_INPUT}), got {clouds.shape}")

        features = []

        with torch.no_grad():
            for start in tqdm(
                range(0, len(clouds), batch_size),
                desc=f"Feature extraction ({variant_key})",
                leave=True,
            ):
                batch_np = clouds[start : start + batch_size].copy()

                if variant_key == "zeroed_normals_6d":
                    batch_np[:, :, 3:] = 0.0
                elif variant_key == "xyz_only_3d":
                    batch_np = batch_np[:, :, :3]

                expected_channels = 6 if self.normal_channel else 3
                if batch_np.shape[2] != expected_channels:
                    raise ValueError(
                        f"Variant/model channel mismatch for {variant_key}: got {batch_np.shape[2]}, expected {expected_channels}"
                    )

                points = torch.from_numpy(batch_np).float().to(self.device)

                if variant_key == "random_normals_6d":
                    # Sample random vectors in [-1, 1] and normalize them to unit-length normals.
                    random_normals = torch.rand_like(points[:, :, 3:]) * 2.0 - 1.0
                    norms = torch.linalg.norm(random_normals, dim=2, keepdim=True)
                    near_zero = norms.squeeze(2) < 1e-12
                    if near_zero.any():
                        random_normals[near_zero] = torch.tensor(
                            [1.0, 0.0, 0.0],
                            device=self.device,
                            dtype=points.dtype,
                        )
                        norms = torch.linalg.norm(random_normals, dim=2, keepdim=True)
                    normalized_random_vectors = random_normals / norms
                    points[:, :, 3:] = normalized_random_vectors

                batch = points.transpose(1, 2).contiguous()  # (B, C, N)

                _, feat = self.model(batch)
                features.append(feat.view(batch.shape[0], -1).cpu())

        all_features = torch.cat(features, dim=0)
        log.info("Feature extraction completed for %s. Shape=%s", variant_key, tuple(all_features.shape))
        return all_features


def compute_cosine_distance_matrix(features: torch.Tensor, batch_size: int = MATRIX_BATCH_SIZE) -> torch.Tensor:
    """
    Compute symmetric cosine distance matrix using upper triangle, then mirror.

    Args:
        features: (N, D) tensor on CPU.
        batch_size: pair batch size along j-axis.

    Returns:
        torch.Tensor (N, N) on CPU.
    """
    n = features.shape[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = F.normalize(features.to(device), p=2, dim=1)

    matrix = torch.zeros((n, n), dtype=torch.float32, device=device)

    for i in tqdm(range(n - 1), desc="Distance matrix (cosine)", leave=True):
        fi = feats[i]
        j_indices = torch.arange(i + 1, n, device=device)

        for start in range(0, len(j_indices), batch_size):
            jb = j_indices[start : start + batch_size]
            fj = feats[jb]

            d = 1.0 - torch.sum(fi.unsqueeze(0) * fj, dim=1)
            d = torch.clamp(d, min=0.0, max=2.0)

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
        row = {
            "Category": cname,
            "mAP": float(np.mean(cat_aps[ci])) if cat_aps[ci] else 0.0,
        }
        for k in K_VALUES:
            row[f"P@{k}"] = float(np.mean(cat_precisions[ci][k])) if cat_precisions[ci][k] else 0.0
        rows.append(row)

    all_aps = [ap for aps in cat_aps.values() for ap in aps]
    overall_p = {k: [] for k in K_VALUES}
    for ci in range(len(cat_names)):
        for k in K_VALUES:
            overall_p[k].extend(cat_precisions[ci][k])

    overall_row = {
        "Category": "Overall",
        "mAP": float(np.mean(all_aps)) if all_aps else 0.0,
    }
    for k in K_VALUES:
        overall_row[f"P@{k}"] = float(np.mean(overall_p[k])) if overall_p[k] else 0.0
    rows.append(overall_row)

    return rows


def save_distance_matrix(matrix: torch.Tensor, out_path: Path) -> None:
    torch.save(matrix, out_path)
    log.info("Saved distance matrix: %s", out_path)


def plot_map_barchart(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot mAP-only bar chart for the five ablation variants."""
    if "VariantKey" not in summary_df.columns:
        raise ValueError("summary_df must contain a 'VariantKey' column")
    if "mAP" not in summary_df.columns:
        raise ValueError("summary_df must contain an 'mAP' column")

    indexed = summary_df.set_index("VariantKey")

    # Backward compatibility for older CSV files from early ablation runs.
    legacy_aliases = {
        "measured_normals_6d": ["measured_normals_6d", "original_6d"],
        "estimated_normals_6d": ["estimated_normals_6d"],
        "zeroed_normals_6d": ["zeroed_normals_6d"],
        "xyz_only_3d": ["xyz_only_3d"],
        "random_normals_6d": ["random_normals_6d"],
    }

    # Explicit order requested by user.
    requested_order = [
        "estimated_normals_6d",
        "zeroed_normals_6d",
        "xyz_only_3d",
        "random_normals_6d",
        "measured_normals_6d",
    ]

    # Chart labels: letter from the LaTeX table (tab:res_ablation),
    # name from the original CSV variant descriptions.
    CHART_LABELS = {
        "estimated_normals_6d": "A: Estimated\nNormals",
        "zeroed_normals_6d":    "B: Zeroed\nNormals",
        "xyz_only_3d":          "C: XYZ Only",
        "random_normals_6d":    "D: Random\nNormals",
        "measured_normals_6d":  "E: Measured\nNormals",
        # legacy key
        "original_6d":          "E: Measured\nNormals",
    }

    def _darken(hex_color: str, factor: float = 0.9) -> str:
        rgb = matplotlib.colors.to_rgb(hex_color)
        dark_rgb = tuple(max(0.0, min(1.0, c * factor)) for c in rgb)
        return matplotlib.colors.to_hex(dark_rgb)

    used_csv_keys = set()
    plot_keys = []
    plot_labels = []

    for canonical_key in requested_order:
        candidates = legacy_aliases.get(canonical_key, [canonical_key])

        chosen = next((k for k in candidates if k in indexed.index), None)
        if chosen is None:
            continue

        used_csv_keys.add(chosen)
        plot_keys.append(chosen)
        plot_labels.append(CHART_LABELS.get(canonical_key, canonical_key))

    # Include any extra keys from CSV that are not part of the canonical list.
    for vk in summary_df["VariantKey"].tolist():
        if vk in used_csv_keys:
            continue
        used_csv_keys.add(vk)
        plot_keys.append(vk)
        plot_labels.append(CHART_LABELS.get(vk, vk))

    if not plot_keys:
        raise ValueError("No plottable variants found in summary_df")

    map_values = np.array([float(indexed.loc[vk, "mAP"]) for vk in plot_keys])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(plot_keys))
    colors = sweep_colors(len(plot_keys))
    bars = ax.bar(
        x,
        map_values,
        width=0.65,
        color=colors,
        edgecolor=[_darken(c) for c in colors],
        linewidth=0.5,
    )

    # Match Experiment 44 hatching style for print-safe differentiation.
    for i, bar in enumerate(bars):
        bar.set_hatch(HATCH_STYLES[i % len(HATCH_STYLES)])

    y_max = float(np.max(map_values))
    y_span = max(y_max, 1e-6)
    text_offset = max(0.004, 0.03 * y_span)
    # Start y-axis at 0 and keep major ticks in 0.2 steps.
    upper_data = y_max + text_offset + 0.05 * y_span
    upper = max(0.2, np.ceil(upper_data / 0.2) * 0.2)

    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + text_offset,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(plot_labels)
    # The bars show mean Average Precision across queries (mAP)
    ax.set_ylabel("mAP")
    ax.set_ylim(0.0, upper)
    ax.set_yticks(np.arange(0.0, upper + 1e-9, 0.2))
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.yaxis.grid(True, color="#EEEEEE", linewidth=0.8)

    # Save as PDF (vector) using thesis-quality helper
    save_figure(fig, str(out_path.with_suffix("")))
    plt.close(fig)
    log.info("Saved mAP bar chart: %s", out_path.with_suffix(".pdf"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 46: PointNet2 normals ablation and chart generation."
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate pointnet2_ablation_barchart.pdf from existing CSV without rerunning extraction/evaluation.",
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=OUTPUT_DIR / "pointnet2_ablation_metrics.csv",
        help="Path to metrics CSV used in --plot-only mode.",
    )
    parser.add_argument(
        "--chart-out",
        type=Path,
        default=OUTPUT_DIR / "pointnet2_ablation_barchart.pdf",
        help="Output path for the bar chart PDF.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        if not args.metrics_csv.exists():
            raise FileNotFoundError(
                f"Metrics CSV not found for --plot-only mode: {args.metrics_csv}"
            )
        summary_df = pd.read_csv(args.metrics_csv)
        required_cols = {"VariantKey", "mAP"}
        missing = required_cols - set(summary_df.columns)
        if missing:
            raise ValueError(
                f"Metrics CSV is missing required columns {sorted(missing)}: {args.metrics_csv}"
            )
        plot_map_barchart(summary_df, args.chart_out)
        log.info("Plot-only mode complete.")
        return

    if not torch.cuda.is_available():
        log.warning("CUDA not available. Script will run on CPU and may be very slow.")

    eval_spec = load_eval_set(EVAL_SET_PATH)
    set_name = eval_spec.get("set_name", "SetRandom")

    all_comparison_rows = []

    for variant in VARIANTS:
        log.info("#" * 80)
        log.info("Running %s (%s)", variant.name, variant.key)
        log.info("Source normals root: %s", variant.normals_root)
        log.info("#" * 80)

        clouds, labels, resolved_entries, missing_ids, cat_names = resolve_and_load_clouds(
            eval_spec=eval_spec,
            normals_root=variant.normals_root,
        )

        if len(clouds) == 0:
            raise RuntimeError(f"No valid clouds loaded for variant {variant.key}. Aborting ablation.")

        if len(clouds) != 1000:
            log.warning("Loaded %d models for %s on variant %s (expected 1000).", len(clouds), set_name, variant.key)

        extractor = PointNet2VariantExtractor(
            checkpoint_path=POINTNET2_WEIGHT,
            normal_channel=variant.normal_channel,
        )

        features = extractor.extract_features(
            clouds=clouds,
            variant_key=variant.key,
            batch_size=FEATURE_BATCH_SIZE,
        )

        cosine_matrix = compute_cosine_distance_matrix(features, batch_size=MATRIX_BATCH_SIZE)
        matrix_path = OUTPUT_DIR / f"{set_name}_PointNet2_{variant.key}_Cosine_matrix.pt"
        save_distance_matrix(cosine_matrix, matrix_path)

        eval_rows = evaluate_retrieval(cosine_matrix.numpy(), labels, cat_names)
        overall_row = next((r for r in eval_rows if r["Category"] == "Overall"), None)
        if overall_row is None:
            raise RuntimeError(f"Overall metrics missing for variant {variant.key}")

        comparison = {
            "Variant": variant.name,
            "VariantKey": variant.key,
            "SourceNormalsRoot": str(variant.normals_root),
            "SourceNormalsExperiment": variant.source_experiment,
            "mAP": overall_row["mAP"],
        }
        for k in K_VALUES:
            comparison[f"P@{k}"] = overall_row[f"P@{k}"]

        all_comparison_rows.append(comparison)

        metadata = {
            "experiment": 46,
            "set_name": set_name,
            "set_type": eval_spec.get("set_type", "random"),
            "variant": {
                "key": variant.key,
                "name": variant.name,
                "normal_channel": variant.normal_channel,
                "input_mode": variant.input_mode,
                "source_normals_root": str(variant.normals_root),
                "source_normals_experiment": variant.source_experiment,
            },
            "eval_json": str(EVAL_SET_PATH),
            "resolved_checkpoint": str(POINTNET2_WEIGHT),
            "num_points": NUM_POINTS,
            "num_channels_input": NUM_CHANNELS_INPUT,
            "feature_batch_size": FEATURE_BATCH_SIZE,
            "matrix_batch_size": MATRIX_BATCH_SIZE,
            "num_expected_models": len(eval_spec.get("model_entries", eval_spec.get("model_ids", []))),
            "num_loaded_models": int(len(clouds)),
            "missing_model_ids": missing_ids,
            "categories": eval_spec.get("categories", {}),
            "resolved_entries": resolved_entries,
            "distance_matrix": str(matrix_path),
            "overall_metrics": comparison,
        }
        metadata_path = OUTPUT_DIR / f"{set_name}_PointNet2_{variant.key}_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        log.info("Saved metadata JSON: %s", metadata_path)

    summary_df = pd.DataFrame(all_comparison_rows)
    variant_order = [v.key for v in VARIANTS]
    summary_df["_variant_order"] = pd.Categorical(
        summary_df["VariantKey"],
        categories=variant_order,
        ordered=True,
    )
    summary_df = summary_df.sort_values(by="_variant_order").drop(columns=["_variant_order"]).reset_index(drop=True)

    chart_path = args.chart_out
    plot_map_barchart(summary_df, chart_path)

    baseline_row = summary_df[summary_df["VariantKey"] == "measured_normals_6d"]
    if not baseline_row.empty:
        baseline_map = float(baseline_row.iloc[0]["mAP"])
        for _, row in summary_df.iterrows():
            delta = float(row["mAP"]) - baseline_map
            log.info(
                "Variant=%s mAP=%.4f delta_vs_measured=%+.4f",
                row["VariantKey"],
                row["mAP"],
                delta,
            )

    metrics_csv_path = OUTPUT_DIR / "pointnet2_ablation_metrics.csv"
    summary_df.to_csv(metrics_csv_path, index=False)
    log.info("Saved ablation metrics CSV: %s", metrics_csv_path)

    log.info("Experiment 46 complete.")


if __name__ == "__main__":
    main()
