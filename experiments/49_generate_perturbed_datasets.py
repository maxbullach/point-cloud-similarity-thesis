# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 49: Generate Precomputed Perturbed Datasets for Robustness Stress Tests

Creates three perturbed 6D datasets from measured normals source clouds, but only
for models listed in eval_set_random.json:
  - Rotation:    data/ShapeNet_4096_FPS_rotated
  - Jitter:      data/ShapeNet_4096_FPS_jittered
  - Shift:       data/ShapeNet_4096_FPS_shifted

Input clouds are expected as (4096, 6):
  channels 0-2 = XYZ
  channels 3-5 = measured normals

Transform definitions:
  - Rotation: apply the same random SO(3) matrix to XYZ and normals.
  - Jitter: add clipped Gaussian noise N(0, 0.01), clip to [-0.05, 0.05] on XYZ only.
  - Shift: add random translation sampled uniformly from [-0.1, 0.1] on XYZ only.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

SOURCE_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_with_measured_normals"
EVAL_SET_PATH = PROJECT_ROOT / "data" / "evaluation_sets" / "eval_set_random.json"

ROTATED_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_rotated"
JITTERED_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_jittered"
SHIFTED_ROOT = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS_shifted"

NUM_POINTS = 4096
NUM_CHANNELS = 6

SEED = 49
JITTER_SIGMA = 0.01
JITTER_CLIP = 0.05
SHIFT_RANGE = 0.1


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Sample a random 3x3 rotation matrix uniformly from SO(3)."""
    a = rng.normal(size=(3, 3)).astype(np.float32)
    q, _ = np.linalg.qr(a)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q.astype(np.float32)


def load_eval_entries(eval_set_path: Path) -> tuple[dict, list[dict]]:
    with open(eval_set_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    model_entries = spec.get("model_entries")
    if not isinstance(model_entries, list):
        raise ValueError("Expected strict schema v2 eval set with a 'model_entries' list")

    return spec, model_entries


def validate_cloud(arr: np.ndarray, src_path: Path) -> None:
    if arr.ndim != 2 or arr.shape != (NUM_POINTS, NUM_CHANNELS):
        raise ValueError(
            f"Unexpected shape for {src_path}: {arr.shape}; expected ({NUM_POINTS}, {NUM_CHANNELS})"
        )


def apply_rotation(cloud_6d: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    out = cloud_6d.copy()
    xyz = out[:, :3]
    normals = out[:, 3:6]
    out[:, :3] = xyz @ rotation.T
    out[:, 3:6] = normals @ rotation.T
    return out


def apply_jitter(cloud_6d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = cloud_6d.copy()
    noise = rng.normal(0.0, JITTER_SIGMA, size=out[:, :3].shape).astype(np.float32)
    noise = np.clip(noise, -JITTER_CLIP, JITTER_CLIP)
    out[:, :3] = out[:, :3] + noise
    return out


def apply_shift(cloud_6d: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = cloud_6d.copy()
    shift = rng.uniform(-SHIFT_RANGE, SHIFT_RANGE, size=(1, 3)).astype(np.float32)
    out[:, :3] = out[:, :3] + shift
    return out


def resolve_source_file(category: str, model_id: str) -> Path:
    return SOURCE_ROOT / category / f"{model_id}.npy"


def resolve_output_file(root: Path, category: str, model_id: str) -> Path:
    out_dir = root / category
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{model_id}.npy"


def main() -> None:
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(f"Source root not found: {SOURCE_ROOT}")

    spec, entries = load_eval_entries(EVAL_SET_PATH)
    rng = np.random.default_rng(SEED)

    ROTATED_ROOT.mkdir(parents=True, exist_ok=True)
    JITTERED_ROOT.mkdir(parents=True, exist_ok=True)
    SHIFTED_ROOT.mkdir(parents=True, exist_ok=True)

    total = len(entries)
    saved = 0

    missing: list[str] = []

    log.info("Experiment 49 started")
    log.info("Source: %s", SOURCE_ROOT)
    log.info("Eval set: %s (%d entries)", spec.get("set_name", "SetRandom"), total)
    log.info("Outputs: %s | %s | %s", ROTATED_ROOT, JITTERED_ROOT, SHIFTED_ROOT)

    for item in tqdm(entries, desc="Generating perturbed datasets", unit="model"):
        model_id = str(item["model_id"]).strip()
        synset_id = str(item["synset_id"]).strip()

        src_path = resolve_source_file(synset_id, model_id)
        if not src_path.exists():
            missing.append(f"{synset_id}/{model_id}")
            continue

        cloud = np.load(src_path).astype(np.float32)
        validate_cloud(cloud, src_path)

        rotation = random_rotation_matrix(rng)
        rotated = apply_rotation(cloud, rotation)
        jittered = apply_jitter(cloud, rng)
        shifted = apply_shift(cloud, rng)

        np.save(resolve_output_file(ROTATED_ROOT, synset_id, model_id), rotated)
        np.save(resolve_output_file(JITTERED_ROOT, synset_id, model_id), jittered)
        np.save(resolve_output_file(SHIFTED_ROOT, synset_id, model_id), shifted)

        saved += 1

    if missing:
        log.warning("Missing source clouds: %d", len(missing))
        for miss in missing[:20]:
            log.warning("Missing: %s", miss)
        if len(missing) > 20:
            log.warning("... and %d more", len(missing) - 20)

    log.info("Experiment 49 complete. Saved perturbations for %d/%d models.", saved, total)


if __name__ == "__main__":
    main()
