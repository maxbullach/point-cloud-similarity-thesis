# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 39: PointNeXt Wrapper Smoke Test

Purpose:
Quickly validate the new PointNeXt wrapper implementation without any full-dataset run.
This checks model construction, checkpoint loading, embedding extraction, and direct
cosine similarity API on tiny synthetic inputs (plus optional real clouds).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch


# Ensure project root imports work when running this file directly.
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.models import PointNeXtWrapper


def _find_real_clouds(limit: int = 2) -> list[Path]:
    data_root = PROJECT_ROOT / "data" / "ShapeNet_4096_FPS"
    if not data_root.exists():
        return []

    clouds = sorted(data_root.rglob("*.npy"))
    return clouds[:limit]


def _cosine_similarity_np(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 39 PointNeXt smoke test")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint path. If omitted, wrapper auto-discovers *_ckpt_best.pth",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Synthetic mini-batch size for quick validation.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=4096,
        help="Points per cloud for synthetic test.",
    )
    parser.add_argument(
        "--run-real-sample-check",
        action="store_true",
        help="Also test two clouds from data/ShapeNet_4096_FPS if available.",
    )
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / "results" / "39"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "39_smoke_test_report.txt"

    lines = []
    lines.append("Experiment 39: PointNeXt wrapper smoke test")
    lines.append(f"Project root: {PROJECT_ROOT}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lines.append(f"Device: {device}")

    start_init = time.perf_counter()
    try:
        model = PointNeXtWrapper(checkpoint_path=args.checkpoint, device=device)
    except Exception as exc:
        init_time = time.perf_counter() - start_init
        lines.append("Initialization: FAILED")
        lines.append(f"Init time before failure: {init_time:.4f}s")
        lines.append(f"Error type: {type(exc).__name__}")
        lines.append(f"Error message: {exc}")
        lines.append(
            "Hint: PointNeXt often requires compiled openpoints ops, including "
            "pointnet2_batch_cuda. Build extensions under src/external/PointNeXt/openpoints/cpp/."
        )

        report = "\n".join(lines)
        print(report)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\nSaved report to: {report_path}")
        return

    init_time = time.perf_counter() - start_init
    lines.append("Initialization: OK")
    lines.append(f"Init time: {init_time:.4f}s")
    lines.append(f"Resolved checkpoint: {model.checkpoint_path}")

    # Synthetic quick check.
    rng = np.random.default_rng(39)
    clouds = rng.normal(size=(args.batch_size, args.num_points, 3)).astype(np.float32)

    start_forward = time.perf_counter()
    feats = model.get_batch_features(clouds, batch_size=args.batch_size)
    forward_time = time.perf_counter() - start_forward

    lines.append("Synthetic check")
    lines.append(f"Input shape: {clouds.shape}")
    lines.append(f"Feature shape: {tuple(feats.shape)}")
    lines.append(f"Wrapper output_dim: {model.output_dim}")
    lines.append(f"Forward time: {forward_time:.4f}s")

    if feats.ndim != 2 or feats.shape[0] != args.batch_size:
        raise RuntimeError(f"Unexpected feature shape: {tuple(feats.shape)}")

    sim_direct = model.compute_similarity(clouds[0], clouds[1])
    f0 = model.get_features(clouds[0])
    f1 = model.get_features(clouds[1])
    sim_features = _cosine_similarity_np(f0, f1)

    lines.append(f"Direct similarity (API): {sim_direct:.6f}")
    lines.append(f"Similarity from extracted features: {sim_features:.6f}")
    lines.append(f"Absolute delta: {abs(sim_direct - sim_features):.6e}")

    # Optional real-cloud check with only two files.
    if args.run_real_sample_check:
        real_paths = _find_real_clouds(limit=2)
        if len(real_paths) < 2:
            lines.append("Real sample check: skipped (fewer than 2 files found)")
        else:
            a = np.load(real_paths[0]).astype(np.float32)
            b = np.load(real_paths[1]).astype(np.float32)
            if a.shape[-1] > 3:
                a = a[:, :3]
            if b.shape[-1] > 3:
                b = b[:, :3]

            real_sim = model.compute_similarity(a, b)
            lines.append("Real sample check: completed")
            lines.append(f"Cloud A: {real_paths[0]}")
            lines.append(f"Cloud B: {real_paths[1]}")
            lines.append(f"Direct similarity (real samples): {real_sim:.6f}")

    report = "\n".join(lines)
    print(report)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print(f"\nSaved report to: {report_path}")


if __name__ == "__main__":
    main()
