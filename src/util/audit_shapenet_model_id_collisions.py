# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Audit ShapeNet model ID collisions across categories for a curated evaluation set.

This script verifies whether any model_id appears in multiple synset folders.
It also reports which eval-set entries are affected.
"""

import argparse
import json
from pathlib import Path


def load_eval_spec(eval_set_path: Path) -> dict:
    with open(eval_set_path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_files_by_model_id(root: Path, synset_ids: list[str]) -> dict[str, list[str]]:
    model_to_synsets: dict[str, list[str]] = {}

    for synset_id in synset_ids:
        synset_dir = root / synset_id
        if not synset_dir.is_dir():
            raise FileNotFoundError(f"Missing synset directory: {synset_dir}")

        for npy_path in synset_dir.glob("*.npy"):
            model_id = npy_path.stem
            model_to_synsets.setdefault(model_id, []).append(synset_id)

    return model_to_synsets


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit cross-category ShapeNet model ID collisions")
    parser.add_argument(
        "--eval-set",
        type=Path,
        default=Path("data/evaluation_sets/eval_set_geometric.json"),
        help="Path to evaluation set JSON",
    )
    parser.add_argument(
        "--normals-root",
        type=Path,
        default=Path("data/ShapeNet_4096_FPS_with_measured_normals"),
        help="Root path containing per-synset point cloud files",
    )
    args = parser.parse_args()

    eval_spec = load_eval_spec(args.eval_set)
    categories = eval_spec.get("categories", {})
    model_entries = eval_spec.get("model_entries")

    if not isinstance(categories, dict) or not categories:
        raise ValueError("Evaluation set must include non-empty 'categories' mapping")

    if not isinstance(model_entries, list):
        raise ValueError("Evaluation set must include strict schema 'model_entries' list")

    synset_ids = list(categories.keys())
    model_to_synsets = collect_files_by_model_id(args.normals_root, synset_ids)

    collisions = {
        model_id: sorted(set(found_synsets))
        for model_id, found_synsets in model_to_synsets.items()
        if len(set(found_synsets)) > 1
    }

    eval_collisions: list[dict] = []
    for item in model_entries:
        model_id = str(item.get("model_id", "")).strip()
        synset_id = str(item.get("synset_id", "")).strip()
        found_synsets = collisions.get(model_id)
        if not found_synsets:
            continue

        eval_collisions.append(
            {
                "model_id": model_id,
                "declared_synset": synset_id,
                "found_synsets": found_synsets,
            }
        )

    print(f"Eval set: {args.eval_set}")
    print(f"Normals root: {args.normals_root}")
    print(f"Tracked categories: {len(synset_ids)}")
    print(f"Total model IDs scanned: {len(model_to_synsets)}")
    print(f"Cross-category collisions in dataset: {len(collisions)}")
    print(f"Colliding entries present in eval set: {len(eval_collisions)}")

    if eval_collisions:
        print("\nSample affected eval entries (up to 20):")
        for row in eval_collisions[:20]:
            print(
                f"  model_id={row['model_id']} declared={row['declared_synset']} "
                f"found={','.join(row['found_synsets'])}"
            )


if __name__ == "__main__":
    main()
