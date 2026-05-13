# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Standardize and consolidate curated dataset metadata into clean evaluation sets.

This script reads metadata from results/curatedDatasets and produces standardized
JSON files in data/evaluation_sets/ with a consistent structure.
"""
import json
from pathlib import Path


def get_project_root():
    """Get the project root directory (cloudcompare/)."""
    return Path(__file__).parent.parent.parent


def standardize_and_save(input_path, output_path, set_type="default"):
    """
    Read a metadata JSON and standardize it to a clean format.
    
    Args:
        input_path: Path to input metadata JSON
        output_path: Path to output standardized JSON
        set_type: Type of set (geometric, semantic, random) for context
    """
    in_file = Path(input_path)
    if not in_file.exists():
        print(f"Warning: Could not find {in_file}")
        return False

    with open(in_file, 'r') as f:
        data = json.load(f)

    categories = data.get("categories", {})
    models_per_category = data.get("models_per_category", 100)
    model_entries = data.get("model_entries")

    if not isinstance(model_entries, list):
        model_ids = data.get("model_ids")
        if not isinstance(model_ids, list):
            raise ValueError(
                f"Input metadata {in_file} is missing both 'model_entries' and 'model_ids'."
            )

        if not isinstance(categories, dict) or not categories:
            raise ValueError(
                f"Input metadata {in_file} has legacy model_ids but missing 'categories'."
            )

        expected_total = int(models_per_category) * len(categories)
        if len(model_ids) != expected_total:
            raise ValueError(
                f"Cannot migrate legacy model_ids in {in_file}: expected {expected_total} IDs but found {len(model_ids)}"
            )

        model_entries = []
        idx = 0
        for cat_idx, (synset_id, cat_name) in enumerate(categories.items()):
            for _ in range(int(models_per_category)):
                model_entries.append(
                    {
                        "model_id": str(model_ids[idx]),
                        "synset_id": synset_id,
                        "category": cat_name,
                        "label": cat_idx,
                    }
                )
                idx += 1

        print(f"Migrated legacy model_ids -> model_entries for {in_file.name}")

    # Extract the standardized format
    standardized = {
        "schema_version": 2,
        "set_type": set_type,
        "set_name": data.get("set_name", "Unknown"),
        "models_per_category": models_per_category,
        "num_points": data.get("num_points", 4096),
        "seed": data.get("seed", 42),
        "categories": categories,
        "model_entries": model_entries,
        "pool_source": data.get("pool_source", "full_category_pool"),
    }
    
    # Validation
    num_models = len(standardized["model_entries"])
    num_categories = len(standardized["categories"])
    expected_total = standardized["models_per_category"] * num_categories
    
    if num_models != expected_total:
        print(f"Warning: Expected {expected_total} models ({num_categories} categories × "
              f"{standardized['models_per_category']} per category), "
              f"but found {num_models}")
    
    # Save standardized output
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(out_file, 'w') as f:
        json.dump(standardized, f, indent=2)
    
    print(f"✓ {out_file.name:<30} ({num_models} models from {num_categories} categories)")
    return True


def main():
    """Main entry point."""
    project_root = get_project_root()
    
    # Input paths (relative to project root)
    input_mapping = {
        "geometric": project_root / "results" / "curatedDatasets" / "geometric" / "experiment34" / "SetA_metadata.json",
        "semantic": project_root / "results" / "curatedDatasets" / "semantic" / "experiment37" / "SetCos_metadata.json",
        "random": project_root / "results" / "curatedDatasets" / "random" / "experiment37" / "SetRandom_metadata.json",
    }
    
    # Output directory
    output_dir = project_root / "data" / "evaluation_sets"
    
    # Mapping of set type to output filename
    output_mapping = {
        "geometric": output_dir / "eval_set_geometric.json",
        "semantic": output_dir / "eval_set_semantic.json",
        "random": output_dir / "eval_set_random.json",
    }
    
    # Process each dataset
    print(f"Standardizing curated datasets...\n")
    success_count = 0
    
    for set_type, input_path in input_mapping.items():
        output_path = output_mapping[set_type]
        if standardize_and_save(input_path, output_path, set_type=set_type):
            success_count += 1
    
    print(f"\n✓ Successfully standardized {success_count}/{len(input_mapping)} datasets")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
