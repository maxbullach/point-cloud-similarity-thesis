# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Master script to generate all thesis graphics (15 visualizations across 3 chapters).

Chapter 2 - Theoretical Foundations (4 graphics):
  1. CD weaknesses illustration (Sitzsack example)
  2. Critical Point Set visualization
  3. Point cloud → Feature vector mapping
  4. DGCNN architecture diagram

Chapter 3 - Methods and Sampling (4 graphics):
  5. Sampling stability curves (Npool dependency)
  6. USS vs. FPS comparison
  7. Normal calculation comparison
  8. Medoid and outlier visualizations

Chapter 4 - Results (7 graphics):
  9. Per-category mAP heatmap (10×7)
  10. t-SNE comparison (Hausdorff vs. PointNeXt)
  11. Intra vs. Inter-class KDE
  12. Top-10 confusion matrix
  13. Qualitative Top-10 retrieval grid
  14. Robustness bar plot
  15. ROC curves (anomaly detection)

Usage:
    python generate_all_graphics.py [--chapter <2|3|4|all>]

Examples:
    python generate_all_graphics.py                  # Generate all 15
    python generate_all_graphics.py --chapter 2      # Generate Chapter 2 only
    python generate_all_graphics.py --chapter 4      # Generate Chapter 4 only
"""

import sys
import argparse
from pathlib import Path
import importlib.util

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent

# Map of chapter to script files
CHAPTER_SCRIPTS = {
    2: [
        "02_theory_foundations.py",
    ],
    3: [
        "03_methods_and_sampling.py",
    ],
    4: [
        "04_results_heatmaps_and_matrices.py",
        "05_embeddings_and_distributions.py",
        "06_retrieval_and_robustness.py",
        "07_anomaly_detection.py",
    ],
}


def load_and_run_script(script_path: Path):
    """Load and execute a Python script."""
    if not script_path.exists():
        print(f"ERROR: Script not found: {script_path}")
        return False
    
    try:
        spec = importlib.util.spec_from_file_location("thesis_graphics_module", script_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["thesis_graphics_module"] = module
        spec.loader.exec_module(module)
        
        if hasattr(module, "main"):
            module.main()
            return True
        else:
            print(f"Warning: No main() function in {script_path}")
            return False
    
    except Exception as e:
        print(f"ERROR: Failed to run {script_path}")
        print(f"  {type(e).__name__}: {e}")
        return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate all thesis graphics (15 visualizations)"
    )
    parser.add_argument(
        "--chapter",
        type=int,
        choices=[2, 3, 4],
        default=None,
        help="Generate graphics for specific chapter (2, 3, or 4). Default: all chapters"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose output"
    )
    
    args = parser.parse_args()
    
    # Determine which chapters to generate
    if args.chapter:
        chapters = [args.chapter]
    else:
        chapters = [2, 3, 4]
    
    total_graphics = 0
    failed_graphics = 0
    
    print("\n" + "=" * 70)
    print("THESIS GRAPHICS GENERATION SUITE")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Chapters to generate: {chapters}")
    print(f"  Output directory: {SCRIPTS_DIR.parent / 'images'}")
    print("\n" + "=" * 70 + "\n")
    
    for chapter in chapters:
        scripts = CHAPTER_SCRIPTS.get(chapter, [])
        
        if not scripts:
            print(f"WARNING: No scripts found for Chapter {chapter}")
            continue
        
        print(f"\nChapter {chapter}: {len(scripts)} script(s)")
        print("-" * 70)
        
        for script_name in scripts:
            script_path = SCRIPTS_DIR / script_name
            
            if not script_path.exists():
                print(f"  ✗ MISSING: {script_name}")
                failed_graphics += 4  # Approximate
                continue
            
            print(f"\n  ► Running: {script_name}")
            
            if load_and_run_script(script_path):
                total_graphics += 4  # Approximate
                print(f"  ✓ Complete")
            else:
                failed_graphics += 4  # Approximate
                print(f"  ✗ Failed")
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total chapters processed: {len(chapters)}")
    print(f"Scripts executed: {len([s for ch in chapters for s in CHAPTER_SCRIPTS.get(ch, [])])}")
    print(f"\nGraphics generated: ~{total_graphics}")
    print(f"Failed graphics: ~{failed_graphics}")
    print(f"\nOutput directory: {(SCRIPTS_DIR.parent / 'images').absolute()}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
