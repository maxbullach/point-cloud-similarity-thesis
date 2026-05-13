# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 28: Plot Results

Description:
Plots the results of Experiment 28 using the generated CSV files.
Replicates the plotting logic of experiment 28 exactly.
"""

import os
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Apply thesis style
from thesis_style import apply_thesis_style, CMAPS, FIGSIZE
apply_thesis_style()

# --- Configuration ---
script_dir = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '28'))

print(f"Reading results from: {OUTPUT_DIR}")

def plot_heatmap(df, title, filename, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=FIGSIZE["matrix"])
    # Use viridis for distance/similarity matrices per thesis style
    sns.heatmap(df, annot=False, cmap=CMAPS["distance_matrix"], vmin=vmin, vmax=vmax,
                ax=ax, cbar_kws={"label": "Distance"})
    ax.set_title(title, fontsize=14, pad=12)
    
    # Draw separators
    labels = df.index
    if len(labels) > 0:
        current_cat = labels[0].split('_')[0]
        for i, label in enumerate(labels):
            new_cat = label.split('_')[0]
            if new_cat != current_cat:
                ax.axhline(i, color='white', linewidth=2.5)
                ax.axvline(i, color='white', linewidth=2.5)
                current_cat = new_cat
            
    fig.tight_layout()
    output_path = OUTPUT_DIR / filename
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {output_path}")

def main():
    if not OUTPUT_DIR.exists():
        print(f"Error: Output directory {OUTPUT_DIR} does not exist.")
        return

    # Define the mapping of CSV files to Titels and Output filenames
    # Based on experiment 28 logic
    files_to_plot = [
        {
            "csv": "chamfer_distance.csv",
            "title": "Chamfer Distance",
            "plot": "chamfer_distance_heatmap.png"
        },
        {
            "csv": "hausdorff_distance.csv",
            "title": "Hausdorff Distance",
            "plot": "hausdorff_distance_heatmap.png"
        },
        {
            "csv": "emd_distance.csv",
            "title": "Sinkhorn EMD",
            "plot": "emd_distance_heatmap.png"
        },
        {
            "csv": "apml_distance.csv",
            "title": "APML",
            "plot": "apml_distance_heatmap.png"
        },
        {
            "csv": "pointnet_distance.csv",
            "title": "PointNet Distance (Lower is Better)",
            "plot": "pointnet_heatmap.png"
        },
        {
            "csv": "pointtransformer_distance.csv",
            "title": "PointTransformer Distance (Lower is Better)",
            "plot": "pointtransformer_heatmap.png"
        }
    ]

    # First, load all dataframes to determine global min/max for consistent plotting
    loaded_data = []
    global_min = float('inf')
    global_max = float('-inf')

    print("Loading all files to determine global scale...")
    for item in files_to_plot:
        csv_path = OUTPUT_DIR / item["csv"]
        if csv_path.exists():
            try:
                # Experiment 28 saves with index=names, columns=names.
                df = pd.read_csv(csv_path, index_col=0)
                loaded_data.append((df, item))
                
                # Update global range
                current_min = df.min().min()
                current_max = df.max().max()
                
                if current_min < global_min:
                    global_min = current_min
                if current_max > global_max:
                    global_max = current_max
                    
            except Exception as e:
                print(f"Failed to load {item['csv']}: {e}")
        else:
            print(f"Skipping {item['csv']} (File not found)")

    print(f"Global Scale: Min={global_min}, Max={global_max}")

    # Now plot with consistent styling
    for df, item in loaded_data:
        print(f"Plotting {item['csv']}...")
        try:
            plot_heatmap(df, item["title"], item["plot"], vmin=global_min, vmax=global_max)
        except Exception as e:
            print(f"Failed to plot {item['csv']}: {e}")

if __name__ == "__main__":
    main()
