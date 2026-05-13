# This file was written by Max Bullach with assistance from GitHub Copilot.

import matplotlib
import pandas as pd
# Fix for "qt.qpa.plugin" error on headless linux
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.thesis_style import apply_thesis_style, METRIC_COLORS, FIGSIZE, LINE_STYLES, MARKER_STYLES

def main():
    apply_thesis_style()

    # Load results
    results_dir = os.path.join(script_dir, '..', 'results', '06')
    results_path = os.path.join(results_dir, '06_sample_points_results.csv')
    
    if not os.path.exists(results_path):
        print(f"Results file not found: {results_path}")
        print("Please run 06_sample_points.py first.")
        return

    df = pd.read_csv(results_path)
    
    # Filter for Self-Chamfer (Variance)
    variance_df = df[df['Metric'] == 'Self-Chamfer (Variance)'].copy()
    
    # Aggregate mean across meshes for cleaner plot
    variance_agg = variance_df.groupby('PointCount')['MeanDistance'].mean().reset_index()

    # Create single-axis chart (only self-consistency trend).
    fig, ax = plt.subplots(figsize=FIGSIZE["standard"])

    cd_color = METRIC_COLORS["CD"]
    ax.set_xlabel('Number of Sampled Points')
    ax.set_ylabel('Self-Chamfer-Distance')
    ax.plot(
        variance_agg['PointCount'],
        variance_agg['MeanDistance'],
        marker=MARKER_STYLES[0],
        linestyle=LINE_STYLES[0],
        color=cd_color,
        label='Variance (Self-Chamfer)'
    )
    ax.tick_params(axis='y', labelcolor=cd_color)
    ax.set_xscale('log')
    ax.grid(True, which="both", linestyle="-", alpha=0.8)

    output_path = os.path.join(results_dir, '06_metric_variance_plot.pdf')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.05, format='pdf')
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    main()
