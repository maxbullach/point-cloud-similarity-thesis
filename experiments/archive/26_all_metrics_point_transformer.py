# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 25: All Metrics (Geometric + ML) with Point Transformer

Description:
Extends Experiment 20 to include the new PointTransformerEmbedding model.
Computes similarity/distance matrices for:
1. PointTransformer (Cosine Similarity)
2. PointNet (Cosine Similarity)
3. Chamfer Distance (Geometric)
4. Hausdorff Distance (Geometric)
5. Sinkhorn EMD (Geometric)
6. APML (Geometric, if available)

Uses GPU acceleration and batching for all metrics.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
# Fix for "qt.qpa.plugin" error on headless linux
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Apply thesis style
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from thesis_style import apply_thesis_style, CMAPS, FIGSIZE
apply_thesis_style()

from src.metrics.geometric import (
    chamfer_distance_torch, 
    hausdorff_distance_torch, 
    sinkhorn_emd
)

# Optional APML import
try:
    from src.metrics.geometric import apml_torch
    HAS_APML = True
except ImportError:
    HAS_APML = False

from src.models import PointNetSimilarity, PointTransformerEmbedding

# --- Configuration ---
CATEGORIES = {
    "Chairs": "03001627",
    "Buses": "02924116",
    "Tables": "04379243",
    "Motorcycles": "03790512"
}

# Number of models per category
NUM_MODELS = 25  # Total = 100 models
script_dir = os.path.dirname(os.path.abspath(__file__))
CACHE_ROOT = Path(os.path.join(script_dir, '..', 'data', 'ShapeNet_8192_point_samples'))
OUTPUT_DIR = Path(os.path.join(script_dir, '..', 'results', '25'))

# Batch size for geometric metrics
COMPUTE_BATCH_SIZE = 32 

# Downsampling for expensive metrics (EMD, APML)
DOWNSAMPLE_POINTS = 2048 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ---------------------

def get_cached_models(synset_id, num_models):
    path = CACHE_ROOT / synset_id
    if not path.exists(): 
        print(f"Warning: Cache path {path} not found.")
        return []
        
    found = []
    for f in sorted(os.listdir(path)):
        if f.endswith('.npy'):
            found.append(path / f)
            if len(found) >= num_models:
                break
    return found

def plot_heatmap(df, title, filename):
    fig, ax = plt.subplots(figsize=FIGSIZE["matrix"])
    sns.heatmap(df, annot=False, cmap=CMAPS["distance_matrix"], ax=ax,
                cbar_kws={"label": "Distance"})
    ax.set_title(title, fontsize=14, pad=12)
    
    # Draw separators
    labels = df.index
    current_cat = labels[0].split('_')[0]
    for i, label in enumerate(labels):
        new_cat = label.split('_')[0]
        if new_cat != current_cat:
            ax.axhline(i, color='white', linewidth=2.5)
            ax.axvline(i, color='white', linewidth=2.5)
            current_cat = new_cat
            
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # 1. Load Data
    print("Loading Point Clouds...")
    all_clouds = []
    all_labels = []
    
    for cat_name, synset_id in CATEGORIES.items():
        files = get_cached_models(synset_id, NUM_MODELS)
        print(f"Loaded {len(files)} models for {cat_name}")
        for i, f in enumerate(files):
            cloud = np.load(f)
            # Ensure shape (N, 3)
            if cloud.shape[0] != 8192:
                 # Resample or warning (assuming files are good based on Exp 20)
                 ids = np.random.choice(cloud.shape[0], 8192, replace=True)
                 cloud = cloud[ids]
            all_clouds.append(cloud)
            all_labels.append(f"{cat_name}_{i}")

    total_models = len(all_clouds)
    print(f"Total Models: {total_models}")
    
    # Stack all clouds: (Total, 8192, 3)
    # Be careful with system RAM. 100 * 8192 * 3 * 4 bytes ~= 10MB. Tiny.
    full_dataset_np = np.stack(all_clouds)
    full_dataset = torch.from_numpy(full_dataset_np).float().to(device)
    
    # Downsampled dataset for heavy geometric metrics
    print(f"Downsampling to {DOWNSAMPLE_POINTS} for heavy metrics...")
    # Simple random choice or first N points
    # Using strided slicing for determinism and speed
    # (assuming randomly shuffled in file, or just taking subset)
    # Better: Random index
    idx = torch.randperm(8192)[:DOWNSAMPLE_POINTS]
    small_dataset = full_dataset[:, idx, :]
    
    # -------------------------------------------------------------
    # 2. ML Metrics (PointNet & PointTransformer)
    # -------------------------------------------------------------
    print("\n--- Computing ML Embeddings ---")
    
    # A. PointNet
    print("Computing PointNet Embeddings...")
    try:
        pn_model = PointNetSimilarity().model # Access underlying model
        pn_model.eval()
        
        pn_embeddings = []
        # Process in chunks to handle PyTorch overhead if needed, but 100 fits in VRAM easily
        # PointNet expects (B, 3, N)
        pn_input = full_dataset.transpose(1, 2) # (B, 3, N)
        
        with torch.no_grad():
            # Run in batches of 32 to be safe
            for i in range(0, total_models, COMPUTE_BATCH_SIZE):
                batch = pn_input[i:i+COMPUTE_BATCH_SIZE]
                _, feat = pn_model(batch)
                pn_embeddings.append(feat.view(batch.shape[0], -1))
        
        pn_embeddings = torch.cat(pn_embeddings, dim=0) # (Total, 1024)
        
        # Cosine Similarity Matrix
        # Normalize
        pn_embeddings = torch.nn.functional.normalize(pn_embeddings, p=2, dim=1)
        pn_sim_matrix = torch.mm(pn_embeddings, pn_embeddings.t()).cpu().numpy()
        
        pd.DataFrame(pn_sim_matrix, index=all_labels, columns=all_labels).to_csv(OUTPUT_DIR / "pointnet_similarity.csv")
        plot_heatmap(pd.DataFrame(pn_sim_matrix, index=all_labels, columns=all_labels), "PointNet Similarity", "pointnet_heatmap.png")
        print("PointNet Done.")
        
    except Exception as e:
        print(f"PointNet Failed: {e}")

    # B. PointTransformer
    print("Computing PointTransformer Embeddings...")
    try:
        pt_model = PointTransformerEmbedding(
            input_dim=3,
            embed_dim=1024,
            num_layers=4,
            hidden_dim=64, # Using 64 as reasonable default
            k=16
        ).to(device)
        pt_model.eval()
        
        pt_embeddings = []
        # Input: (B, N, 3)
        
        with torch.no_grad():
            for i in tqdm(range(0, total_models, COMPUTE_BATCH_SIZE), desc="PT Embeddings"):
                # Use downsampled dataset for Transformer? 
                # Transformers are O(N^2) or O(N k) depending on impl. 
                # Our implementation uses KNN graph. 8192 might be slow/heavy.
                # Let's use the full dataset if possible, or fallback to small if OOM.
                # 8000 points with K=16 is fine for Batched KNN (O(B*N*K)).
                # But PyG construction on 8000 points might be slow.
                # Let's stick to full dataset unless we error.
                # Actually, let's use small_dataset for Transformer to be fast and comparable to EMD
                # Or keep it high fidelity? Let's try full. If it's too slow, user can adjust.
                # Re-reading: Exp 20 used EMD with 2048. PointNet usually uses 1024-2048 in training but here we pass 8192?
                # PointNet can handle any N.
                # PointTransformer with KNN graph on 8192 points: edge_index will have 8192*16 edges. That's fine.
                
                batch = full_dataset[i:i+COMPUTE_BATCH_SIZE]
                emb = pt_model(batch)
                pt_embeddings.append(emb)
                
        pt_embeddings = torch.cat(pt_embeddings, dim=0)
        
        # Cosine Sim
        pt_embeddings = torch.nn.functional.normalize(pt_embeddings, p=2, dim=1)
        pt_sim_matrix = torch.mm(pt_embeddings, pt_embeddings.t()).cpu().numpy()
        
        pd.DataFrame(pt_sim_matrix, index=all_labels, columns=all_labels).to_csv(OUTPUT_DIR / "pointtransformer_similarity.csv")
        plot_heatmap(pd.DataFrame(pt_sim_matrix, index=all_labels, columns=all_labels), "PointTransformer Similarity", "pointtransformer_heatmap.png")
        print("PointTransformer Done.")
        
    except Exception as e:
        print(f"PointTransformer Failed: {e}")
        import traceback
        traceback.print_exc()

    # -------------------------------------------------------------
    # 3. Geometric Metrics
    # -------------------------------------------------------------
    print("\n--- Computing Geometric Metrics ---")
    # Initialize matrices
    chamfer_mat = np.zeros((total_models, total_models))
    hausdorff_mat = np.zeros((total_models, total_models))
    emd_mat = np.zeros((total_models, total_models))
    apml_mat = np.zeros((total_models, total_models))
    
    # We use small_dataset (2048 points) for these metrics to keep runtime sane
    # Chamfer can handle 8k, but EMD is cubic/quadratic. Keeping them all on same data for consistency.
    
    data_source = small_dataset
    
    # Outer Loop: Source Cloud
    for i in tqdm(range(total_models), desc="Geometric Matrix Rows"):
        source_cloud = data_source[i].unsqueeze(0) # (1, N, 3)
        
        # Inner Loop: Target Batches
        for j in range(0, total_models, COMPUTE_BATCH_SIZE):
            j_end = min(j + COMPUTE_BATCH_SIZE, total_models)
            batch_size = j_end - j
            
            target_batch = data_source[j:j_end] # (B, N, 3)
            
            # Expand source to match batch
            source_expanded = source_cloud.expand(batch_size, -1, -1)
            
            with torch.no_grad():
                # 1. Chamfer
                cd = chamfer_distance_torch(source_expanded, target_batch)
                chamfer_mat[i, j:j_end] = cd.cpu().numpy()
                
                # 2. Hausdorff
                hd = hausdorff_distance_torch(source_expanded, target_batch)
                hausdorff_mat[i, j:j_end] = hd.cpu().numpy()
                
                # 3. EMD
                # EMD is heavy. Check if it blows up.
                emd = sinkhorn_emd(source_expanded, target_batch, epsilon=0.05, iter=20)
                emd_mat[i, j:j_end] = emd.cpu().numpy()
                
                # 4. APML (if available)
                if HAS_APML:
                    try:
                        apml_val = apml_torch(source_expanded, target_batch)
                        apml_mat[i, j:j_end] = apml_val.cpu().numpy()
                    except Exception as e:
                        # Fallback or silent fail
                        pass

    # Save Results
    print("\nSaving Geometric Results...")
    
    # Chamfer
    pd.DataFrame(chamfer_mat, index=all_labels, columns=all_labels).to_csv(OUTPUT_DIR / "chamfer_distance.csv")
    plot_heatmap(pd.DataFrame(chamfer_mat, index=all_labels, columns=all_labels), "Chamfer Distance", "chamfer_heatmap.png")
    
    # Hausdorff
    pd.DataFrame(hausdorff_mat, index=all_labels, columns=all_labels).to_csv(OUTPUT_DIR / "hausdorff_distance.csv")
    plot_heatmap(pd.DataFrame(hausdorff_mat, index=all_labels, columns=all_labels), "Hausdorff Distance", "hausdorff_heatmap.png")
    
    # EMD
    pd.DataFrame(emd_mat, index=all_labels, columns=all_labels).to_csv(OUTPUT_DIR / "emd_distance.csv")
    plot_heatmap(pd.DataFrame(emd_mat, index=all_labels, columns=all_labels), "Sinkhorn EMD", "emd_heatmap.png")
    
    # APML
    if HAS_APML:
        pd.DataFrame(apml_mat, index=all_labels, columns=all_labels).to_csv(OUTPUT_DIR / "apml_distance.csv")
        plot_heatmap(pd.DataFrame(apml_mat, index=all_labels, columns=all_labels), "APML Distance", "apml_heatmap.png")

    print(f"\nExperiment 25 Completed. Results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
