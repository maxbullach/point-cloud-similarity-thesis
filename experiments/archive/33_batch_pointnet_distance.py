# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 33: PointNet++ Semantic Distance Matrix Computation

Objective:
Extract global latent features (1024-dim) for 10 ShapeNet categories using a pre-trained PointNet++
and compute N x N pairwise distance matrices (L2 and Cosine) to quantify semantic similarity.

This script relies on the `clean_pool.json` generated in Experiment 32 to ensure we process
the same set of models (i.e., preserving any pruning/outlier removal performed previously).

Pipeline:
1. Load PointNet++ model (eval mode).
2. For each category:
    a. Load model list from Experiment 32's `clean_pool.json` (or fallback to all).
    b. Load point clouds (4096 points) from `data/ShapeNet_4096_FPS`.
    c. Batch process through PointNet++ to get (N, D) features.
    d. Compute N x N L2 and Cosine distance matrices using vectorized operations.
    e. Save artifacts to `results/33/<category_id>`.

Artifacts:
- `pointnet_features.npy`: (N, 1024)
- `pointnet_l2_matrix.npy`: (N, N)
- `pointnet_cos_matrix.npy`: (N, N)
- `model_ids.json`: List of model IDs corresponding to matrix indices.
"""

import os
import sys
import json
import torch
import numpy as np
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
import glob

# --- Path Setup ---
# Add project root to sys.path to allow imports from src and models
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

# Import PointNetSimilarity which wraps the model loading and inference
from src.models import PointNetSimilarity

# --- Configuration ---
CATEGORIES = {
    "03001627": "Chair",
    "04256520": "Sofa",
    "04379243": "Table",
    "02828884": "Bench",
    "02691156": "Airplane",
    "02958343": "Car",
    "04530566": "Watercraft",
    "04090263": "Rifle",
    "03636649": "Lamp",
    "03467517": "Guitar"
}

# Paths
DATA_ROOT = Path(project_root) / "data" / "ShapeNet_4096_FPS"
EXP32_RESULTS = Path(project_root) / "results" / "32"
OUTPUT_ROOT = Path(project_root) / "results" / "33"

# Hyperparameters
BATCH_SIZE = 64  # Adjust based on VRAM (64 fits comfortably in 16GB for 4096 points)
FEATURE_DIM = 1024

def load_point_cloud(filepath):
    """
    Load a point cloud from an .npy file.
    Expected shape: (4096, 3)
    """
    try:
        pc = np.load(filepath)
        if pc.shape[0] != 4096 or pc.shape[1] != 3:
            # Handle potential shape mismatches if necessary, or just warn
            # For this experiment, strictly expecting 4096x3 from previous steps
            pass 
        return pc.astype(np.float32)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None

def get_model_list(category_id):
    """
    Retrieve the list of model IDs to process.
    Prioritizes 'clean_pool.json' from Experiment 32.
    Falls back to listing all .npy files in the data directory.
    
    Returns:
        model_ids (list): List of model ID strings.
        source (str): 'clean_pool' or 'all_files'
    """
    clean_pool_path = EXP32_RESULTS / category_id / "clean_pool.json"
    
    if clean_pool_path.exists():
        try:
            with open(clean_pool_path, 'r') as f:
                model_ids = json.load(f)
            print(f"[{CATEGORIES[category_id]}] Loaded {len(model_ids)} models from Experiment 32 clean_pool.")
            return model_ids, "clean_pool"
        except Exception as e:
            print(f"[{CATEGORIES[category_id]}] Failed to load clean_pool.json: {e}")
            # Fall through to fallback

    
    # Fallback
    category_dir = DATA_ROOT / category_id
    if not category_dir.exists():
        print(f"[{CATEGORIES[category_id]}] Data directory not found: {category_dir}")
        return [], "error"

    files = glob.glob(str(category_dir / "*.npy"))
    model_ids = [os.path.splitext(os.path.basename(f))[0] for f in files]
    print(f"[{CATEGORIES[category_id]}] Fallback: Found {len(model_ids)} models in data directory.")
    return sorted(model_ids), "all_files"

def compute_pairwise_matrices(features):
    """
    Compute pairwise L2 and Cosine distance matrices for a batch of features.
    
    Args:
        features (torch.Tensor): (N, D) normalized or unnormalized features on GPU.
        
    Returns:
        l2_matrix (np.ndarray): (N, N) Euclidean distances.
        cos_matrix (np.ndarray): (N, N) Cosine distances.
    """
    n = features.shape[0]
    
    # --- Cosine Distance ---
    # Normalize features for cosine similarity
    # features_norm: (N, D)
    features_norm = F.normalize(features, p=2, dim=1)
    
    # Cosine Similarity = A . B^T
    # Range [-1, 1]
    cos_sim = torch.mm(features_norm, features_norm.t())
    
    # Cosine Distance = 1 - Cosine Similarity
    # Range [0, 2]
    # Clamp to handle numerical errors (ensure non-negative)
    cos_dist = 1.0 - cos_sim
    cos_dist = torch.clamp(cos_dist, min=0.0)
    
    # --- L2 Distance ---
    # Euclidean distance = ||A - B||
    # torch.cdist computes p-norm distance corresponding to the given p
    l2_dist = torch.cdist(features, features, p=2)
    
    return l2_dist.cpu().numpy(), cos_dist.cpu().numpy()

def main():
    print("Initializing PointNet++ Model...")
    try:
        # Initialize extractor using the existing class
        # It handles loading defaults and putting model on GPU
        extractor = PointNetSimilarity()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"CRITICAL: Failed to load PointNet model: {e}")
        return

    # Ensure output directory exists
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for cat_id, cat_name in CATEGORIES.items():
        print(f"\nProcessing Category: {cat_name} ({cat_id})")
        
        try:
            # 1. Identify models
            model_ids, source = get_model_list(cat_id)
            if not model_ids:
                print(f"Skipping {cat_name}: No models found.")
                continue
                
            # 2. Load Point Clouds
            # Using a generator or loading all into RAM? 
            # 4096 points * 3 floats * 4 bytes ~ 48KB per cloud.
            # 6000 chairs ~ 288MB. Safe to load all into RAM before batching.
            
            point_clouds = []
            valid_model_ids = []
            
            print("Loading point clouds...")
            # Use data directory from configuration
            cat_data_dir = DATA_ROOT / cat_id
            
            for mid in tqdm(model_ids, desc="Loading Data"):
                path_str = str(cat_data_dir / f"{mid}.npy")
                pc = load_point_cloud(path_str)
                if pc is not None:
                    point_clouds.append(pc)
                    valid_model_ids.append(mid)
            
            if not point_clouds:
                print(f"No valid point clouds loaded for {cat_name}.")
                continue
                
            point_clouds_np = np.array(point_clouds) # (N, 4096, 3)
            print(f"Loaded {len(point_clouds_np)} point clouds. Shape: {point_clouds_np.shape}")

            # 3. Extract Features (Batched)
            # Utilizing the optimized get_batch_features from PointNetSimilarity
            print("Extracting features with PointNet++...")
            
            # get_batch_features returns a Tensor on GPU (based on ml.py analysis)
            # But let's verify if it returns GPU tensor or CPU tensor. 
            # Looking at ml.py: return torch.cat(embeddings, dim=0). Embeddings are from self.model(tensor).
            # So it likely returns a GPU tensor.
            
            # However, for safety and memory management with large N, we might want to move results to CPU 
            # if N is extremely large, but N=6000 * 1024 floats is ~24MB. GPU memory is fine.
            
            # Using the method from ml.py
            # Note: PointNetSimilarity.get_batch_features expects (B, N, 3) or List
            features_tensor = extractor.get_batch_features(point_clouds_np, batch_size=BATCH_SIZE)
            
            # Verify shape
            if features_tensor.shape[1] != FEATURE_DIM:
                 print(f"Warning: Feature dimension {features_tensor.shape[1]} != {FEATURE_DIM}")

            print(f"Features extracted. Shape: {features_tensor.shape}")

            # 4. Compute Distance Matrices
            print("Computing distance matrices...")
            l2_matrix, cos_matrix = compute_pairwise_matrices(features_tensor)

            # 5. Save Results
            cat_result_dir = OUTPUT_ROOT / cat_id
            cat_result_dir.mkdir(parents=True, exist_ok=True)
            
            # Save features (move to CPU numpy)
            features_np = features_tensor.cpu().numpy()
            
            np.save(cat_result_dir / "pointnet_features.npy", features_np)
            np.save(cat_result_dir / "pointnet_l2_matrix.npy", l2_matrix)
            np.save(cat_result_dir / "pointnet_cos_matrix.npy", cos_matrix)
            
            with open(cat_result_dir / "model_ids.json", "w") as f:
                json.dump(valid_model_ids, f)
                
            print(f"Saved results to {cat_result_dir}")
            
            # Cleanup GPU memory for next category
            del features_tensor
            del point_clouds_np
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"ERROR processing category {cat_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print("\nExperiment 33 Completed.")

if __name__ == "__main__":
    main()
