# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
Experiment 11: PointNet Metric

Basic Idea:
Implement and evaluate a metric based on PointNet features.

Questions:
1. How does a PointNet-based feature metric compare to geometric metrics?
2. How can I use cosine similarity of the PointNet feature vectors as a distance metric?
"""

import os
import sys
import numpy as np
import pandas as pd
import trimesh
import glob

# Ensure we can import from src
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../"))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models import PointNetSimilarity
from src.sampling import uniform_sampling

def main():
    # Setup directories
    models_dir = os.path.join(project_root, "results", "07", "07_models")
    output_dir = os.path.join(project_root, "results", "11")
    os.makedirs(output_dir, exist_ok=True)

    # Initialize model
    print("Initializing PointNet model...")
    # PointNetSimilarity handles finding the model path, but we can pass absolute just in case
    metric = PointNetSimilarity(model_path=os.path.join(project_root, "models/best_model_pointnet2_cls_ssg.pth"))

    # Find models
    obj_files = glob.glob(os.path.join(models_dir, "*.obj"))
    print(f"Found {len(obj_files)} models in {models_dir}")

    features = {}
    point_clouds = {}

    # Process each model
    for file_path in obj_files:
        model_name = os.path.basename(file_path)
        print(f"Processing {model_name}...")
        
        try:
            # Load mesh
            mesh = trimesh.load(file_path, force='mesh')
            
            # Sample points (1024 is standard for PointNet)
            points = uniform_sampling(mesh, n_points=1024)
            point_clouds[model_name] = points
            
            # Extract features
            feature_vector = metric.get_features(points)
            features[model_name] = feature_vector
            
        except Exception as e:
            print(f"Failed to process {model_name}: {e}")

    # Save features
    features_path = os.path.join(output_dir, "11_features.npy")
    np.save(features_path, features)
    print(f"Saved features directly to {features_path}")

    # Compute similarity matrix
    model_names = list(features.keys())
    n_models = len(model_names)
    
    if n_models == 0:
        print("No models processed successfully.")
        return

    sim_matrix = np.zeros((n_models, n_models))
    
    print("Computing similarity matrix...")
    for i in range(n_models):
        for j in range(n_models):
            name_a = model_names[i]
            name_b = model_names[j]
            
            # We can compute cosine similarity directly from features to be faster
            # than calling metric.compute_similarity which re-runs the model
            
            vec_a = features[name_a]
            vec_b = features[name_b]
            
            # Cosine similarity: (A . B) / (||A|| * ||B||)
            dot_product = np.dot(vec_a, vec_b)
            norm_a = np.linalg.norm(vec_a)
            norm_b = np.linalg.norm(vec_b)
            
            if norm_a == 0 or norm_b == 0:
                similarity = 0 # Avoid division by zero
            else:
                similarity = dot_product / (norm_a * norm_b)
            
            sim_matrix[i, j] = similarity

    # Save similarity matrix
    df = pd.DataFrame(sim_matrix, index=model_names, columns=model_names)
    csv_path = os.path.join(output_dir, "11_similarity_matrix.csv")
    df.to_csv(csv_path)
    print(f"Saved similarity matrix to {csv_path}")
    
    # Print a preview
    print("\nSimilarity Matrix Preview:")
    print(df.round(4))

if __name__ == "__main__":
    main()
