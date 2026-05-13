# This file was written by Max Bullach with assistance from GitHub Copilot.

import torch
import time
import sys
import os
import numpy as np

# Adjust path to import src
current_dir = os.path.dirname(os.path.abspath(__file__))
# Assumes this script is in experiments/ (one level deep from root if root is CWD? No, root is parent of experiments)
# If script is in /home/max/cloudcompare/experiments/24_point_transformer_test.py
# Root is /home/max/cloudcompare
project_root = os.path.abspath(os.path.join(current_dir, "../"))
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from src.models import PointTransformerEmbedding
except ImportError as e:
    print(f"Failed to import PointTransformerEmbedding: {e}")
    # Handle case where torch_geometric might be missing
    sys.exit(1)

def main():
    print("=== Experiment 24: Point Transformer Test ===")
    
    # Check for CUDA
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Initialize Model
    print("\nInitializing PointTransformerEmbedding...")
    try:
        model = PointTransformerEmbedding(
            input_dim=3,
            embed_dim=1024,
            num_layers=4,
            hidden_dim=32,
            k=16
        ).to(device)
        model.eval()
        print("Model initialized successfully.")
    except ImportError as e:
        print(f"ImportError during init (likely torch_geometric missing): {e}")
        return
    except Exception as e:
        print(f"Error initializing model: {e}")
        # Print full traceback for debugging
        import traceback
        traceback.print_exc()
        return

    # 2. Generate Dummy Data
    # Use random points in [0, 1]
    B, N, D = 8, 2048, 3
    print(f"\nGenerating dummy data: Batch={B}, Points={N}, Dim={D}")
    dummy_cloud = torch.rand(B, N, D).to(device)
    
    # 3. Forward Pass & Speed Test
    print("\nStarting Forward Pass...")
    
    try:
        # Warmup
        with torch.no_grad():
            _ = model(dummy_cloud)
        
        # Measure time
        start_time = time.time()
        num_runs = 10
        with torch.no_grad():
            for _ in range(num_runs):
                output = model(dummy_cloud)
                # Sync if cuda
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                
        end_time = time.time()
        avg_time = (end_time - start_time) / num_runs
        
        print(f"Average time per batch ({B} samples): {avg_time:.4f}s")
        print(f"Time per sample: {avg_time/B:.4f}s")
        
        # 4. Check Output Shape
        print(f"\nOutput Shape: {output.shape}")
        expected_shape = (B, 1024)
        if output.shape == expected_shape:
            print("SUCCESS: Output shape matches expected embedding dimension.")
        else:
            print(f"FAILURE: Expected {expected_shape}, got {output.shape}")
            
    except Exception as e:
        print(f"Error during forward pass: {e}")
        import traceback
        traceback.print_exc()
        
    print("\nExperiment 24 Completed.")

if __name__ == "__main__":
    main()
