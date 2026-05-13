# This file was written by Max Bullach with assistance from GitHub Copilot.

import os
import numpy as np
import trimesh
import open3d as o3d
from pathlib import Path

# Circular import avoidance: We'll import SHAPENET_ROOT inside the function or pass it
# from src.config import SHAPENET_ROOT (better to pass paths to keep this module pure)

def load_mesh(path, verbose=True):
    if verbose:
        print(f"Loading: {path}")
    # trimesh handles the complex file formats well
    mesh = trimesh.load(path, force='mesh')
    return mesh

def load_precomputed_point_cloud(model_id, category_id, dataset_root="data/ShapeNet_8192_point_samples"):
    """
    Tries to load a precomputed .npy point cloud.
    Returns: numpy array (N, 3) or None if not found.
    """
    path = Path(dataset_root) / category_id / f"{model_id}.npy"
    if path.exists():
        return np.load(path)
    return None

def npy_to_ply(npy_path, output_path=None):
    """
    Converts a .npy point cloud file to .ply format for visualization (MeshLab/CloudCompare).
    """
    if isinstance(npy_path, str) or isinstance(npy_path, Path):
        points = np.load(npy_path)
        if output_path is None:
            output_path = str(npy_path).replace('.npy', '.ply')
    else:
        # Assume it's already an array
        points = npy_path
        if output_path is None:
            raise ValueError("Must provide output_path when input is an array")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    o3d.io.write_point_cloud(str(output_path), pcd)
    print(f"Converted/Saved to: {output_path}")

def save_point_cloud(points, filename, folder="results"):
    """
    Saves a numpy array (N,3) as a standard .ply file.
    """
    # Create the folder if it doesn't exist
    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"Created output folder: {folder}")
    
    # Use Open3D to save (cleanest format)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    filepath = os.path.join(folder, filename)
    o3d.io.write_point_cloud(filepath, pcd)
    print(f"Saved: {filepath}")
