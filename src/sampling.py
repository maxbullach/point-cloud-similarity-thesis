# This file was written by Max Bullach with assistance from GitHub Copilot.

import numpy as np
import trimesh
import open3d as o3d

# 4096 points with oversampling factor of 8 as per experiment 24
def uniform_sampling(mesh, n_points=(4096 * 8)):
    # Trimesh has a built-in uniform sampler using triangle area
    points, _ = trimesh.sample.sample_surface(mesh, n_points)
    return points

def farthest_point_sampling(points, n_points=4096):
    """
    Uses Open3D for efficient Farthest Point Sampling (FPS).
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # Open3D includes a fast FPS implementation
    pcd_down = pcd.farthest_point_down_sample(n_points)
    return np.asarray(pcd_down.points)
