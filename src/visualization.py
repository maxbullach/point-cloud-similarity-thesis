# This file was written by Max Bullach with assistance from GitHub Copilot.

"""
visualization.py


Description:
This module provides high-performance, GPU-tensor-friendly 3D rendering 
utilities for qualitative evaluation of point clouds and meshes. It is 
specifically tailored for the ShapeNetCore v2 dataset, handling its 
canonical coordinate system (Y-up, -Z-forward) and supporting side-by-side 
comparisons of original meshes vs. sampled point clouds (e.g., Uniform, FPS).

Key Features:
- Seamless handling of PyTorch tensors (auto-detaching/CPU mapping).
- Multi-subplot rendering for direct qualitative comparison of point clouds.
- Headless rendering support for WSL2/server environments.
- Error heatmap visualization mapping point-wise distances (e.g., from 
  Chamfer Distance or Earth Mover's Distance) to colormaps.

Dependencies:
- pyvista
- numpy
- torch
"""

import pyvista as pv
import numpy as np
import torch
from typing import Union, List, Optional, Tuple

def _to_numpy(data: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """
    Safely converts a PyTorch tensor (even on GPU) or a NumPy array to a CPU NumPy array.
    """
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return np.asarray(data)

class ShapeNetVisualizer:
    def __init__(self, off_screen: bool = False, window_size: Tuple[int, int] = (1600, 600)):
        """
        Initializes the visualizer.
        
        Args:
            off_screen (bool): If True, renders in headless mode (useful for WSL2/servers).
            window_size (Tuple[int, int]): Dimensions of the rendering window.
        """
        self.off_screen = off_screen
        self.window_size = window_size
        
        # ShapeNet canonical alignment: Y-axis is Up, -Z-axis is Forward.
        # Diagonal top-front perspective: Camera at (1.5, 1.5, 1.5), looking at origin, Y is up.
        self.camera_position = [(1.5, 1.5, 1.5), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)]

    def _setup_camera(self, plotter: pv.Plotter):
        """Applies the default ShapeNet camera perspective."""
        plotter.camera_position = self.camera_position

    def compare_objects(self, 
                        obj_list: List[Union[str, np.ndarray, torch.Tensor]], 
                        titles: List[str], 
                        save_path: Optional[str] = None):
        """
        Renders a list of objects (meshes or point clouds) side-by-side.
        
        Args:
            obj_list: List of file paths (.obj) or point clouds (Tensor/ndarray of shape N, 3).
            titles: List of titles for each subplot.
            save_path: Optional path to save the screenshot.
        """
        if len(obj_list) != len(titles):
            raise ValueError("The number of objects must match the number of titles.")

        n_cols = len(obj_list)
        plotter = pv.Plotter(shape=(1, n_cols), off_screen=self.off_screen, window_size=self.window_size)

        for i, (obj, title) in enumerate(zip(obj_list, titles)):
            plotter.subplot(0, i)
            plotter.add_text(title, font_size=12, position='upper_edge')

            if isinstance(obj, str):
                # Handle .obj mesh
                mesh = pv.read(obj)
                plotter.add_mesh(mesh, color='lightblue', smooth_shading=True)
            else:
                # Handle point cloud
                points = _to_numpy(obj)
                cloud = pv.PolyData(points)
                plotter.add_mesh(cloud, 
                                 render_points_as_spheres=True, 
                                 point_size=6.0, 
                                 color='gray')

            self._setup_camera(plotter)

        if save_path:
            plotter.screenshot(save_path)
            
        if not self.off_screen:
            plotter.show()
        else:
            plotter.close()

    def render_error_heatmap(self, 
                             source_pc: Union[np.ndarray, torch.Tensor], 
                             target_pc: Union[np.ndarray, torch.Tensor], 
                             point_wise_errors: Union[np.ndarray, torch.Tensor], 
                             save_path: Optional[str] = None):
        """
        Renders the target point cloud alongside the source point cloud, 
        where the source is colored by point-wise error.
        
        Args:
            source_pc: The evaluated point cloud (Tensor/ndarray of shape N, 3).
            target_pc: The ground truth point cloud (Tensor/ndarray of shape M, 3).
            point_wise_errors: Scalar errors for each point in source_pc (shape N,).
            save_path: Optional path to save the screenshot.
        """
        source_pts = _to_numpy(source_pc)
        target_pts = _to_numpy(target_pc)
        errors = _to_numpy(point_wise_errors)

        if len(source_pts) != len(errors):
            raise ValueError("Length of source_pc and point_wise_errors must match.")

        plotter = pv.Plotter(shape=(1, 2), off_screen=self.off_screen, window_size=self.window_size)

        # Subplot 1: Target Point Cloud (Reference)
        plotter.subplot(0, 0)
        plotter.add_text("Target Point Cloud (Reference)", font_size=12, position='upper_edge')
        target_cloud = pv.PolyData(target_pts)
        plotter.add_mesh(target_cloud, 
                         render_points_as_spheres=True, 
                         point_size=6.0, 
                         color='lightgray')
        self._setup_camera(plotter)

        # Subplot 2: Source Point Cloud (Error Heatmap)
        plotter.subplot(0, 1)
        plotter.add_text("Source Point Cloud (Error Heatmap)", font_size=12, position='upper_edge')
        source_cloud = pv.PolyData(source_pts)
        source_cloud['Error'] = errors
        
        # 'coolwarm' colormap: Blue (low error) to Red (high error)
        plotter.add_mesh(source_cloud, 
                         scalars='Error', 
                         cmap='coolwarm', 
                         render_points_as_spheres=True, 
                         point_size=6.0,
                         show_scalar_bar=True)
        self._setup_camera(plotter)

        if save_path:
            plotter.screenshot(save_path)
            
        if not self.off_screen:
            plotter.show()
        else:
            plotter.close()
