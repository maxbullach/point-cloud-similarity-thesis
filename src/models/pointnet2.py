# This file was written by Max Bullach with assistance from GitHub Copilot.

import os
import sys
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

# Try to import get_model from models.pointnet2_cls_ssg.
# If running from src/models, we may need to adjust path.
try:
    from models.pointnet2_cls_ssg import get_model
except ImportError:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "../../"))
    if project_root not in sys.path:
        sys.path.append(project_root)

    # Add models directory so internal imports in models/*.py work.
    models_dir = os.path.join(project_root, "models")
    if models_dir not in sys.path:
        sys.path.append(models_dir)

    from models.pointnet2_cls_ssg import get_model


class PointNetSimilarity:
    def __init__(self, model_path="models/best_model_pointnet2_cls_ssg.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize PointNet++ SSG with configuration used in experiments.
        self.model = get_model(num_class=40, normal_channel=False)

        if not os.path.exists(model_path):
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(current_dir, "../../"))
            model_path_abs = os.path.join(project_root, model_path)
            if os.path.exists(model_path_abs):
                model_path = model_path_abs

        try:
            # For PyTorch 2.6+, use weights_only=False for legacy checkpoints.
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        except Exception as e:
            print(f"Error loading model from {model_path}: {e}")
            raise

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace("module.", "")
            new_state_dict[name] = v

        self.model.load_state_dict(new_state_dict)
        self.model.to(self.device)
        self.model.eval()

    def compute_similarity(self, cloud_a, cloud_b):
        """
        Calculates the cosine similarity between the feature vectors of two point clouds.

        Args:
            cloud_a (np.ndarray): Point cloud A, shape (N, 3).
            cloud_b (np.ndarray): Point cloud B, shape (N, 3).

        Returns:
            float: Cosine similarity.
        """
        tensor_a = self._preprocess(cloud_a)
        tensor_b = self._preprocess(cloud_b)

        with torch.no_grad():
            _, feat_a = self.model(tensor_a)
            _, feat_b = self.model(tensor_b)

            feat_a = feat_a.view(1, -1)
            feat_b = feat_b.view(1, -1)
            similarity = F.cosine_similarity(feat_a, feat_b)

        return similarity.item()

    def compute_distance(self, cloud_a, cloud_b):
        """
        Calculates cosine distance (1 - similarity).
        Range: [0, 2], where 0 is identical.
        """
        sim = self.compute_similarity(cloud_a, cloud_b)
        return 1.0 - sim

    def get_features(self, cloud):
        """
        Extracts the feature vector for a single point cloud.

        Args:
            cloud (np.ndarray): Point cloud, shape (N, 3).

        Returns:
            np.ndarray: Feature vector, shape (1024,).
        """
        tensor = self._preprocess(cloud)
        with torch.no_grad():
            _, feat = self.model(tensor)
            feat = feat.view(-1)
        return feat.cpu().numpy()

    def get_batch_features(self, clouds, batch_size=32):
        """
        Extracts features for a batch of point clouds efficiently.

        Args:
            clouds (np.ndarray or torch.Tensor or list): Collection of point clouds.
                Expected shape (B, N, 3).
            batch_size (int): Batch size for inference.

        Returns:
            torch.Tensor: Features (B, 1024) on the shared device.
        """
        if isinstance(clouds, list):
            clouds = np.array(clouds)

        is_numpy = isinstance(clouds, np.ndarray)
        n_samples = len(clouds)

        embeddings = []
        self.model.eval()

        with torch.no_grad():
            for i in range(0, n_samples, batch_size):
                if is_numpy:
                    batch_data = clouds[i : i + batch_size]
                    tensor = torch.from_numpy(batch_data).float()
                else:
                    tensor = clouds[i : i + batch_size].float()

                tensor = tensor.to(self.device)

                if tensor.shape[-1] == 3:
                    tensor = tensor.transpose(1, 2)

                _, feat = self.model(tensor)
                embeddings.append(feat.view(tensor.shape[0], -1))

        return torch.cat(embeddings, dim=0)

    def compute_distance_matrix(self, clouds, batch_size=32):
        """
        Computes cosine distance matrix (1 - similarity) for a set of point clouds.

        Args:
            clouds: Input point clouds (B, N, 3).
            batch_size: Batch size for inference.

        Returns:
            np.ndarray: Distance matrix (B, B).
        """
        embeddings = self.get_batch_features(clouds, batch_size)

        embeddings = F.normalize(embeddings, p=2, dim=1)
        sim_matrix = torch.mm(embeddings, embeddings.t())
        dist_matrix = 1.0 - sim_matrix
        dist_matrix = torch.clamp(dist_matrix, min=0.0, max=2.0)

        return dist_matrix.cpu().numpy()

    def _preprocess(self, cloud):
        """
        Convert numpy point cloud to tensor and format for PointNet++.
        Input: (N, 3), Output: (1, 3, N).
        """
        if not isinstance(cloud, np.ndarray):
            cloud = np.array(cloud)

        tensor = torch.from_numpy(cloud).float()
        tensor = tensor.unsqueeze(0)
        tensor = tensor.transpose(2, 1)

        return tensor.to(self.device)
