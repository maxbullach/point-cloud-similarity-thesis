# This file was written by Max Bullach with assistance from GitHub Copilot.

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


log = logging.getLogger(__name__)


class DGCNNWrapper(nn.Module):
    """DGCNN classifier wrapper that exposes a 1024-D global latent feature vector."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        k: int = 20,
        emb_dims: int = 1024,
        dropout: float = 0.5,
        output_channels: int = 40,
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self._project_root = Path(__file__).resolve().parents[2]
        self._dgcnn_root = self._project_root / "src" / "external" / "dgcnn"
        self._dgcnn_model_py = self._dgcnn_root / "model.py"
        self._output_dim = int(emb_dims)

        self._validate_dgcnn_repo()
        module = self._import_dgcnn_module()

        model_cls = getattr(module, "DGCNN_cls", None)
        if model_cls is None:
            raise ImportError("Could not find DGCNN_cls in src/external/dgcnn/model.py")

        args = SimpleNamespace(k=k, emb_dims=emb_dims, dropout=dropout)
        self.model: nn.Module = model_cls(args, output_channels=output_channels)
        self.model.to(self.device)

        self.checkpoint_path = self._resolve_checkpoint_path(checkpoint_path)
        self._load_checkpoint(self.checkpoint_path)

        self.model.eval()
        log.info(
            "Loaded DGCNN wrapper on device=%s, checkpoint=%s, output_dim=%d",
            self.device,
            self.checkpoint_path,
            self._output_dim,
        )

    @property
    def output_dim(self) -> int:
        return int(self._output_dim)

    def forward(self, points: Tensor) -> Tensor:
        """Return global latent features for input shape (B, 3, N) or (B, N, 3)."""
        x = self._validate_and_prepare_input(points)

        with torch.no_grad():
            feat = self._forward_backbone(x)

        if feat.ndim != 2 or feat.shape[1] != self._output_dim:
            raise RuntimeError(
                f"Expected feature shape (B, {self._output_dim}), got {tuple(feat.shape)}"
            )
        return feat

    def encode(self, points: Tensor) -> Tensor:
        return self.forward(points)

    def get_features(self, cloud: Union[np.ndarray, Tensor]) -> np.ndarray:
        """Extract 1024-D feature for one cloud shaped (3, N) or (N, 3)."""
        if isinstance(cloud, np.ndarray):
            cloud_t = torch.from_numpy(cloud)
        else:
            cloud_t = cloud
        feat = self.forward(cloud_t)
        if feat.shape[0] != 1:
            raise ValueError(f"Expected one cloud input, got batch size {feat.shape[0]}")
        return feat[0].detach().cpu().numpy()

    def get_batch_features(
        self,
        clouds: Union[np.ndarray, Tensor, list],
        batch_size: int = 32,
    ) -> Tensor:
        """Extract batch features and return tensor with shape (B, 1024) on CPU."""
        if isinstance(clouds, list):
            clouds = np.asarray(clouds)

        if isinstance(clouds, np.ndarray):
            clouds_t = torch.from_numpy(clouds)
        elif isinstance(clouds, torch.Tensor):
            clouds_t = clouds
        else:
            clouds_t = torch.as_tensor(clouds)

        if clouds_t.ndim != 3:
            raise ValueError(f"Expected 3D cloud tensor, got {tuple(clouds_t.shape)}")

        embeddings = []
        total = int(clouds_t.shape[0])
        for start in range(0, total, batch_size):
            batch = clouds_t[start : start + batch_size]
            embeddings.append(self.forward(batch).cpu())

        return torch.cat(embeddings, dim=0)

    def compute_similarity(self, cloud_a: Union[np.ndarray, Tensor], cloud_b: Union[np.ndarray, Tensor]) -> float:
        """Cosine similarity between two point clouds."""
        feat_a = torch.as_tensor(self.get_features(cloud_a), device=self.device).view(1, -1)
        feat_b = torch.as_tensor(self.get_features(cloud_b), device=self.device).view(1, -1)
        return float(F.cosine_similarity(feat_a, feat_b, dim=1).item())

    def _forward_backbone(self, x: Tensor) -> Tensor:
        # Mirrors DGCNN_cls forward up to conv5 and max pooling; skips FC classifier head.
        x = self._get_graph_feature(x, k=self.model.k)
        x = self.model.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = self._get_graph_feature(x1, k=self.model.k)
        x = self.model.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = self._get_graph_feature(x2, k=self.model.k)
        x = self.model.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = self._get_graph_feature(x3, k=self.model.k)
        x = self.model.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]

        x = torch.cat((x1, x2, x3, x4), dim=1)
        x = self.model.conv5(x)
        # 1024-D global latent feature (emb_dims) for each sample.
        feat = F.adaptive_max_pool1d(x, 1).view(x.shape[0], -1)
        return feat

    @staticmethod
    def _knn(x: Tensor, k: int) -> Tensor:
        inner = -2.0 * torch.matmul(x.transpose(2, 1), x)
        xx = torch.sum(x**2, dim=1, keepdim=True)
        pairwise_distance = -xx - inner - xx.transpose(2, 1)
        idx = pairwise_distance.topk(k=k, dim=-1)[1]
        return idx

    def _get_graph_feature(self, x: Tensor, k: int, idx: Optional[Tensor] = None) -> Tensor:
        batch_size, _, num_points = x.size()
        x = x.view(batch_size, -1, num_points)
        if idx is None:
            idx = self._knn(x, k=k)

        idx_base = (
            torch.arange(0, batch_size, device=x.device).view(-1, 1, 1) * num_points
        )
        idx = (idx + idx_base).view(-1)

        _, num_dims, _ = x.size()
        x = x.transpose(2, 1).contiguous()
        feature = x.view(batch_size * num_points, -1)[idx, :]
        feature = feature.view(batch_size, num_points, k, num_dims)
        x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

        feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()
        return feature

    def _validate_and_prepare_input(self, points: Tensor) -> Tensor:
        if not isinstance(points, torch.Tensor):
            points = torch.as_tensor(points)

        points = points.float()

        if points.ndim == 2:
            # Accept (N, 3) or (3, N).
            if points.shape[0] == 3 and points.shape[1] != 3:
                points = points.unsqueeze(0)
            elif points.shape[1] == 3:
                points = points.unsqueeze(0).transpose(1, 2)
            else:
                raise ValueError(
                    f"Expected single-cloud shape (N, 3) or (3, N), got {tuple(points.shape)}"
                )

        if points.ndim != 3:
            raise ValueError(
                f"Expected input shape (B, 3, N) or (B, N, 3), got {tuple(points.shape)}"
            )

        # Convert (B, N, 3) -> (B, 3, N) when needed.
        if points.shape[1] != 3 and points.shape[2] == 3:
            points = points.transpose(1, 2)

        if points.shape[1] != 3:
            raise ValueError(
                f"Expected channel dimension of size 3, got shape {tuple(points.shape)}"
            )

        if points.shape[2] <= 0:
            raise ValueError("Point dimension N must be > 0")

        return points.to(self.device)

    def _validate_dgcnn_repo(self) -> None:
        if not self._dgcnn_root.exists() or not self._dgcnn_root.is_dir():
            raise FileNotFoundError(
                f"DGCNN dependency missing: expected directory {self._dgcnn_root}"
            )
        if not self._dgcnn_model_py.exists():
            raise FileNotFoundError(
                f"DGCNN model definition not found: {self._dgcnn_model_py}"
            )

    def _import_dgcnn_module(self) -> ModuleType:
        parent = str(self._dgcnn_root)
        if parent not in sys.path:
            sys.path.insert(0, parent)

        spec = importlib.util.spec_from_file_location("external_dgcnn_model", self._dgcnn_model_py)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not build import spec for {self._dgcnn_model_py}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def _resolve_checkpoint_path(self, checkpoint_path: Optional[str]) -> Path:
        if checkpoint_path is not None:
            candidate = Path(checkpoint_path)
            if not candidate.is_absolute():
                candidate = self._project_root / candidate
            if not candidate.exists():
                raise FileNotFoundError(f"Checkpoint not found: {candidate}")
            return candidate

        search_roots = [
            self._project_root / "models",
            self._dgcnn_root / "pretrained",
        ]

        matches = []
        for root in search_roots:
            if root.exists():
                matches.extend(root.rglob("*.t7"))

        if not matches:
            raise FileNotFoundError(
                "No DGCNN .t7 checkpoint found under models/ or src/external/dgcnn/pretrained/. "
                "Pass checkpoint_path explicitly."
            )

        matches = sorted(matches, key=lambda p: (p.stat().st_mtime, str(p)), reverse=True)
        return matches[0]

    def _load_checkpoint(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        state_dict = self._extract_state_dict(checkpoint)

        cleaned_state: Dict[str, Tensor] = {}
        for k, v in state_dict.items():
            key = k
            for prefix in ("module.", "model.", "net."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
            cleaned_state[key] = v

        incompatible = self.model.load_state_dict(cleaned_state, strict=False)

        # Classifier head can be missing/unexpected when exporting feature-only checkpoints.
        ignored_prefixes = ("linear1", "linear2", "linear3", "bn6", "bn7", "dp1", "dp2")
        missing = [k for k in incompatible.missing_keys if not k.startswith(ignored_prefixes)]
        unexpected = [k for k in incompatible.unexpected_keys if not k.startswith(ignored_prefixes)]

        if missing or unexpected:
            raise RuntimeError(
                "Checkpoint/model mismatch after loading DGCNN weights. "
                f"Missing keys: {missing[:10]}, Unexpected keys: {unexpected[:10]}"
            )

    @staticmethod
    def _extract_state_dict(checkpoint: Any) -> Dict[str, Tensor]:
        if isinstance(checkpoint, dict):
            for key in ("model_state_dict", "state_dict", "model", "net", "weights"):
                value = checkpoint.get(key)
                if isinstance(value, dict):
                    return value

            if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
                return checkpoint

        raise TypeError(
            "Unsupported checkpoint format for DGCNN. Expected a state dict or one nested under "
            "('model_state_dict', 'state_dict', 'model', 'net', 'weights')."
        )
