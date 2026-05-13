# This file was written by Max Bullach with assistance from GitHub Copilot.

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class PointNeXtWrapper(nn.Module):
    """PointNeXt-S encoder wrapper that returns global latent features."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        config_path: Optional[str] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self._project_root = Path(__file__).resolve().parents[2]
        self._pointnext_root = self._project_root / "src" / "external" / "PointNeXt"
        self._openpoints_dir = self._pointnext_root / "openpoints"
        if config_path is not None:
            resolved_config = Path(config_path)
            if not resolved_config.is_absolute():
                resolved_config = self._project_root / resolved_config
            self._config_path = resolved_config
        else:
            self._config_path = (
                self._pointnext_root / "cfgs" / "modelnet40ply2048" / "pointnext-s.yaml"
            )
        if not self._config_path.exists():
            raise FileNotFoundError(f"PointNeXt config not found: {self._config_path}")

        self._setup_pointnext_imports()
        self._validate_openpoints_dir()
        build_model_from_cfg, easy_config_cls = self._import_openpoints_dependencies()

        self.checkpoint_path = self._resolve_checkpoint_path(checkpoint_path)
        checkpoint = torch.load(
            str(self.checkpoint_path), map_location="cpu", weights_only=False
        )
        checkpoint_state = self._extract_state_dict(checkpoint)

        cfg = easy_config_cls()
        cfg.load(str(self._config_path), recursive=True)
        self._align_encoder_width_with_checkpoint(cfg, checkpoint_state)
        self.model = build_model_from_cfg(cfg.model)
        self.model.to(self.device)
        self._load_checkpoint(self.checkpoint_path)

        self._strip_classifier_head()
        self.model.eval()

        # Use a safe default and update this after the first forward pass.
        self._output_dim = 1024

    @property
    def output_dim(self) -> int:
        return int(self._output_dim)

    def encode(self, points: Tensor) -> Tensor:
        return self.forward(points)

    def forward(self, points: Tensor) -> Tensor:
        """Encode batched points with shape (B, N, 3) into (B, D) features."""
        points = self._validate_and_prepare_input(points)

        with torch.no_grad():
            features = self._forward_encoder(points)

        if features.ndim != 2:
            raise RuntimeError(
                f"Expected encoder output shape (B, D), got {tuple(features.shape)}"
            )

        self._output_dim = int(features.shape[-1])
        return features

    def get_features(self, cloud: Tensor | np.ndarray) -> np.ndarray:
        """Extract feature vector for a single cloud with shape (N, 3)."""
        features = self.forward(cloud)
        if features.shape[0] != 1:
            raise ValueError(
                f"Expected a single cloud shaped (N, 3), got batch shape {tuple(features.shape)}"
            )
        return features[0].detach().cpu().numpy()

    def get_batch_features(
        self, clouds: Tensor | np.ndarray | list, batch_size: int = 32
    ) -> Tensor:
        """Extract embeddings for a batch of clouds with shape (B, N, 3)."""
        if isinstance(clouds, list):
            clouds = np.array(clouds)

        if isinstance(clouds, np.ndarray):
            clouds = torch.from_numpy(clouds)
        elif not isinstance(clouds, torch.Tensor):
            clouds = torch.as_tensor(clouds)

        if clouds.ndim != 3:
            raise ValueError(
                f"Expected batched clouds with 3 dimensions, got shape {tuple(clouds.shape)}"
            )

        embeddings = []
        total = int(clouds.shape[0])
        for start in range(0, total, batch_size):
            batch = clouds[start : start + batch_size]
            embeddings.append(self.forward(batch))

        return torch.cat(embeddings, dim=0)

    def compute_similarity(self, cloud_a: Tensor | np.ndarray, cloud_b: Tensor | np.ndarray) -> float:
        """Compute cosine similarity between two point clouds."""
        feat_a = self.forward(cloud_a).view(1, -1)
        feat_b = self.forward(cloud_b).view(1, -1)
        return float(F.cosine_similarity(feat_a, feat_b, dim=1).item())

    def compute_distance(self, cloud_a: Tensor | np.ndarray, cloud_b: Tensor | np.ndarray) -> float:
        """Compute cosine distance (1 - cosine similarity)."""
        return 1.0 - self.compute_similarity(cloud_a, cloud_b)

    def compute_distance_matrix(
        self, clouds: Tensor | np.ndarray | list, batch_size: int = 32
    ) -> np.ndarray:
        """Compute pairwise cosine distance matrix for a cloud batch."""
        embeddings = self.get_batch_features(clouds, batch_size=batch_size)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        sim_matrix = torch.mm(embeddings, embeddings.t())
        dist_matrix = 1.0 - sim_matrix
        dist_matrix = torch.clamp(dist_matrix, min=0.0, max=2.0)
        return dist_matrix.detach().cpu().numpy()

    def _setup_pointnext_imports(self) -> None:
        root_str = str(self._pointnext_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

    def _validate_openpoints_dir(self) -> None:
        if not self._openpoints_dir.exists() or not self._openpoints_dir.is_dir():
            raise FileNotFoundError(
                f"PointNeXt dependency missing: expected directory {self._openpoints_dir}"
            )

        has_real_content = any(
            child.name != ".git" and not child.name.startswith(".")
            for child in self._openpoints_dir.iterdir()
        )
        if not has_real_content:
            raise RuntimeError(
                "PointNeXt openpoints directory is empty. Initialize submodules or ensure "
                "src/external/PointNeXt/openpoints is populated before using PointNeXtWrapper."
            )

    def _import_openpoints_dependencies(self):
        try:
            from openpoints.models import build_model_from_cfg  # type: ignore[import-not-found]
            from openpoints.utils import EasyConfig  # type: ignore[import-not-found]
        except Exception as exc:  # pragma: no cover - import errors are environment-specific.
            raise ImportError(
                "Failed to import openpoints from src/external/PointNeXt. "
                "Ensure PointNeXt dependencies are installed and openpoints is initialized."
            ) from exc

        return build_model_from_cfg, EasyConfig

    def _resolve_checkpoint_path(self, checkpoint_path: Optional[str]) -> Path:
        if checkpoint_path is not None:
            candidate = Path(checkpoint_path)
            if not candidate.is_absolute():
                candidate = self._project_root / candidate
            if not candidate.exists():
                raise FileNotFoundError(f"Checkpoint not found: {candidate}")
            return candidate

        pattern = str(self._project_root / "models" / "PointNeXt" / "**" / "*_ckpt_best.pth")
        matches = sorted(
            self._project_root.glob("models/PointNeXt/**/*_ckpt_best.pth"),
            key=lambda path: (path.stat().st_mtime, str(path)),
            reverse=True,
        )
        if not matches:
            raise FileNotFoundError(
                "No PointNeXt checkpoint found. Looked for pattern "
                f"{pattern}. Pass checkpoint_path explicitly."
            )
        return matches[0]

    def _load_checkpoint(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(
            str(checkpoint_path), map_location=self.device, weights_only=False
        )
        state_dict = self._extract_state_dict(checkpoint)

        cleaned_state_dict = {}
        for key, value in state_dict.items():
            normalized = key
            for prefix in ("module.", "model.", "base_model."):
                if normalized.startswith(prefix):
                    normalized = normalized[len(prefix):]
            cleaned_state_dict[normalized] = value

        incompatible = self.model.load_state_dict(cleaned_state_dict, strict=False)
        if not any(key.startswith("encoder.") for key in cleaned_state_dict):
            raise RuntimeError(
                "Loaded checkpoint does not contain encoder weights. "
                "Expected keys prefixed with 'encoder.'."
            )

        ignored_prefixes = ("prediction.", "cls_head.", "head.", "classifier.")
        blocking_missing = [
            key for key in incompatible.missing_keys if not key.startswith(ignored_prefixes)
        ]
        blocking_unexpected = [
            key for key in incompatible.unexpected_keys if not key.startswith(ignored_prefixes)
        ]
        if blocking_missing or blocking_unexpected:
            raise RuntimeError(
                "Checkpoint/model mismatch after loading PointNeXt weights. "
                f"Missing keys: {blocking_missing[:10]}, "
                f"Unexpected keys: {blocking_unexpected[:10]}"
            )

    @staticmethod
    def _extract_state_dict(checkpoint: Any) -> Dict[str, Any]:
        if not isinstance(checkpoint, dict):
            raise TypeError(
                f"Unsupported checkpoint format: expected dict, got {type(checkpoint)}"
            )

        # Common checkpoint formats across OpenPoints/PointNeXt exports.
        for key in ("model_state_dict", "state_dict", "model", "net", "weights"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value

        # Some exports are plain state dicts at top level.
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint

        raise TypeError(
            "Unsupported checkpoint format: could not find a state-dict key in "
            "('model_state_dict', 'state_dict', 'model', 'net', 'weights')."
        )

    def _align_encoder_width_with_checkpoint(self, cfg: Any, state_dict: Dict[str, Any]) -> None:
        target_keys = (
            "encoder.encoder.0.0.convs.0.0.weight",
            "module.encoder.encoder.0.0.convs.0.0.weight",
            "model.encoder.encoder.0.0.convs.0.0.weight",
        )

        first_conv = None
        for key in target_keys:
            if key in state_dict:
                first_conv = state_dict[key]
                break

        if first_conv is None:
            return

        inferred_width = int(first_conv.shape[0])
        current_width = int(getattr(cfg.model.encoder_args, "width", inferred_width))
        if inferred_width != current_width:
            warnings.warn(
                "PointNeXt config width does not match checkpoint. "
                f"Using width={inferred_width} inferred from checkpoint instead of {current_width}.",
                RuntimeWarning,
                stacklevel=2,
            )
            cfg.model.encoder_args.width = inferred_width

    def _strip_classifier_head(self) -> None:
        for attr_name in ("prediction", "cls_head", "head", "classifier"):
            if hasattr(self.model, attr_name):
                setattr(self.model, attr_name, nn.Identity())

    def _forward_encoder(self, points: Tensor) -> Tensor:
        points = points.to(self.device)

        encoder = getattr(self.model, "encoder", None)
        if encoder is not None and hasattr(encoder, "forward_cls_feat"):
            return encoder.forward_cls_feat(points)

        if hasattr(self.model, "forward_cls_feat"):
            return self.model.forward_cls_feat(points)

        # With head replaced by Identity, full model forward should emit latent features.
        encoded = self.model(points)
        if isinstance(encoded, (tuple, list)):
            encoded = encoded[0]
        if encoded.ndim == 3:
            encoded = encoded.squeeze(-1)
        return encoded

    def _validate_and_prepare_input(self, points: Tensor) -> Tensor:
        if not isinstance(points, torch.Tensor):
            points = torch.as_tensor(points)

        points = points.float()

        if points.ndim == 2:
            if points.shape[-1] != 3:
                raise ValueError(
                    f"Expected single-cloud shape (N, 3), got {tuple(points.shape)}"
                )
            points = points.unsqueeze(0)

        if points.ndim != 3:
            raise ValueError(
                f"Expected input shape (B, N, 3) or (B, 3, N), got {tuple(points.shape)}"
            )

        if points.shape[-1] == 3:
            return points
        if points.shape[1] == 3:
            return points.transpose(1, 2).contiguous()

        raise ValueError(
            f"Expected final or channel dimension to be 3, got {tuple(points.shape)}"
        )
