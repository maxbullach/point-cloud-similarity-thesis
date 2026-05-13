# Third-Party Notices

This project incorporates third-party software listed below. Each component is used under its respective license; original copyright notices are preserved in the upstream files and are not duplicated here.

## Vendored under `src/external/`

### APML — Adaptive Probabilistic Matching Loss

- Upstream: https://github.com/sharifipour-sasan/APML
- License: MIT
- Copyright (c) 2025 Sasan Sharifipour, Constantino Álvarez Casado, Miguel Bordallo López
- Integration: provides `AdaptiveProbabilisticMatchingLoss`, imported by `src/metrics/geometric.py`. The original `LICENSE`, `README.md`, and `CITATION.cff` files are retained under `src/external/apml/`. The vendored copy is kept verbatim; only the upstream `.git/` directory has been removed.

## Vendored under `models/`

### PointNet / PointNet++ PyTorch implementation (yanx27)

- Upstream: https://github.com/yanx27/Pointnet_Pointnet2_pytorch
- License: MIT
- Files: `models/PointNet2/pointnet2_cls_ssg.py`, `models/PointNet2/pointnet2_cls_msg.py`, `models/PointNet2/pointnet2_utils.py`
- Integration: invoked by `src/models/pointnet2.py`. Files are unmodified from upstream.

## Required as external clones (not bundled, gitignored)

### PointNeXt (Guocheng Qian et al., NeurIPS 2022)

- Upstream: https://github.com/guochengqian/PointNeXt
- License: Apache 2.0
- Expected location: `src/external/PointNeXt/`
- Integration: `src/models/pointnext_wrapper.py` imports the `openpoints` package from this tree.

### DGCNN (PyTorch port by AnTao97)

- Upstream: https://github.com/AnTao97/dgcnn.pytorch
- License: MIT
- Expected location: `src/external/dgcnn/`
- Integration: `src/models/dgcnn_wrapper.py` loads `DGCNN_cls` from `model.py` in this tree.

### Point Transformer

- Consumed via the `torch_geometric` Python package (`torch_geometric.nn.PointTransformerConv`).
- Upstream: https://github.com/pyg-team/pytorch_geometric
- License: MIT
- Integration: `src/models/point_transformer.py`. The empty directory `src/external/point_transformer/` is retained only as a placeholder expected by the legacy wrapper.

## Pretrained weights

Pretrained checkpoint files are not redistributed in this repository. See the README for download locations and target paths.

## Python dependencies

A list of runtime dependencies is provided in `requirements.txt`. Major Python packages used and their licenses:

- PyTorch — BSD 3-Clause
- NumPy, SciPy, scikit-learn, pandas — BSD 3-Clause
- trimesh — MIT
- Open3D — MIT
- PyVista — MIT
- Matplotlib — Matplotlib license (BSD-style)
- tqdm — MIT / MPL 2.0
- torch-geometric — MIT
