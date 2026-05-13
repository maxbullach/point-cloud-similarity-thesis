# Analyse traditioneller und lernbasierter Ähnlichkeitsmaße für 3D Punktwolken

Code accompanying the Bachelor's thesis *Analyse traditioneller und lernbasierter Ähnlichkeitsmaße für 3D Punktwolken* by **Max Bullach** at the Institut für Informationsverarbeitung (TNT), Leibniz Universität Hannover.

- **Advisor:** M. Sc. Mathis Kruse
- **Examiner:** Prof. Dr.-Ing. B. Rosenhahn

## Overview

The thesis compares traditional geometric distance measures and learning-based feature embeddings on 3D point clouds derived from ShapeNet Core v2. Two tasks structure the evaluation:

1. **Retrieval** on ShapeNet Core v2. Meshes are converted to point clouds via uniform surface sampling (≈ 32 000 points), then downsampled to 4 096 points with Farthest Point Sampling. Optional 6-D inputs add interpolated mesh normals. Robustness is assessed under Gaussian jitter, translation, and SO(3) rotation.
2. **Anomaly detection** on the Anomaly-ShapeNet v2 dataset, using 1-nearest-neighbour scoring and per-category AUROC.

Implemented distance measures: Chamfer Distance, Sinkhorn-approximated Earth Mover's Distance, Adaptive Probabilistic Matching Loss (APML), Hausdorff Distance. Implemented learned embeddings: PointNet++ MSG, PointNeXt, DGCNN, Point Transformer.

## Repository layout

```
src/
  config.py            ShapeNet dataset path discovery
  data_loader.py       Mesh and point-cloud I/O
  sampling.py          Uniform surface sampling and FPS
  visualization.py     PyVista-based qualitative rendering
  thesis_style.py      Matplotlib styling shared across plotting scripts
  metrics/
    geometric.py       Chamfer, Sinkhorn EMD, APML, Hausdorff (batched torch)
  models/
    pointnet2.py            PointNet++ wrapper (uses models/PointNet2/)
    pointnext_wrapper.py    PointNeXt wrapper (uses src/external/PointNeXt/)
    dgcnn_wrapper.py        DGCNN wrapper (uses src/external/dgcnn/)
    point_transformer.py    Point Transformer (uses torch_geometric)
  external/
    apml/              Vendored APML implementation (MIT)
experiments/
  01_..58_*.py         Canonical experiment scripts referenced in the thesis
  archive/             Earlier iterations and exploratory scripts, kept for reference
scripts/               Standalone utility scripts
results/               Empty in this release; populated when experiments run
```

## Reproduction

### 1. Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.9 on Ubuntu (WSL2) with CUDA. A GPU is strongly recommended for the learning-based models and for Sinkhorn EMD.

### 2. Data

Download **ShapeNet Core v2** from https://shapenet.org/ and place it under `data/ShapeNet/`, or edit `src/config.py` to point to your location. For anomaly detection, download **Anomaly-ShapeNet v2** and place it under `data/Anomaly-ShapeNet-v2/`.

### 3. External code (not vendored)

Three third-party repositories are required at runtime and must be cloned manually:

```bash
git clone https://github.com/guochengqian/PointNeXt.git    src/external/PointNeXt
git clone https://github.com/AnTao97/dgcnn.pytorch.git     src/external/dgcnn
mkdir -p src/external/point_transformer
```

Point Transformer is consumed through `torch_geometric` directly; the empty directory is kept only because the legacy wrapper checks for it. See `THIRD_PARTY_NOTICES.md` for license details.

### 4. Pretrained weights

The repository does not ship model weights. Download the following checkpoints from their upstream sources and place them as shown:

| Path | Source |
| --- | --- |
| `models/PointNet2/best_model_pointnet2_cls_ssg.pth` | https://github.com/yanx27/Pointnet_Pointnet2_pytorch (ModelNet40 SSG) |
| `models/PointNet2/best_model_pointnet2_cls_msg.pth` | https://github.com/yanx27/Pointnet_Pointnet2_pytorch (ModelNet40 MSG) |
| `models/PointNeXt/pointnext_encoder_only_state_dict.pth` | https://github.com/guochengqian/PointNeXt (ModelNet40 PointNeXt-S, encoder weights) |
| `models/Dgcnn/model.cls.1024.t7` | https://github.com/AnTao97/dgcnn.pytorch (ModelNet40 cls, 1024 points) |

### 5. Run an experiment

```bash
# Geometric retrieval on the final curated set
python experiments/47_classical_retrieval_strict.py

# Anomaly detection on Anomaly-ShapeNet v2
python experiments/57_anomaly_detection_v2.py
```

## AI assistance

The Python code in this repository was written by Max Bullach with assistance from GitHub Copilot. A short attribution comment to that effect appears at the top of each Python file authored as part of this thesis. Third-party code under `src/external/` and `models/PointNet2/` is unchanged from its upstream sources and is governed by the licenses listed in `THIRD_PARTY_NOTICES.md`.

## License

MIT — see `LICENSE`. Third-party components retain their own licenses.
