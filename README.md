# 3D Semantic Segmentation of Sulcus Acusticus: PN++ vs. PTv3

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)
[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://www.python.org/)
![Environment](https://img.shields.io/badge/env-conda-yellow)

This repository contains the official implementation for the 3D semantic segmentation of the sulcus acusticus, comparing PointNet++ (MSG) and Point Transformer V3 (PTv3). Optimized for high-throughput biological screening on NVIDIA Hopper (H100) architecture.

## 🔬 Project Overview

The sulcus acusticus is a complex morphological groove on fish otoliths. Automating its segmentation in 3D is a challenge due to its thin geometry and high class imbalance.

### Key Technical Contributions

- **Hybrid Attention (PTV3)**: Combines Local k-NN Attention for fine geometric details with Global FlashAttention-2 for spatial context.
- **Hierarchical MSG (PN++)**: Implements Multi-Scale Grouping to remain robust under varying point densities.
- **Hopper Optimization**: Full leverage of TensorFloat-32 (TF32), BFloat16 (BF16) Mixed Precision, and FlashAttention kernels.
- **Advanced 3D Augmentation**: Stochastic SO(3) rotations, dynamic scaling, and Gaussian jittering to ensure absolute geometric invariance.

## 🚀 Deep Learning Features

### Optimized Data Pipeline

- **Persistent Caching System**: Automated pre-computation of KD-Tree based labels saved in `.npy` format to bypass expensive CPU spatial indexing during restarts.
- **On-the-fly Augmentation**: Heavy geometric transformations processed in parallel on CPU while the H100 processes the previous batch.

### Robust Training Strategy

- **Combined Loss**: L<sub>total</sub> = Focal Loss (γ=2.0) + Dice Loss.
- **Numerical Stability**: Implementation of gradient norm clipping and `torch.clamp` on distance matrices to prevent divergence.
- **Mixed Precision**: Utilizing `torch.amp` with `bfloat16` for maximum throughput on H100 Tensor Cores.

## 💻 Hardware Requirements

| Component | Specification |
|-----------|---------------|
| GPU | NVIDIA H100 (80GB/96GB) |
| CUDA | 12.1+ |
| Memory | 128GB RAM (for large `.npy` cache handling) |
| Precision | Native BF16 & TF32 support required |

## System requirements

* **Python:** `3.10.12` (or higher)
* **Environment manager:** `conda`

## 🛠️ Usage

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Dataset Setup

Organize your data as follows (all in .ply format):
```
data/
├── ply_mul_bar/  # Full otolith meshes of red mullets (available at https://doi.org/10.17882/106566)
├── sulcus/       # Ground-truth sulcus meshes
├── val_sp/       # Full otolith meshes of 21 others species, but rexcluding the species Zeus faber, add broken Mullus barbatus instead (available at https://doi.org/10.17882/99980)
└── val_sulcus/   # Ground-truth sulcus meshes of 21 others species
```

**Note**: The first run will automatically generate a `./data_cache` folder for fast subsequent loading.

### 3. Execution

- **Clone the project:**
```bash
git clone [https://github.com/ton-pseudo/mon-projet.git](https://github.com/AndrialovanirinaN/3d_pc_sulcus.git)
cd 3d_pc_sulcus
```

- **Train PTv3**: `python ptv3.py`
- **Train PointNet++**: `python pn2.py`
- **Run Benchmark**: `python compare_model.py`

## 📊 Benchmarking & Visualization

The `compare_model.py` script generates a detailed performance report and 3D visual analysis:

- **mIoU & Latency**: Detailed CSV export including `Delta_IoU` and inference time in milliseconds.
- **Error Analysis (3D PLY)**:
  - **Green**: True Positives (Accurate Detection)
  - **Red**: False Positives (Hallucinations)
  - **Blue**: False Negatives (Missed Regions)
  - **Grey**: Correct Background

| Metric | PointNet++ (MSG) | Point Transformer V3 |
|--------|------------------|---------------------|
| Inference Latency | ~1.0s | ~0.06s (16x faster) |
| Training Speedup | baseline | 4.1x |
| mIoU Stability | Moderate | High / Robust |

## 📝 Acknowledgements

This project is supported by CPER CornelIA (2021-2027) and the Ifsea University Research School. Computing resources provided by the CALCULCO platform.

## 📄 License

This project is released under the **MIT License**.

```
MIT License

Copyright © 2025 Nicolas Andrialovanirina, Emilie Poisson Caillault, Kélig Mahé

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 📬 Contact & Contributions

**Project Team:**
- Nicolas Andrialovanirina
- Emilie Poisson Caillault
- Kélig Mahé

### Get in Touch

- 📧 Email: [nicolasandrialova@gmail.com](mailto:nicolasandrialova@gmail.com)
- 🐙 GitHub: [@AndrialovanirinaN](https://github.com/AndrialovanirinaN)