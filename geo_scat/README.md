# `geo_scat`

Geometric scattering utilities and GNN layers, built on PyTorch, PyTorch Geometric, and torch-sparse.

## Purpose

This module provides:
- graph diffusion operator construction (especially lazy random walk operators);
- multi-order geometric scattering transforms for node and graph features;
- neural network layers that integrate scattering-style representations;
- scale-selection utilities for diffusion wavelets.

## Contents

- `utils.py`: core scattering helpers and graph/diffusion matrix utilities.
- `layers.py`: learnable model components (MLPs, scattering layers, and related modules).
- `scales.py`: InfoGain algorithm utilities for selecting diffusion wavelet scales with KL divergence.

## Typical Use

Most workflows start by constructing a diffusion operator and then applying scattering utilities:

```python
from geo_scat import get_sparse_lrw_diffusion_operator, multiorder_scatter
```

Use `layers.py` when building trainable architectures, and use `scales.py` when selecting diffusion scales using the InfoGain Wavelets algorithm.
