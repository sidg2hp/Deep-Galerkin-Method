"""
Device management utilities for the DGM project.

Automatically detects CUDA availability and provides a unified
device object for all tensors and models.

Reference: Training section (Section 3) of arXiv:1708.07469v5
specifies GPU-accelerated training. We target NVIDIA RTX 3050
with CUDA 12.x.
"""

import torch


def get_device() -> torch.device:
    """
    Returns the best available device (CUDA GPU or CPU).

    On first call, prints GPU information if CUDA is available.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        print(f"[DGM] Using GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("[DGM] CUDA not available — using CPU")
    return device
