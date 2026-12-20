"""Explicit I/O boundaries and timing for the PyTorch notebook replica.

TT operations stay on their torch device. Only small projected problems,
historical dense reference diagnostics, and file/plot output use NumPy.
"""

from contextlib import contextmanager
import os
import time

import runtime_setup as _runtime_setup
import numpy as np
import torch
from threadpoolctl import threadpool_limits as _blas_threadpool_limits

from tt_core import get_tt_device, get_tt_dtype


def as_numpy(value):
    """Cross the device boundary explicitly for reference calculations or I/O."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def savez_compressed(file, *arrays, **named_arrays):
    """Keep the original .npz format, including when TT cores live on CUDA."""
    return np.savez_compressed(
        file, *(as_numpy(value) for value in arrays),
        **{key: as_numpy(value) for key, value in named_arrays.items()},
    )


def tt_perf_counter():
    """Include pending CUDA work in elapsed times, if CUDA was selected."""
    device = get_tt_device()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


@contextmanager
def torch_threadpool_limits(limits=1, **kwargs):
    """Apply the original thread setting to both BLAS and PyTorch, then restore."""
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(int(limits))
        with _blas_threadpool_limits(limits=limits, **kwargs):
            yield
    finally:
        torch.set_num_threads(previous)


def runtime_metadata():
    return {
        'tt_backend': 'pytorch_core_budgeted_fast_kernels_v6',
        'torch': torch.__version__,
        'tt_device': str(get_tt_device()),
        'tt_dtype': str(get_tt_dtype()),
        'torch_threads': torch.get_num_threads(),
        'mkl_threading_layer': os.environ.get('MKL_THREADING_LAYER'),
        'cuda_available': torch.cuda.is_available(),
        'dense_reference_backend': 'NumPy/SciPy float64 CPU',
        'timing_cuda_synchronized': get_tt_device().type == 'cuda',
    }
