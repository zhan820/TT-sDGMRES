"""Avoid two Intel OpenMP runtimes in this Windows Anaconda environment.

Set MKL's sequential threading layer before importing numerical libraries.
This is process-local, respects an explicit user setting, and does not enable
the unsafe KMP_DUPLICATE_LIB_OK override. PyTorch's own threads remain managed
by TT_THREADS / torch_threadpool_limits. Restart an already-used notebook
kernel if its MKL/OpenMP libraries were initialized before this module ran.
"""

import os
import sys

if sys.platform == 'win32':
    os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
