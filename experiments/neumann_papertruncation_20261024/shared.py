"""Pinned source arithmetic and the existing TTStack implementation."""
from __future__ import annotations
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "experiments/paper_figure5_python_sourceport_20261024"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import source_tt as core
from source_algorithms import STTA, Sample, add_tt


def __getattr__(name):
    # Neumann DGMRES/STTA only needs the tensor arithmetic. Preserve the AMEn
    # export for old comparisons without loading its optional dependencies here.
    if name == 'amen_source':
        import importlib
        module = importlib.import_module('amen_source')
        globals()[name] = module
        return module
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')

torch.set_num_threads(1)

def write_json(path, value):
    import json
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding="utf-8")
