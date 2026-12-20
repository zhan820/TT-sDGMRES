"""Reuse the previously audited TT/SIO machinery without module-name clashes."""
import importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('sio_anchor_legacy_engine',
    ROOT/'experiments/tt_m7_comparison_20261114/engine.py')
legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(legacy)
common, core, torch = legacy.common, legacy.core, legacy.torch
np, la = legacy.np, legacy.la
stable_norm, rounder, exact_sum = legacy.stable_norm, legacy.rounder, legacy.exact_sum
make_bounded_sketch = legacy.make_bounded_sketch
apply_operator_chain = legacy.apply_operator_chain
SketchSelectOrthogonalizer = legacy.SketchSelectOrthogonalizer

