"""Independent small-matrix checks for same-sample terminal LS scans."""
import numpy as np
import pytest

from . import accuracy_ls_scan as scan
from . import accuracy_solver_v2 as original
from .test_paper_kr_solver import config, dense_problem, dense_vector
from experiments.neumann_large_pc_20261029.tt_problem import Evaluator


def _config(**changes):
    c = config(maxit=3, rows=16, orth_window=1, target=1e-14,
               round_eps=1e-15, update_eps=1e-15, stta_rank=9,
               stta_oversampling=4, terminal_ls_scan_rconds=[None, 1e-14, 1e-2],
               accept_metric='transformed_relative_residual')
    c.update(changes)
    return c


def test_terminal_candidates_share_maps_and_live_samples(monkeypatch, tmp_path):
    stores, recovery_maps, evaluated_closed = [], [], []
    real_store = scan.StreamingSolution
    real_evaluate = Evaluator.__call__

    class Store(real_store):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            stores.append(self)
            self.map_snapshot = [g.clone() for g in self.stream.y+self.stream.z]

        def recover(self, *args, **kwargs):
            assert self.stats['captures'] == 3
            recovery_maps.append([g.data_ptr() for g in self.stream.y+self.stream.z])
            assert all(np.array_equal(g.numpy(), old.numpy())
                       for g, old in zip(self.stream.y+self.stream.z, self.map_snapshot))
            assert not self._closed
            return super().recover(*args, **kwargs)

    def evaluate(self, value):
        evaluated_closed.append(stores[-1]._closed if stores else None)
        return real_evaluate(self, value)

    monkeypatch.setattr(scan, 'StreamingSolution', Store)
    monkeypatch.setattr(Evaluator, '__call__', evaluate)
    c = _config(_stta_spill_dir=str(tmp_path/'samples'))
    p, _, _ = dense_problem(c)
    result = scan.solve_ls_scan(p, c)
    s = result['summary']
    assert s['failure'] is None
    assert s['terminal_ls_scan_complete']
    assert len(s['terminal_ls_scan']) == 3
    assert len(recovery_maps) == 3
    assert all(pointers == recovery_maps[0] for pointers in recovery_maps)
    assert evaluated_closed == [None, False, False, False]
    assert s['statistics']['solution_recovery']['closed']
    assert list((tmp_path/'samples').iterdir()) == []


def test_original_path_and_dense_candidate_metrics_are_preserved():
    c = _config()
    p, a, b = dense_problem(c)
    base = original.solve_accuracy(p, c)
    result = scan.solve_ls_scan(p, c)
    assert result['summary']['failure'] is None
    for old, new in zip(base['history'][:-1], result['history'][:-1]):
        assert old['model_relative_residual'] == new['model_relative_residual']
    # Independently construct the fixed KR matrix and original ell=1 basis.
    sketch = scan.make_kr_sketch((3, 3), c['rows'], 1000+c['seed'], 16*1024**2)
    f1, f2 = (f.numpy() for f in sketch.factors)
    s = np.einsum('si,sj->sij', f1, f2).reshape(c['rows'], -1)*sketch.scale
    g = a @ b
    v = g/np.linalg.norm(g)
    vectors = []
    for _ in range(c['maxit']):
        vectors.append(v)
        raw = a @ v
        w = raw - (v @ raw)*v
        v = w/np.linalg.norm(w)
    basis = np.column_stack(vectors)
    matrix, rhs = s @ a @ a @ basis, s @ g
    scores = []
    for item in result['summary']['terminal_ls_scan']:
        threshold = item['relative_svd_cutoff']
        # Every singular direction here is well resolved for the two near-zero
        # thresholds; the stronger threshold is an explicit regularized solve.
        weights, _, _, _ = np.linalg.lstsq(matrix, rhs, rcond=threshold)
        expected_x = basis @ weights
        rho = np.linalg.norm(a @ (b-a @ expected_x))/np.linalg.norm(g)
        scores.append(item['metrics']['transformed_relative_residual'])
        np.testing.assert_allclose(scores[-1], rho, rtol=2e-9, atol=2e-12)
    actual_x = dense_vector(result['solution'])
    np.testing.assert_allclose(result['summary']['final_metrics']['transformed_relative_residual'],
        np.linalg.norm(a @ (b-a @ actual_x))/np.linalg.norm(g), rtol=1e-10, atol=2e-13)
    selected = result['summary']['selected_terminal_ls_scan_index']
    assert scores[selected] == min(scores)
    assert result['history'][-1]['model_relative_residual'] == \
        result['summary']['terminal_ls_scan'][selected]['model_relative_residual']


@pytest.mark.parametrize('thresholds', [[], [None, None], [1e-5, 1e-5], [-1], [1], [True]])
def test_scan_thresholds_are_validated(thresholds):
    c = _config(terminal_ls_scan_rconds=thresholds)
    p, _, _ = dense_problem(c)
    with pytest.raises(ValueError):
        scan.solve_ls_scan(p, c)
