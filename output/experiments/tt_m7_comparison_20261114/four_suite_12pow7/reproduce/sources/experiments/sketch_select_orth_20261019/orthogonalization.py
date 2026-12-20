"""Sketch-and-select Arnoldi, pinv variant, with actual post-round sketches.

Reference: Guettel and Simunec, SISC 46(4), A2774--A2797 (2024),
doi:10.1137/23M1588007.  The full *small* least-squares coefficients are
computed before retaining their largest entries.  There is no subset refit
(pinv2), physical full-basis Gram scan, or full-basis projection fallback.

The TT adaptation uses one existing adaptive sum-round and sketches its
actual output before normalizing.  The independent auxiliary sketch supplied
here acts on V, not on the outer Drazin image matrix S A**(a+1) V.  A numerical
breakdown below refers only to the auxiliary sketch; it is not a certificate
of physical dependence or convergence.
"""
from __future__ import annotations

import math
import numpy as np
import scipy.linalg as la


class IncrementalSketchQR:
    """Cache a small B=QR, allowing numerically rank-deficient columns.

    QR insertion costs O(s*k).  If thin-QR insertion cannot add a nearly
    dependent column, a small-space Householder QR rebuild provides an
    orthogonal completion.  This does not change or orthogonalize any TT.
    A triangular condition estimate chooses between a triangular solve and
    an SVD minimum-norm solve of R; SVD is never applied to physical vectors.
    """
    def __init__(self):
        self.columns = []
        self.q = None
        self.r = None
        self.rebuilds = 0
        self.svd_solves = 0

    @property
    def matrix(self):
        if not self.columns:
            return np.empty((0, 0), dtype=float)
        return np.column_stack(self.columns)

    def append(self, column):
        column = np.asarray(column, dtype=float).reshape(-1).copy()
        if not column.size or not np.all(np.isfinite(column)):
            raise FloatingPointError('Invalid auxiliary sketch column')
        if self.columns and column.shape != self.columns[0].shape:
            raise ValueError('Auxiliary sketch changed its output dimension')
        if len(self.columns)>=column.size:
            # Once Q is square, augment R by Q^T b. The original solver
            # already uses a minimum-norm SVD solve for a rectangular R.
            self.r=np.column_stack((self.r,self.q.T@column))
            self.columns.append(column)
            return
        if not self.columns:
            q, r = la.qr(column[:, None], mode='economic', check_finite=False)
        else:
            try:
                q, r = la.qr_insert(self.q, self.r, column, len(self.columns),
                                    which='col', check_finite=False)
            except la.LinAlgError:
                q, r = la.qr(np.column_stack(self.columns + [column]),
                             mode='economic', check_finite=False)
                self.rebuilds += 1
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(r)):
            raise FloatingPointError('Nonfinite auxiliary QR factorization')
        self.columns.append(column)
        self.q, self.r = q, r

    def solve(self, target):
        if not self.columns:
            raise ValueError('Cannot solve before initializing the sketch basis')
        target = np.asarray(target, dtype=float).reshape(-1)
        if target.shape != self.columns[0].shape:
            raise ValueError('Auxiliary target and basis dimensions differ')
        if not np.all(np.isfinite(target)):
            raise FloatingPointError('Nonfinite auxiliary least-squares target')
        rows, count = target.size, len(self.columns)
        cutoff = max(rows, count) * np.finfo(float).eps
        rhs = self.q.T @ target
        reciprocal = 0.0
        if self.r.shape == (count, count):
            anorm = float(la.norm(self.r, 1, check_finite=False))
            if anorm > 0:
                # An upper triangular R already is a valid LU factorization
                # with L=I. GECON avoids an O(k**3) SVD at every normal step.
                gecon = la.get_lapack_funcs('gecon', (self.r,))
                reciprocal, flag = gecon(self.r, anorm, norm='1')
                if flag != 0 or not math.isfinite(reciprocal):
                    raise FloatingPointError('Invalid triangular condition estimate')
        # The extra sqrt(k) makes the 1-norm screening conservative relative
        # to the 2-norm SVD cutoff. This estimate is not a basis-condition gate.
        use_svd = reciprocal <= math.sqrt(count) * cutoff
        if use_svd:
            coeff, _, rank, singular = la.lstsq(
                self.r, rhs, cond=cutoff, lapack_driver='gelsd', check_finite=False)
            self.svd_solves += 1
            method = 'svd_minimum_norm'
        else:
            coeff = la.solve_triangular(self.r, rhs, check_finite=False)
            rank, method = count, 'incremental_qr'
        if not np.all(np.isfinite(coeff)):
            raise FloatingPointError('Nonfinite auxiliary least-squares coefficients')
        return coeff, dict(ls_method=method, numerical_ls_rank=int(rank),
                           ls_rank_deficient=bool(rank < count),
                           r_reciprocal_condition_estimate=float(reciprocal),
                           ls_svd_cutoff=float(cutoff))


def candidate_indices(j, p, seed):
    import numpy as np
    if not p or j <= p:
        return list(range(j))
    prefix=np.random.default_rng([seed,j]).permutation(j-2)[:p-2]
    return sorted(prefix.tolist())+[j-2,j-1]

class SampledSketchQR(IncrementalSketchQR):
    def __init__(self,p,seed):
        super().__init__()
        self.p,self.seed=p,seed
        self.draws=[]

    def append(self,column):
        if not self.p or len(self.columns)<self.p:
            return super().append(column)
        column=np.asarray(column,dtype=float).reshape(-1).copy()
        if column.shape!=self.columns[0].shape or not np.all(np.isfinite(column)):
            raise ValueError('Bad auxiliary column')
        self.columns.append(column)

    def solve(self,target):
        j=len(self.columns)
        if not self.p or j<=self.p:
            self.draws.append(None)
            return super().solve(target)
        ids=candidate_indices(j,self.p,self.seed)
        self.draws.append(ids)
        tmp=IncrementalSketchQR()
        tmp.columns=[self.columns[i] for i in ids]
        tmp.q,tmp.r=la.qr(np.column_stack(tmp.columns),mode='economic',check_finite=False)
        return tmp.solve(target)

class SketchSelectOrthogonalizer:
    """Full sketch LS, largest-q coefficients, one adaptive TT sum-round.

    initialize(g, timer) returns g / ||Theta g||. Each subsequent call uses
    exactly two new sketch applications: Theta Av and Theta Round(Av-V_J c_J).
    Scaling a freshly evaluated sketch by the same normalization as its TT
    stores the actual rounded direction, with no unrounded algebraic update.
    """
    def __init__(self, common, sketch, budget=2, p=0, sample_seed=None):
        if isinstance(budget, bool) or int(budget) != budget or budget < 1:
            raise ValueError('Selection budget must be a positive integer')
        self.common, self.sketch, self.budget = common, sketch, int(budget)
        self.cache = SampledSketchQR(p,sample_seed)
        self.sketch_columns = self.cache.columns
        self.steps, self.basis = [], []
        self.metadata = dict(
            method='sketch_select_pinv', budget=self.budget,
            reference_doi='10.1137/23M1588007',
            normalization='auxiliary_sketch_norm',
            coefficient_rule='full_small_LS_then_top_magnitudes_without_refit',
            sketch_refresh='actual_post_round_direction_then_linear_scaling',
            global_tt_inner_scans=0, global_projection_fallbacks=0,
            initialization_sketch_applies=1, sketch_applies_per_extension=2,
            condition_number_acceptance_gate=False)

    @property
    def B(self):
        return self.cache.matrix

    def _apply(self, vector, timer):
        def apply():
            answer = self.sketch.apply(vector)
            if hasattr(self.common, '_as_numpy'):
                answer = self.common._as_numpy(answer)
            elif hasattr(answer, 'detach'):
                answer = answer.detach().cpu().numpy()
            answer = np.asarray(answer, dtype=float).reshape(-1)
            if not np.all(np.isfinite(answer)):
                raise FloatingPointError('Nonfinite auxiliary sketch')
            return answer
        return timer.call('selection_sketch', apply)

    def initialize(self, vector, timer):
        if self.basis:
            raise ValueError('Orthogonalizer is already initialized; create a fresh instance')
        column = self._apply(vector, timer)
        norm = float(la.norm(column, check_finite=False))
        if norm <= 0 or not math.isfinite(norm) or not math.isfinite(1.0/norm):
            raise FloatingPointError('Initial vector has zero/nonfinite auxiliary sketch norm')
        normalized = vector.scaled(1.0/norm)
        timer.call('selection_small', self.cache.append, column/norm)
        self.basis = [normalized]
        self.metadata['initial_sketch_norm'] = norm
        return normalized

    def __call__(self, av, basis, rounder, eps, style, timer):
        if style != 'pure_rr':
            raise ValueError('Sketch-and-select uses the one-sum-round pure_rr path')
        if not self.basis or len(basis) != len(self.cache.columns):
            raise ValueError('Initialize and preserve the auxiliary basis cache')
        if any(old is not stored for old, stored in zip(basis, self.basis)):
            raise ValueError('Stored basis changed without updating its actual sketches')
        info = dict(k=len(basis), selected_indices=[], selected_coefficients=[],
                    correction_terms=[], round_calls=0, status='candidate')
        self.steps.append(info)
        target = self._apply(av, timer)
        raw_norm = float(la.norm(target, check_finite=False))
        if not math.isfinite(raw_norm):
            raise FloatingPointError('Nonfinite raw auxiliary sketch norm')
        info['raw_sketch_norm'] = raw_norm
        if raw_norm == 0:
            info['status'] = 'zero_raw_sketch'
            return None, 0.0
        coeff, diagnostic = timer.call('selection_small', self.cache.solve, target)
        info.update(diagnostic)

        def select():
            # Stable tie-breaking makes repeated runs and exact zero ties deterministic.
            ids = np.argsort(-np.abs(coeff), kind='stable')[:min(self.budget, len(basis))]
            selected = coeff[ids].copy()
            candidates = self.cache.draws[-1]
            if candidates is not None:
                ids = np.asarray(candidates, dtype=int)[ids]
            correction = np.column_stack([self.cache.columns[i] for i in ids]) @ selected
            return ids, selected, float(la.norm(correction, check_finite=False))
        ids, selected, correction_norm = timer.call('selection_small', select)
        coefficient_norm = float(la.norm(coeff, check_finite=False))
        if not math.isfinite(correction_norm) or not math.isfinite(coefficient_norm):
            raise FloatingPointError('Auxiliary correction magnitude overflowed')
        info.update(selected_indices=[int(i) for i in ids],
                    selected_coefficients=[float(c) for c in selected],
                    full_coefficient_norm=coefficient_norm,
                    correction_terms=[len(ids)], correction_sketch_norm=correction_norm)
        w = timer.call('round', rounder.sum_round,
                       [av]+[basis[int(i)] for i in ids],
                       [1.0]+[-float(c) for c in selected], eps)
        info['round_calls'] = 1
        actual = self._apply(w, timer)
        norm = float(la.norm(actual, check_finite=False))
        if not math.isfinite(norm):
            raise FloatingPointError('Nonfinite rounded auxiliary sketch norm')
        threshold = 100*np.finfo(float).eps*max(raw_norm, correction_norm)
        info.update(post_round_sketch_norm=norm, breakdown_threshold=threshold)
        if norm <= threshold:
            info['status'] = 'post_round_sketch_breakdown'
            return None, norm
        if not math.isfinite(1.0/norm):
            raise FloatingPointError('Auxiliary normalization would overflow')
        normalized = w.scaled(1.0/norm)
        timer.call('selection_small', self.cache.append, actual/norm)
        self.basis.append(normalized)
        info.update(status='accepted', qr_rebuilds=self.cache.rebuilds,
                    total_svd_solves=self.cache.svd_solves)
        return normalized, norm
