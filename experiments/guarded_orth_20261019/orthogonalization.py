"""Selective incomplete GS with an actual post-round Gram conditioning gate.

The candidate always gets the pure-RR latest-vector correction first. Cached
TT inner products describe the *stored* basis. Additional directions are
chosen in small coefficient space, then subtracted by one adaptive RR sum.
Global projection is a disclosed fallback, not claimed to be incomplete.
"""
from __future__ import annotations

import math
import numpy as np
import scipy.linalg as la


def append_gram(g, overlaps, norm2):
    k = len(overlaps)
    a = np.empty((k+1, k+1))
    a[:k, :k] = g
    a[k, :k] = a[:k, k] = overlaps
    a[k, k] = norm2
    return a


def gram_condition(g):
    ev = la.eigvalsh(g, check_finite=False)
    if ev[0] <= 0:
        return float('inf')
    return float(np.sqrt(ev[-1]/ev[0]))


def choose_subset(g, b, max_terms, target, overlap_target, mandatory=None):
    """Greedy residual correlations, testing predicted *global* condition.

    Input candidate has norm one. Each selected-set coefficient solve uses
    G[J,J], because the previously accepted vectors are not orthonormal.
    This prediction is used only for choosing work, never for acceptance.
    """
    picked, coeff = [], np.empty(0)
    remainder = b.copy()
    projection2 = float(b @ la.solve(g,b,assume_a='pos',check_finite=False))
    for _ in range(min(max_terms, len(b))):
        scores = abs(remainder).copy()
        if picked:
            cross = g[:,picked]
            solved = la.solve(g[np.ix_(picked,picked)],cross.T,
                              assume_a='pos',check_finite=False)
            residual_norm2 = np.diag(g)-np.sum(cross*solved.T,axis=1)
            scores /= np.sqrt(np.maximum(residual_norm2,1e-15))
            scores[picked] = -1
        picked.append(int(mandatory) if not picked and mandatory is not None else int(np.argmax(scores)))
        jj = np.ix_(picked, picked)
        coeff = la.solve(g[jj], b[picked], assume_a='pos', check_finite=False)
        remainder = b - g[:, picked] @ coeff
        norm2 = 1.0 - float(b[picked] @ coeff)
        if norm2 <= 100*np.finfo(float).eps:
            continue
        predicted = append_gram(g, remainder / math.sqrt(norm2), 1.0)
        remaining_projection2 = max(0.0, projection2 - float(b[picked]@coeff))/norm2
        if remaining_projection2 <= overlap_target**2 and gram_condition(predicted) <= target:
            return picked, coeff, True
    return picked, coeff, False


class GuardedOrthogonalizer:
    def __init__(self, common, original, kappa_max=30.0, subset_cap=8, overlap_max=.3):
        self.common, self.original = common, original
        self.kappa_max, self.subset_cap = float(kappa_max), int(subset_cap)
        self.overlap_max = float(overlap_max)
        self.gram = None
        self.steps, self.basis = [], []

    def _measure(self, w, basis, timer, norm2=None):
        c = self.common.core
        if norm2 is None:
            norm2 = float(timer.call('guard_inner', c.ttn_inner, w, w))
        if norm2 <= 0 or not math.isfinite(norm2):
            raise FloatingPointError('Nonpositive/nonfinite post-round norm')
        norm = math.sqrt(norm2)
        self.last_measured_norm = norm
        b = np.array([float(timer.call('guard_inner', c.ttn_inner, v, w))/norm
                      for v in basis])
        if not np.all(np.isfinite(b)):
            raise FloatingPointError('Nonfinite basis correlations')
        gnew = append_gram(self.gram, b, 1.0)
        cond = timer.call('guard_small', gram_condition, gnew)
        coeff = timer.call('guard_small',la.solve,self.gram,b,assume_a='pos',check_finite=False)
        overlap = math.sqrt(max(0.0,float(b@coeff)))
        if math.isnan(cond) or not np.all(np.isfinite(coeff)) or not math.isfinite(overlap):
            raise FloatingPointError('Nonfinite Gram diagnostic')
        return w.scaled(1/norm), b, gnew, cond, overlap

    def __call__(self, av, basis, rounder, eps, style, timer):
        if self.gram is None:
            if len(basis) != 1:
                raise ValueError('Guard must be active from the first extension')
            self.gram = np.array([[float(timer.call('guard_inner',
                self.common.core.ttn_inner, basis[0], basis[0]))]])
        if self.gram.shape != (len(basis), len(basis)):
            raise ValueError('Basis/Gram mismatch')
        info = dict(k=len(basis), correction_terms=[], global_fallbacks=0,
                    status='candidate')
        self.steps.append(info)
        self.basis = list(basis)
        w, wn = self.original(av, basis, rounder, eps, 'pure_rr', timer)
        if w is None:
            info['status'] = 'local_breakdown'
            return None, wn
        w, b, gnew, cond, overlap = self._measure(w, basis, timer)
        info['initial_condition'] = cond if math.isfinite(cond) else None
        info['initial_overlap'] = overlap
        # One sparse block correction, then at most two global repairs.
        for attempt in range(3):
            if cond <= self.kappa_max and overlap <= self.overlap_max:
                break
            if attempt == 0:
                ids, coeff, enough = timer.call('guard_small', choose_subset,
                    self.gram, b, self.subset_cap, self.kappa_max*(1-1e-8), .9*self.overlap_max)
            else:
                enough = False
            if not enough:
                ids = list(range(len(basis)))
                coeff = timer.call('guard_small', la.solve, self.gram, b,
                                  assume_a='pos', check_finite=False)
                info['global_fallbacks'] += 1
            info['correction_terms'].append(len(ids))
            w = timer.call('round', rounder.sum_round,
                           [w]+[basis[i] for i in ids],
                           [1.0]+[-float(x) for x in coeff], eps)
            w, b, gnew, cond, overlap = self._measure(w, basis, timer)
        if cond > self.kappa_max or overlap > self.overlap_max:
            info['status'] = 'condition_gate_failed'
            raise FloatingPointError('Post-round basis conditioning gate failed')
        self.gram = gnew
        self.basis.append(w)
        info.update(status='accepted', accepted_condition=cond,
                    accepted_overlap=overlap,guard_rounds=len(info['correction_terms']))
        # The outer algorithm uses direct image sketches, not this Arnoldi h.
        return w, wn


class JointGuardedOrthogonalizer(GuardedOrthogonalizer):
    """Select on raw Av, jointly project the selected set, round only once."""
    def __call__(self, av, basis, rounder, eps, style, timer):
        if self.gram is None:
            if len(basis) != 1:
                raise ValueError('Guard must be active from the first extension')
            self.gram = np.array([[float(timer.call('guard_inner',
                self.common.core.ttn_inner,basis[0],basis[0]))]])
        if self.gram.shape != (len(basis),len(basis)):
            raise ValueError('Basis/Gram mismatch')
        info=dict(k=len(basis),correction_terms=[],global_fallbacks=0,status='candidate')
        self.steps.append(info)
        self.basis=list(basis)
        raw_norm2=float(timer.call('guard_inner',self.common.core.ttn_inner,av,av))
        if raw_norm2==0:
            info['status']='local_breakdown'
            return None,0.0
        u,b,_,_,_ = self._measure(av,basis,timer,norm2=raw_norm2)
        raw_norm=math.sqrt(raw_norm2)
        ids,coeff,enough = timer.call('guard_small',choose_subset,self.gram,b,
            self.subset_cap,self.kappa_max*(1-1e-8),.9*self.overlap_max,len(basis)-1)
        if not enough:
            ids=list(range(len(basis)))
            coeff=timer.call('guard_small',la.solve,self.gram,b,assume_a='pos',check_finite=False)
            info['global_fallbacks']+=1
        info['correction_terms'].append(len(ids))
        w=timer.call('round',rounder.sum_round,[u]+[basis[i] for i in ids],
                     [1.0]+[-float(x) for x in coeff],eps)
        wn=float(timer.call('norm',self.common.core.ttn_norm,w))
        if not math.isfinite(wn):
            raise FloatingPointError('Nonfinite post-projection norm')
        if wn<=100*np.finfo(float).eps:
            info['status']='local_breakdown'
            return None,wn*raw_norm
        w,b,gnew,cond,overlap=self._measure(w,basis,timer)
        info['initial_condition']=cond if math.isfinite(cond) else None
        info['initial_overlap']=overlap
        for _ in range(2):
            if cond<=self.kappa_max and overlap<=self.overlap_max:
                break
            coeff=timer.call('guard_small',la.solve,self.gram,b,assume_a='pos',check_finite=False)
            info['global_fallbacks']+=1
            info['correction_terms'].append(len(basis))
            w=timer.call('round',rounder.sum_round,[w]+list(basis),
                         [1.0]+[-float(x) for x in coeff],eps)
            w,b,gnew,cond,overlap=self._measure(w,basis,timer)
            wn*=self.last_measured_norm
        if cond>self.kappa_max or overlap>self.overlap_max:
            info['status']='condition_gate_failed'
            raise FloatingPointError('Post-round basis conditioning gate failed')
        self.gram=gnew
        self.basis.append(w)
        info.update(status='accepted',accepted_condition=cond,accepted_overlap=overlap,
                    guard_rounds=len(info['correction_terms']))
        return w,wn*raw_norm
