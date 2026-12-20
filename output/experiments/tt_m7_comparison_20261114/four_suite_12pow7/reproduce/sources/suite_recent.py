import math
import numpy as np
from engine import core,stable_norm
class RecentTTOrthogonalizer:
    """Use the Frobenius inner product with the current unit vector only."""

    def __init__(self):
        self.steps = []

    def __call__(self, av, basis, rounder, eps, style, timer):
        if style != 'pure_rr' or not basis:
            raise ValueError('Expected a nonempty basis and one sum-round')
        j = len(basis) - 1
        v = basis[j]
        # Retain the denominator even though the basis is F-normalized.
        v_sq = timer.call('inner', core.ttn_inner, v, v)
        if not math.isfinite(v_sq) or v_sq <= 0:
            raise FloatingPointError('Zero or nonfinite TT basis vector')
        h = timer.call('inner', core.ttn_inner, v, av) / v_sq
        av_sq = timer.call('inner', core.ttn_inner, av, av)
        if not math.isfinite(h) or not math.isfinite(av_sq) or av_sq < 0:
            raise FloatingPointError('Invalid Frobenius inner product')
        info = dict(k=j+1, selected_indices=[j], selected_coefficients=[h],
                    round_calls=0, status='candidate')
        self.steps.append(info)
        if av_sq == 0:
            info['status'] = 'zero_image'
            return None, 0.
        w = timer.call('round', rounder.sum_round, [av, v], [1., -h], eps)
        wn = timer.call('norm', stable_norm, w)
        cutoff = 100*np.finfo(float).eps*max(math.sqrt(av_sq), abs(h)*math.sqrt(v_sq))
        info.update(round_calls=1, post_round_norm=wn, breakdown_threshold=cutoff)
        if wn <= cutoff:
            info['status'] = 'post_round_breakdown'
            return None, wn
        info['status'] = 'accepted'
        return w.scaled(1./wn), wn
