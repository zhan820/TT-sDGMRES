"""Build the strictly last-vector TT Arnoldi variant of the chain experiment."""
import inspect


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


def patch_recent(files):
    """Modify only the TT solver in a fresh chain_rounding_comparison payload."""
    key, = [name for name in files if name.endswith('/engine.py')]
    src = files[key]
    # Keep the original SketchSelectOrthogonalizer import for full_sdgmres.py.
    anchor = 'def exact_sum(xs, weights):'
    start = src.index("        theta=make_bounded_sketch(")
    end = src.index('        setup_seconds=', start)
    assert 'orth=SketchSelectOrthogonalizer(common,theta,budget=4)' in src[start:end]
    src = src[:start] + """        S.cores=tuple(t.to(p['b'].device) for t in S.cores)
        S.metadata['device']=str(p['b'].device)
        orth=RecentTTOrthogonalizer()
""" + src[end:]
    initial = 'basis=[orth.initialize(g,timer)]'
    assert src.count(initial) == src.count(anchor) == 1
    assert src.index('gn=stable_norm(g)') < src.index(initial)
    src = src.replace(initial, 'basis=[g.scaled(1./gn)]')
    src = src.replace(anchor, inspect.getsource(RecentTTOrthogonalizer) + '\n\n' + anchor)
    src = src.replace('The existing sketch-select q=4 basis generator and KRP rounder are reused.',
                      'The latest unit TT vector alone is used for each projection.')
    compile(src, key, 'exec')
    files[key] = src
