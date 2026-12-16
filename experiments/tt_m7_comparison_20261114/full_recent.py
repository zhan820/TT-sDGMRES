"""Build the full-vector recent-one control from the five-mode worker."""


def patch_full_recent(files):
    """Change only basis construction, keeping S, all LS columns and all vectors."""
    name = 'full_sdgmres.py'
    source = files[name]

    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('Unexpected full-vector launcher: ' + old[:80])
        source = source.replace(old, new)

    def section(start, stop, new):
        left = source.index(start)
        right = source.index(stop, left)
        edit(source[left:right], new)

    section('"""Unrestarted', 'import math',
            '"""Full-vector sDGMRES with a one-vector Euclidean projection."""\n')
    edit('make_bounded_sketch, SketchSelectOrthogonalizer', 'make_bounded_sketch')
    section('    def scaled(self, alpha):', 'class BasisStore:', '\n')
    section('    def sum_round(', '    def reconstruct(', '')
    section('    maps = []', '    g = apply(b)', """    main = make_bounded_sketch('otts_r8',shape,cfg['rows'],seed+31,
                               max_workspace_bytes=64*1024**2)
    main.cores = tuple(c.to(b.device) for c in main.cores)
    S = make_full_stack(main,b.device)
    indices = []
""")
    edit('store.append(orth.initialize(Vector(g),timer))', 'store.append(Vector(g / gn))')
    section('        v, wn = orth(', '            status=\'basis_breakdown\'', """        # av is private, and S(A av) has already been saved.
        prev = store.items[-1].data
        indices.append([len(store.items)-1])
        raw = torch.linalg.vector_norm(av)
        vv = torch.dot(prev, prev)
        h = torch.dot(prev, av) / vv
        av.addcmul_(prev, h, value=-1.)
        wn = torch.linalg.vector_norm(av)
        scale = torch.maximum(raw, h.abs()*vv.sqrt())
        if not bool(torch.isfinite(wn) & torch.isfinite(scale)):
            raise FloatingPointError('Nonfinite recent-one projection')
        if bool(wn <= 100*np.finfo(float).eps*scale):
""")
    edit('        store.append(v)\n        del av, v',
         '        store.append(Vector(av.div_(wn)))\n        del av, prev')
    edit('    orth.basis.clear()\n', '')
    section('    # Neither verification', '    assert max(map_errors)', """    # Check the unchanged primary map on Ab after stopping the timer.
    t = _stamp()
    ref = common._as_numpy(main.apply(p['action'](p['b'])))
    map_errors = [float(la.norm(sg-ref)/la.norm(ref))]
""")
    edit('seeds=[seed+31,seed+59]', 'seeds=[seed+31]')
    edit('S.storage_bytes+theta.storage_bytes', 'S.storage_bytes')
    section('        selection=dict(q=4', '        restart=None', """        selection=dict(q=1,algorithm='recent1',rule='most_recent',
                       normalization='euclidean',svd_solves=0,indices=indices),
""")
    compile(source, name, 'exec')
    files[name] = source
