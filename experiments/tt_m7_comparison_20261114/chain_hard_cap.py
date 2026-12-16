"""Opt-in rank-first truncation for the predictive KRP Colab worker.

Call patch_cap(files) before packing the notebook payload. The target rank is
the rounder's max_rank, independently applied at every internal TT bond.
Statistics describe the stochastic validation estimates, not error bounds.
"""


def patch_cap(files):
    """Keep the complete sampled QR prefix on a rejected user rank limit."""
    key, = [k for k in files if k.endswith('/random_round.py')]
    src = files[key]

    def edit(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError('Unexpected predictive rounder source: ' + old[:70])
        src = src.replace(old, new)

    edit('factor_batches=0, qr_calls=0, rank_transfers=0)',
         """factor_batches=0, qr_calls=0, rank_transfers=0,
                          forced_splits=0, forced_calls=0, max_forced_ratio=0.,
                          forced_by_split={}, first_forced_call=None,
                          cap_policy='retain_full_prefix_at_user_limit')""")
    edit('cores, estimates, ranks = [], [], []',
         """cores, estimates, ranks = [], [], []
        forced = []""")
    edit("""                if width == cap and q.shape[1] == cap:
                    raise RandomRoundFailure(f'KRP rank cap {cap} at split {k}: {estimate} > {threshold}')""",
         """                if width == cap and q.shape[1] == cap:
                    if self.max_rank != cap:
                        # A failure at a smaller geometric or input-rank limit
                        # is not an intentional truncation at the user limit.
                        raise RandomRoundFailure(f'KRP validation failed at natural rank {cap} on split {k}: {estimate} > {threshold}')
                    if not (math.isfinite(estimate) and 0. < threshold < estimate
                            and math.isfinite(estimate / threshold)):
                        raise RandomRoundFailure('Invalid capped KRP error estimate')
                    # Keep q in full. The usual projection below propagates
                    # q.T @ z into the next site without another random draw.
                    st = self.stats
                    if not forced:
                        st['forced_calls'] += 1
                        if st['first_forced_call'] is None:
                            st['first_forced_call'] = st['calls']
                    st['forced_splits'] += 1
                    st['max_forced_ratio'] = max(st['max_forced_ratio'], estimate / threshold)
                    counts = st['forced_by_split']
                    bond = str(k+1)
                    counts[bond] = counts.get(bond, 0) + 1
                    forced.append(k+1)
                    break""")
    edit('local_residual_estimates=estimates, ranks=ranks,',
         """local_residual_estimates=estimates, ranks=ranks,
                              forced_bonds=forced, all_splits_validated=not forced,""")
    edit('an independent probe must accept the prefix.',
         'an independent probe checks the prefix. A rejected full user limit is retained and logged.')
    compile(src, key, 'exec')
    files[key] = src
