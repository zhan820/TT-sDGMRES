"""Lossless host storage of old TT vectors for the small-GPU chain experiments.

Only the storage and staging of existing cores changes. Arithmetic, RNG,
solver checks and the selection cache are the ones of the supplied payload.
"""

_HOST = r"""
class _HostDirection:
    # Keep an immutable FP64 snapshot on the host. 'device' describes where
    # contractions run. The rounder streams individual cores onto that device.
    def __init__(self,v):
        self.d,self.shape,self.ranks=v.d,v.shape,v.ranks
        self.device,self.dtype,self.storage=v.device,v.dtype,v.storage
        self.cores=tuple(g.detach().to('cpu',copy=True) for g in v.cores)

    def restore(self):
        return core.TTN([g.to(self.device,non_blocking=True) for g in self.cores])

def _resident(v):
    return v.restore() if isinstance(v,_HostDirection) else v

"""

_EVICT = r"""            basis.append(vi)
            live_bytes+=8*vi.storage
            while live_bytes>keep_bytes and first_live<len(basis)-1:
                old=basis[first_live]
                assert old is orth.basis[first_live]
                snapshot=_HostDirection(old)
                basis[first_live]=orth.basis[first_live]=snapshot
                live_bytes-=8*old.storage
                host_bytes+=8*old.storage
                first_live+=1
                del old
"""

_TAILS = r"""        # Same right-to-left matmuls and row order as cat(tails[i]).
        # Write each term straight into its destination to avoid a second
        # whole-pool allocation during 300-vector reconstruction.
        count=1 if only_first else len(sizes)
        tails=[factors[0].new_empty((sum(t.cores[start+i].shape[0] for t in xs),width))
               for i in range(count)]
        offsets=[0]*count
        for term in xs:
            for i in range(len(sizes)-1,-1,-1):
                h=term.cores[start+i].to(x.device,non_blocking=True)
                rhs=factors[i] if i==len(sizes)-1 else (
                    factors[i][:,None,:]*w[None,:,:]).reshape(-1,width)
                w=h.reshape(h.shape[0],-1) @ rhs
                if i<count:
                    end=offsets[i]+w.shape[0]
                    tails[i][offsets[i]:end].copy_(w)
                    offsets[i]=end
                del rhs,h
        return tails
"""

def add_spill(obj, keep_bytes=2*1024**3):
    """Patch a fresh chain_ceiling or chain_limits payload, in place, once."""
    files=obj['files']
    engine,=[name for name in files if name.endswith('/engine.py')]
    rnd,=[name for name in files if name.endswith('/random_round.py')]
    e=files[engine]
    def change(before,after):
        nonlocal e
        assert e.count(before)==1,before
        e=e.replace(before,after)
    change('def solve(p,cfg,arm,repeat,out):',_HOST+'def solve(p,cfg,arm,repeat,out):')
    change("    assert arm=='plain'",f"""    keep_bytes={int(keep_bytes)}
    first_live=host_bytes=live_bytes=0
    assert arm=='plain'""")
    change('        basis=[orth.initialize(g,timer)]','''        basis=[orth.initialize(g,timer)]
        live_bytes=basis[0].storage*8''')
    change("                x=final.sum_round(xs,weights,cfg['solution_eps'])",
           "                x=final.sum_round(xs,weights,cfg['solution_eps'])\n                del xs")
    change("[basis[i] for i in info['selected_indices']]",
           "[_resident(basis[i]) for i in info['selected_indices']]")
    change('            basis.append(vi)\n',_EVICT)
    change('                 basis_storage_bytes=sum(v.storage*8 for v in basis),',
           '''                 basis_storage_bytes=sum(v.storage*8 for v in basis),
                 host_basis_bytes=host_bytes,gpu_basis_bytes=live_bytes,
                 offloaded_directions=first_live,gpu_cache_bytes=keep_bytes,''')
    s=files[rnd]
    a=s.index('        tails = [[] for _ in sizes]')
    b=s.index('\n    def _prefix',a)
    s=s[:a]+_TAILS+s[b:]
    for idx in ('0','k','-1'):
        term='t.cores['+idx+']'
        assert term+'.reshape' in s
        s=s.replace(term+'.reshape',term+'.to(x.device,non_blocking=True).reshape')
    if 'pool[k]=None' in s:
        s=s.replace('            pool[k]=None\n','')
    # Retries take fresh columns, so the original pool is dead after checks.
    s=s.replace('            retries = 0','            pool[k]=None\n            retries = 0')
    compile(e,engine,'exec')
    compile(s,rnd,'exec')
    files[engine],files[rnd]=e,s
    return obj

