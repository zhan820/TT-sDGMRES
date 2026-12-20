"""Verify all requested implicit dimensions without launching formal long solves."""
from .run import preset,SIZES,write,ROOT
from .tt_problem import build,Evaluator,CappedExponentialSum,action,channels,fused_image,storage
from experiments.five_case_comparison_20261023.backend import make_sketch,core,np
import time


def main():
    records=[]
    for n in SIZES:
        cfg=preset(n); begun=time.perf_counter()
        p=build(n,6,config=cfg)
        zero=p['q'].scaled(0.)
        metrics=Evaluator(p,cfg)(zero)
        assert abs(metrics['backward_error']-1.)<1e-12
        sketch=make_sketch(p['shape'],64,1003,4,16*1024**2)
        direct=fused_image(sketch,p['b'],p['scale'],channels(6,2,False),cfg).numpy()
        cached=fused_image(sketch,p['b'],p['scale'],channels(6,2,True),cfg).numpy()
        explicit_tt=sketch.apply(action(p['b'],p['scale'],cfg,2,True)).numpy()
        error=float(np.linalg.norm(direct-explicit_tt)/np.linalg.norm(explicit_tt))
        cache_error=float(np.linalg.norm(direct-cached)/np.linalg.norm(direct))
        assert error<1e-11 and cache_error<1e-11
        preconditioner=CappedExponentialSum(p,cfg)
        record=dict(n=n,d=6,N=n**6,seconds=time.perf_counter()-begun,
            rhs_tt_bytes=storage(p['b']),rhs_rank=max(p['b'].ranks),initial_metrics=metrics,
            fused_vs_explicit_tt_relative_error=error,direct_vs_cached_relative_error=cache_error,
            preconditioner_design=preconditioner.quadrature,
            note='Kernel/build/metric check only; not a complete solve or a convergence result')
        records.append(record); print(record,flush=True)
    write(ROOT/'large_dimension_kernel_checks.json',records)


if __name__=='__main__': main()
