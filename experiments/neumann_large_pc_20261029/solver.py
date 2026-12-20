"""Right-preconditioned ell=1 TT-sDGMRES with four controlled restart/reuse arms.

Store z_j=M_j v_j and minimize ||S A^2 Z y-S A r_base||.  This preserves
the original A-transformed residual objective even when TT truncation makes
the preconditioner application inexact/nonlinear. Never recover M(V y).
"""
from __future__ import annotations
import math
import sys
import time
from experiments.five_case_comparison_20261023.backend import core,torch,np,la,make_sketch,make_rounder,canonicalize
from experiments.five_case_comparison_20261023.stability_controls import IncrementalSketchQR,choose_operator_cache
from .tt_problem import action,channels,fused_image,storage,guard,Evaluator,CappedExponentialSum

METHODS=('plain','reuse_only','restart_only','restart_reuse')


def solve(problem,method,config,hook=None):
    if method not in METHODS: raise ValueError(method)
    cfg=dict(config); begin=time.perf_counter()
    restarting=method in ('restart_only','restart_reuse')
    reuse=method in ('reuse_only','restart_reuse')
    seed=int(cfg['seed']); maxit=int(cfg['maxit']); cap=int(cfg['rank_cap'])
    shape=problem['shape']; scale=problem['scale']
    x=core.TTN([torch.zeros((1,n,1),dtype=torch.float64) if mu==0 else torch.ones((1,n,1),dtype=torch.float64)
                for mu,n in enumerate(shape)])
    history=[]; restarts=0; k_total=0; status='iteration_limit'; failure=None
    cache=None; decision=None; probe_seconds=cache_setup=0.; peak_rank=1; peak_basis=0
    rounder=make_rounder('deterministic',seed,dict(max_tt_rank=cap))
    update=make_rounder('deterministic',seed+1,dict(max_tt_rank=cap))
    preconditioner=None

    def now(): return time.perf_counter()-begin
    def budget():
        if now()>cfg['max_seconds']: raise TimeoutError('time_limit')
    def combine(base,directions,weights):
        out=base
        for z,coefficient in zip(directions,weights):
            if float(coefficient)==0: continue
            guard(cfg,'sequential solution update',16*(storage(out)+storage(z)))
            out=update.sum_round([out,z],[1.,float(coefficient)],cfg['update_eps'])
        return out
    def emit(row):
        history.append(row)
        if hook: hook(row)

    try:
        evaluator=Evaluator(problem,cfg)
        preconditioner=CappedExponentialSum(problem,cfg)
        sketch_bytes=8*2*cfg['rows']*cfg['block_rank']*sum(shape)
        if restarting: sketch_bytes*=2
        guard(cfg,'TTStack random cores',sketch_bytes)
        S=make_sketch(shape,cfg['rows'],1000+seed,cfg['block_rank'],cfg['sketch_workspace_mib']*1024**2)
        theta=(make_sketch(shape,cfg['rows'],7001000+seed,cfg['block_rank'],cfg['sketch_workspace_mib']*1024**2)
               if restarting else None)
        if reuse:
            t=time.perf_counter(); candidate=channels(len(shape),2,True); cache_setup=time.perf_counter()-t
        else: candidate=None
        original_g=evaluator.transformed_residual(x)
        fixed_norm=float(torch.linalg.vector_norm(S.apply(original_g)))
        initial=evaluator(x)
        emit(dict(iteration=0,algorithm_seconds=0.,cycle=0,cycle_iteration=0,completed_restarts=0,
                  initial=True,events=[],**initial))
        while k_total<maxit:
            budget()
            base=x; g=evaluator.transformed_residual(base)
            rhs=S.apply(g).numpy()
            first=preconditioner(g)
            beta=float(core.ttn_norm(first))
            if not math.isfinite(beta) or beta<=np.finfo(float).tiny:
                status='actual_target_met' if evaluator(base)['backward_error']<=cfg['target'] else 'preconditioned_direction_breakdown'
                break
            basis=[first.scaled(1/beta)]; directions=[]; columns=[]
            monitor=IncrementalSketchQR(rows=cfg['rows']) if restarting else None
            monitor_state=monitor.append(theta.apply(basis[0]).numpy()) if restarting else None
            best=(math.inf,None,0); restart=False
            cycle_limit=cfg['cycle_length'] if restarting else maxit
            for local_k in range(1,cycle_limit+1):
                budget()
                if k_total>=maxit: break
                active=sum(storage(v) for v in basis)+sum(storage(z) for z in directions)
                peak_basis=max(peak_basis,active)
                if active>cfg['basis_mib']*1024**2: raise MemoryError('TT basis storage budget exceeded')
                k_total+=1
                v=basis[-1]; z=preconditioner(v); directions.append(z)
                u=action(z,scale,cfg)
                if candidate is not None:
                    t=time.perf_counter(); direct_times=[]; cached_times=[]
                    for _ in range(cfg['cache_probe_repeats']):
                        t0=time.perf_counter(); direct=fused_image(S,z,scale,channels(len(shape),2,False),cfg)
                        direct_times.append(time.perf_counter()-t0)
                        t0=time.perf_counter(); cached=fused_image(S,z,scale,candidate,cfg)
                        cached_times.append(time.perf_counter()-t0)
                    probe_seconds+=time.perf_counter()-t
                    decision=choose_operator_cache(preparation_seconds=cache_setup,cached_apply_seconds=cached_times,
                        chain_apply_seconds=direct_times,expected_uses=cfg.get('cache_expected_uses',maxit),
                        cache_bytes=sum(128+128*len(entries) for _,_,entries in candidate),memory_budget_bytes=64*1024**2)
                    decision['cache_storage_accounting']='conservative Python channel-plan estimate'
                    cache=candidate if decision['use_cache'] else None
                    image=cached if cache is not None else direct
                    candidate=None
                else:
                    image=fused_image(S,z,scale,cache if cache is not None else channels(len(shape),2,False),cfg)
                columns.append(image.numpy())
                matrix=np.column_stack(columns)
                y,_,ls_rank,_=la.lstsq(matrix,rhs,lapack_driver='gelsd',check_finite=False)
                small=float(la.norm(matrix@y-rhs))/max(fixed_norm,np.finfo(float).tiny)
                if not math.isfinite(small) or not np.isfinite(y).all(): raise FloatingPointError('Nonfinite least squares')
                if small<best[0]: best=(small,y.copy(),len(directions))
                condition=monitor_state['condition'] if restarting else None
                trigger=(restarting and (monitor_state['rank']<local_k or condition>=cfg['restart_threshold'] or local_k>=cycle_limit))
                final=k_total==maxit
                w=None; hn=None; breakdown=False
                if not trigger and not final:
                    guard(cfg,'ell=1 TT orthogonalization',16*(storage(u)+storage(v)))
                    h=float(core.ttn_inner(v,u))
                    w=rounder.sum_round([u,v],[1.,-h],cfg['round_eps'])
                    hn=float(core.ttn_norm(w)); un=float(core.ttn_norm(u))
                    if not math.isfinite(hn): raise FloatingPointError('Nonfinite basis norm')
                    breakdown=hn<=64*np.finfo(float).eps*max(un,np.finfo(float).tiny)
                trigger=trigger or (breakdown and restarting)
                final=final or (breakdown and not restarting)
                due=(k_total==1 or k_total%cfg['monitor_every']==0 or trigger or final)
                actual=None
                if due:
                    x=combine(base,directions,y)
                    actual=evaluator(x)
                peak_rank=max(peak_rank,max(v.ranks),max(z.ranks),max(x.ranks),max(w.ranks) if w is not None else 1)
                events=[]
                accepted=actual is not None and actual['backward_error']<=cfg['target']
                if accepted: status='actual_target_met'; final=True; trigger=False
                elif trigger:
                    if restarts>=cfg['max_restarts']: status='restart_limit'; final=True; trigger=False
                    else: events.append('restart_condition' if condition>=cfg['restart_threshold'] else 'restart_cycle_or_breakdown')
                elif breakdown: status='breakdown'
                row=dict(iteration=k_total,algorithm_seconds=now(),cycle=restarts,cycle_iteration=local_k,
                    completed_restarts=restarts,ls_relative_residual=small,ls_rank=int(ls_rank),basis_condition=condition,
                    basis_rank=max(v.ranks),preconditioned_direction_rank=max(z.ranks),rank=max(x.ranks),
                    orthogonalization='ell_1',whitening_active=False,events=events,active_basis_bytes=active,
                    diagnostic_checkpoint=due,actual_target_met=accepted,
                    basis_rounding_stats=dict(rounder.stats),preconditioner_rounding_stats=dict(preconditioner.cap_rounder.stats))
                if actual: row.update(actual)
                emit(row)
                if final: break
                if trigger:
                    # Match the previous smallest-sketch-residual restart policy,
                    # but reconstruct using stored preconditioned directions Z.
                    if best[2]!=len(directions): x=combine(base,directions[:best[2]],best[1])
                    restarts+=1; restart=True; break
                basis.append(w.scaled(1/hn))
                if restarting: monitor_state=monitor.append(theta.apply(basis[-1]).numpy())
            if not restart: break
        final_metrics=evaluator(x)
    except (MemoryError,TimeoutError,RuntimeError,ValueError,FloatingPointError) as exc:
        failure=f'{type(exc).__name__}: {exc}'
        status='time_limit' if isinstance(exc,TimeoutError) else 'resource_limit' if isinstance(exc,MemoryError) else 'error'
        try: final_metrics=Evaluator(problem,cfg)(x)
        except Exception: final_metrics=None
    summary=dict(method=method,seed=seed,status=status,failure=failure,iterations=k_total,
        algorithm_seconds=now(),completed_restarts=restarts,whitening_activations=0,
        operator_reuse_requested=reuse,operator_reuse_enabled=cache is not None,
        power_cache_decision=decision,power_cache_probe_seconds=probe_seconds,power_setup_seconds=cache_setup,
        peak_basis_rank=peak_rank,peak_basis_bytes=peak_basis,final_metrics=final_metrics,
        actual_accuracy_target_met=bool(final_metrics and final_metrics['backward_error']<=cfg['target']),
        preconditioner=preconditioner.statistics() if preconditioner else None,
        rounder_stats=dict(rounder.stats),update_rounder_stats=dict(update.stats),
        residual_objective='min ||S A^2 Z y-S A(b-A*x_base)||; z_j=M_j*v_j; x=x_base+Z*y',
        timing='all solver setup, preconditioning, probes, monitoring, actual evaluations, reconstruction and hooks included; common RHS assembly excluded',
        dense_global_objects=False,diagnostic_vectors_expanded=False)
    return dict(summary=summary,history=history,solution=x)
