"""Unrestarted ell=1 TT-sDGMRES with fused RTO and optional STTA recovery."""
import math
import time
import numpy as np
from .fused_otts_round import FusedOTTSRounder
from .solver import TTArithmetic, stored_basis_bytes, validate_actual_check_config
from experiments.five_case_comparison_20261023.backend import make_sketch
from experiments.neumann_large_pc_20261029.tt_problem import (
    fused_image,channels,MemoryBudgetExceeded,memory_snapshot,guard)


def validate_fused_config(c):
    validate_actual_check_config(c)
    if c.get('preconditioner','none')!='none':
        raise ValueError('Fused Neumann comparison currently requires preconditioner=none')
    for name in ('fused_round_block_rank','fused_round_initial','fused_round_increment','fused_round_validation'):
        value=c.get(name,4 if name=='fused_round_block_rank' else 16)
        if isinstance(value,bool) or not isinstance(value,int) or value<1:
            raise ValueError(name+' must be a positive integer')
    if c['rows']%c['block_rank']: raise ValueError('OTTS rows must be a multiple of block_rank')


def solve_fused(problem,cfg,hook=None,*,use_stta=False):
    validate_fused_config(cfg)
    method='tt_sdgmres_fused_stta' if use_stta else 'tt_sdgmres_fused'
    c=dict(cfg); begun=time.perf_counter(); history=[]; failure=None; status='iteration_limit'
    phase={k:0. for k in ('sketch_setup','sketch_rhs','sketch_columns','orthogonalization',
                          'solution_recovery','actual_error_evaluation','least_squares',
                          'stta_setup','stta_capture')}
    basis=[]; x=None; final=None; steps=0; peak=1; S=None; engine=None; rounds=None; updates=None; stream=None
    checked_step=0; checks=0; recoveries=0; last_attempt=-1; pending=None
    check_every=int(c.get('actual_check_every',1))
    retry_steps=int(c.get('actual_check_retry_steps',10))
    sketch_tolerance=float(c.get('sketch_check_tolerance',c['target']))
    def elapsed(): return time.perf_counter()-begun
    def emit(row):
        row.update(memory=memory_snapshot()); history.append(row)
        if hook: hook(row)
    def evaluate(value):
        nonlocal checks
        checks+=1
        t=time.perf_counter(); out=engine.evaluate(value)
        phase['actual_error_evaluation']+=time.perf_counter()-t
        return out
    def target(metrics):
        return metrics['backward_error']<=c['target'] and metrics['relative_generalized_nullspace_component']<=c['target']
    def recover(j,y):
        nonlocal x,final,checked_step,last_attempt,recoveries,peak
        last_attempt=j; recoveries+=1
        t=time.perf_counter()
        candidate=(stream.recover(y,c['update_eps']) if stream is not None else
                   updates.sum_round(basis[:j],y,c['update_eps']))
        candidate=engine._remove_solution_nullspace(candidate,'Fused OTTS')
        phase['solution_recovery']+=time.perf_counter()-t
        metrics=evaluate(candidate)
        x,final,checked_step=candidate,metrics,j
        peak=max(peak,engine.rank(x))
        return dict(rank=engine.rank(x),candidate_available=True,actual_error_evaluated=True,
            actual_target_met=target(final),solution_iteration=j,
            update_empirical_tolerance_met=(updates.last_info.get('empirical_tolerance_met')
                                            if updates is not None else None),**metrics)
    def checkpoint(j,model_residual,lsrank,basis_rank,verification=None,event='iteration'):
        fields={key:None for key in final} if final is not None else {}
        fields.update(rank=None,candidate_available=False,actual_error_evaluated=False,
                      actual_target_met=None,solution_iteration=None,
                      update_empirical_tolerance_met=None)
        if verification is not None: fields.update(verification)
        emit(dict(iteration=j,arnoldi_steps=j,correction_dimension=j,algorithm_seconds=elapsed(),
            basis_rank=basis_rank,preconditioned_direction_rank=basis_rank,event=event,
            sketch_r=R,sketch_p=P,sketch_rows=R*P,
            residual_model='direct_S_A_squared_V_no_product_cores',
            model_relative_residual=model_residual,ls_rank=int(lsrank),orthogonalization='ell_1',
            retained_tt_basis_count=len(basis),
            solution_recovery='fused_OTTS_RTO_STTA' if use_stta else 'fused_OTTS_RTO',
            stta_captures=stream.stats['captures'] if stream is not None else 0,
            round_empirical_tolerance_met=rounds.last_info.get('empirical_tolerance_met'),
            actual_error_evaluations=checks,solution_recoveries=recoveries,
            phase_seconds=dict(phase),**fields))
    try:
        # TTArithmetic supplies true inner products, norms and independent
        # residual evaluation only. The optional stream below handles recovery
        # separately, so the original purple method never constructs STTA.
        engine=TTArithmetic(problem,c,method='tt_sdgmres_fused')
        rounds=FusedOTTSRounder(c,510000+int(c['seed']))
        if use_stta:
            from .streamed_solution import StreamingSolution
            t=time.perf_counter()
            stream=StreamingSolution(problem,c,seed=200000+int(c['seed']))
            phase['stta_setup']+=time.perf_counter()-t
        else:
            updates=FusedOTTSRounder(c,610000+int(c['seed']))
        x=engine.zero; final=evaluate(x)
        emit(dict(iteration=0,arnoldi_steps=0,correction_dimension=0,algorithm_seconds=0.,
                  rank=1,basis_rank=None,event='initial',actual_error_evaluated=True,
                  candidate_available=True,solution_iteration=0,model_relative_residual=1.,**final))
        t=time.perf_counter()
        R=int(c['block_rank']); P=int(c['rows'])//R
        guard(c,'outer OTTS map allocation',32*P*R*R*sum(problem['shape']))
        S=make_sketch(problem['shape'],c['rows'],1000+c['seed'],R,int(c['sketch_workspace_mib'])*1024**2)
        phase['sketch_setup']+=time.perf_counter()-t
        t=time.perf_counter()
        rhs=fused_image(S,problem['b'],problem['scale'],channels(len(problem['shape']),1),c).numpy()
        phase['sketch_rhs']+=time.perf_counter()-t
        first=rounds.matvec(problem['b'],problem['scale'],c['round_eps'])
        first=engine._remove_solution_nullspace(first,'Fused initial direction')
        beta=engine.norm(first)
        if target(final): status='actual_target_met'
        elif beta==0.: status='breakdown'
        else: basis=[engine.scaled(first,1/beta)]
        del first
        columns=[]
        for j in range(1,c['maxit']+1):
            if status in ('actual_target_met','breakdown'): break
            if elapsed()>=c['max_seconds']: status='time_limit'; break
            active=stored_basis_bytes(engine,basis,[])
            if stream is not None: active+=stream.storage_bytes
            if active>c['basis_mib']*1024**2:
                raise MemoryBudgetExceeded(dict(phase='fused stored basis',estimated_additional_bytes=active,
                    reason='stored_basis_budget',limit_bytes=c['basis_mib']*1024**2,**memory_snapshot()))
            v=basis[-1]
            if stream is not None:
                t=time.perf_counter(); stream.capture(v)
                phase['stta_capture']+=time.perf_counter()-t
                active=stored_basis_bytes(engine,basis,[])+stream.storage_bytes
                if active>c['basis_mib']*1024**2:
                    raise MemoryBudgetExceeded(dict(phase='fused STTA basis and samples',
                        estimated_additional_bytes=active,reason='stored_basis_budget',
                        limit_bytes=c['basis_mib']*1024**2,**memory_snapshot()))
            t=time.perf_counter()
            # Two independent operator bonds retained inside the environment;
            # neither A*v nor A^2*v nor a cached A^2 operator is assembled.
            col=fused_image(S,v,problem['scale'],channels(len(problem['shape']),2,False),c)
            columns.append(col.numpy()); B=np.column_stack(columns)
            phase['sketch_columns']+=time.perf_counter()-t
            t=time.perf_counter(); y,_,lsrank,svals=np.linalg.lstsq(B,rhs,rcond=1e-12)
            phase['least_squares']+=time.perf_counter()-t
            if not np.isfinite(y).all(): raise FloatingPointError('Nonfinite fused LS coefficients')
            steps=j; peak=max(peak,engine.rank(v))
            model_residual=float(np.linalg.norm(B@y-rhs))/max(np.linalg.norm(rhs),np.finfo(float).tiny)
            if not math.isfinite(model_residual): raise FloatingPointError('Nonfinite projected residual')
            # Retain only the rank for final logging; holding v here would keep
            # an obsolete full TT basis vector alive in the streaming branch.
            pending=(j,y.copy(),model_residual,lsrank,engine.rank(v))
            suspected=(model_residual<=sketch_tolerance and
                       (last_attempt<0 or j-last_attempt>=retry_steps))
            due=(check_every>0 and j%check_every==0) or suspected or j==c['maxit'] or elapsed()>=c['max_seconds']
            verification=recover(j,y) if due else None
            checkpoint(j,model_residual,lsrank,engine.rank(v),verification)
            if verification is not None and target(final): status='actual_target_met'; break
            if j==c['maxit']: break
            if elapsed()>=c['max_seconds']: status='time_limit'; break
            t=time.perf_counter()
            # Both operations work on implicit expressions. Orthogonalization
            # coefficients remain true TT inner products, exactly as ell=1.
            w=rounds.matvec(v,problem['scale'],c['round_eps']); raw_norm=engine.norm(w)
            h=engine.inner(v,w)
            w=rounds.sum_round([w,v],[1.,-h],c['round_eps']); hn=engine.norm(w)
            if not math.isfinite(hn): raise FloatingPointError('Nonfinite fused Arnoldi norm')
            phase['orthogonalization']+=time.perf_counter()-t
            if hn<=64*np.finfo(float).eps*max(raw_norm,np.finfo(float).tiny):
                status='breakdown'; break
            if stream is not None:
                basis=[engine.scaled(w,1/hn)]
                del w,v
            else:
                basis.append(engine.scaled(w,1/hn))
        # A budget or Arnoldi breakdown can occur after an unchecked small LS
        # solve. Verify that most recent candidate before returning normally.
        # This finalization is included in measured wall time, even at a time limit.
        if pending is not None and checked_step!=pending[0]:
            j,y,model_residual,lsrank,basis_rank=pending
            verification=recover(j,y)
            checkpoint(j,model_residual,lsrank,basis_rank,verification,event='final_validation')
            if target(final): status='actual_target_met'
    except (MemoryError,RuntimeError,ValueError,FloatingPointError,OSError) as exc:
        failure=f'{type(exc).__name__}: {exc}'
        status='resource_limit' if isinstance(exc,MemoryError) else 'error'
    stream_stats=stream.statistics() if stream is not None else None
    if stream is not None:
        # Close on both success and failure; timing includes sample-cache cleanup.
        try:
            stream.close()
        except (MemoryError,RuntimeError,OSError) as exc:
            cleanup_failure=f'{type(exc).__name__}: {exc}'
            failure=(failure+'; ' if failure else '')+'STTA cleanup: '+cleanup_failure
            status='resource_limit' if isinstance(exc,MemoryError) else 'error'
        stream_stats['closed']=getattr(stream,'_closed',False)
        stream_stats['resident_bytes_after_close']=stream.storage_bytes
    if engine is not None and x is not None and final is None:
        try:
            final=evaluate(x)
        except (MemoryError,RuntimeError,ValueError,FloatingPointError,OSError) as exc:
            if failure is None: failure=f'{type(exc).__name__}: {exc}'
            status='resource_limit' if isinstance(exc,MemoryError) else 'error'
    summary=dict(method=method,seed=c['seed'],status=status,failure=failure,
        actual_accuracy_target_met=bool(final and target(final)),iterations=steps,
        returned_solution_iteration=checked_step,final_iteration_verified=final is not None and checked_step==steps,
        actual_error_evaluations=checks,solution_recoveries=recoveries,
        actual_check_every=check_every,actual_check_retry_steps=retry_steps,
        maxit_semantics='arnoldi_steps',
        sketch_check_tolerance=sketch_tolerance,
        final_metrics=final,algorithm_seconds=elapsed(),peak_tt_rank=peak,phase_seconds=phase,
        restarting=False,whitening=False,operator_reuse=False,stta_enabled=use_stta,
        incomplete_orthogonalization_window=1,global_matrix_formed=False,
        sketch_metadata=S.metadata if S is not None else None,
        statistics=dict(rounding=rounds.stats if rounds else {},update_rounding=updates.stats if updates else {},
                        solution_recovery=stream_stats),
        fusion=dict(linear_combinations=True,matvec_rounding=True,outer_A_squared=True,
                    direct_chain_no_cached_operator=True,
                    actual_error_evaluation='independent untruncated TT residual; may form TT images'),
        timing='Includes all setup, implicit contractions, RTO, LS and actual-error checks; common RHS construction excluded')
    return dict(history=history,summary=summary,solution=x)
