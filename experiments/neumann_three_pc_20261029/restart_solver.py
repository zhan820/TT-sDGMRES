"""Restarted index-one Neumann TT-sDGMRES, with boundary-only R/P tuning.

This is an adaptation of the supplied ordinary-GMRES design to the singular
Neumann Drazin problem. Each cycle starts at A(b-A*x_base), measures S*A^2*V,
and uses the same S for its complete least-squares problem. TT-SVD is used
throughout. STTA, Krylov whitening, preconditioning and operator-power reuse
are deliberately absent in this comparison variant.
"""
import math
import time
import numpy as np
from .restart_ttstack import gaussian_stack,seed_for,whitener_from_gram,prefix_score


DEFAULTS=dict(restart_length=20,restart_max_cycles=12,restart_adaptive='adaptive_rp',
    restart_initial_r=4,restart_initial_p=16,restart_r_candidates=[1,2,4,8],
    restart_p_max=128,restart_rows_max=512,restart_probe_count=4,
    restart_pilot_budget_fraction=.1,restart_probe_tolerance=.30,
    restart_geom_threshold=.25,restart_consistency_threshold=.1,
    restart_pilot_seconds_max=5.,restart_max_rejections=2,
    restart_stagnation_cycles=3,restart_r_update_interval=3)


def validate_restart_config(cfg):
    c=dict(DEFAULTS); c.update(cfg)
    if c.get('preconditioner','none')!='none':
        raise ValueError('Restart comparison currently supports preconditioner=none only')
    if c['restart_adaptive'] not in ('fixed','adaptive_p','adaptive_rp'):
        raise ValueError('restart_adaptive must be fixed, adaptive_p or adaptive_rp')
    for key in ('restart_length','restart_max_cycles','restart_initial_r','restart_initial_p',
                'restart_p_max','restart_rows_max','restart_probe_count','restart_max_rejections',
                'restart_stagnation_cycles','restart_r_update_interval'):
        if type(c[key]) is not int or c[key]<1: raise ValueError(key+' must be a positive integer')
    ranks=c['restart_r_candidates']
    if not ranks or len(set(ranks))!=len(ranks) or any(type(r) is not int or r<1 for r in ranks):
        raise ValueError('restart_r_candidates must contain distinct positive integers')
    if c['restart_initial_r'] not in ranks: raise ValueError('initial R must be an allowed candidate')
    for key in ('restart_probe_tolerance','restart_geom_threshold','restart_consistency_threshold'):
        if not 0<float(c[key])<1: raise ValueError(key+' must be in (0,1)')
    if not 0<=float(c['restart_pilot_budget_fraction'])<=1:
        raise ValueError('restart_pilot_budget_fraction must be in [0,1]')
    if not math.isfinite(float(c['restart_pilot_seconds_max'])) or c['restart_pilot_seconds_max']<0:
        raise ValueError('restart_pilot_seconds_max must be finite and nonnegative')
    R,P=c['restart_initial_r'],c['restart_initial_p']
    if P>c['restart_p_max'] or R*P>c['restart_rows_max'] or R*P<2*(c['restart_length']+1):
        raise ValueError('Initial TTStack requires 2*(restart_length+1) <= R*P <= restart_rows_max and P <= restart_p_max')
    return c


def _p_bounds(c,R):
    return math.ceil(2*(c['restart_length']+1)/R),min(c['restart_p_max'],c['restart_rows_max']//R)


def tune_next(engine,c,R,P,cycle,probes,diagnostics,cycle_seconds,sketch_cost):
    """Budgeted empirical probe search. All overhead, including Gram, is timed.

    Production and pilot RNG addresses are disjoint. Prefixes share unscaled
    pilot blocks; production always draws a new map, not a winning pilot map.
    The budget is soft because one BLAS contraction cannot be interrupted.
    """
    started=time.perf_counter()
    def spent(): return time.perf_counter()-started
    budget=min(c['restart_pilot_seconds_max'],c['restart_pilot_budget_fraction']*cycle_seconds)
    report=dict(cycle=cycle,old_r=R,old_p=P,mode=c['restart_adaptive'],budget_seconds=budget,
        candidates=[],diagnostic_space='normalized cycle-start/end transformed residual and last two A*v images',
        empirical_only=True,production_draw_independent=True,
        cost_mode='measured_wall_time_with_linear_prefix_extrapolation')
    nr,np_=R,P
    good_cons=diagnostics['consistency']<=c['restart_consistency_threshold']
    geometry_bad=good_cons and diagnostics['geometry_error']>c['restart_geom_threshold']
    if c['restart_adaptive']!='fixed' and geometry_bad:
        _,pmax=_p_bounds(c,R); np_=min(pmax,2*P)
    if c['restart_adaptive']=='fixed': report['reason']='fixed_configuration'
    elif not good_cons: report['reason']='reconstruction_consistency_risk_no_sketch_tuning'
    elif c['restart_adaptive']=='adaptive_p': report['reason']='residual_geometry_rule'
    elif budget<=0: report['reason']='pilot_budget_disabled'
    else:
        normalized=[]; bytes_used=0
        for v in probes[:c['restart_probe_count']]:
            if spent()>=budget: break
            norm=engine.norm(v)
            if norm<=np.finfo(float).tiny: continue
            if bytes_used+engine.bytes(v)>c['basis_mib']*1024**2: break
            normalized.append(engine.scaled(v,1/norm)); bytes_used+=engine.bytes(v)
        if len(normalized) and spent()<budget:
            q=len(normalized); H=np.empty((q,q))
            gram_complete=True
            for i in range(q):
                for j in range(i+1):
                    if spent()>=budget:
                        gram_complete=False; break
                    H[i,j]=H[j,i]=engine.inner(normalized[i],normalized[j])
                if not gram_complete: break
            C=whitener_from_gram(H) if gram_complete else np.empty((q,0))
            report.update(probe_count=q,retained_probe_dimension=C.shape[1],gram_cutoff=1e-10)
            ranks=[R]
            if geometry_bad or cycle%c['restart_r_update_interval']==0:
                ranks=sorted(set([R]+[r for r in (R//2,2*R) if r in c['restart_r_candidates']]))
            current_cost=max(sketch_cost.get('apply',0.),1e-9)
            setup_cost=max(sketch_cost.get('setup',0.),1e-9)
            for r in ranks:
                low,high=_p_bounds(c,r)
                if low>high or spent()>=budget or C.shape[1]==0: continue
                equal=math.ceil(R*P/r)
                ps=sorted(set([low,max(low,min(high,equal)),max(low,min(high,2*equal))]))
                # Projected setup/contractions must fit the remaining soft budget.
                ptop=max(ps); ratio=(ptop*r*r)/(P*R*R)
                predicted=2*ratio*(setup_cost+q*current_cost)
                if predicted>budget-spent():
                    report['candidates'].append(dict(r=r,p=ptop,skipped='predicted_pilot_budget',predicted_seconds=predicted)); continue
                outputs=[]; actual_setup=0.; actual_apply=0.
                for replicate in range(2):
                    if spent()>=budget: break
                    t=time.perf_counter()
                    bank=gaussian_stack(engine.p['shape'],r,ptop,
                        seed_for(c['seed'],2,cycle,r,replicate),c)
                    actual_setup+=time.perf_counter()-t
                    t=time.perf_counter()
                    projected=[]
                    for v in normalized:
                        if spent()>=budget: break
                        projected.append(bank.apply(v).numpy())
                    actual_apply+=time.perf_counter()-t
                    if len(projected)!=q:
                        del bank,projected
                        break
                    Y=np.column_stack(projected)
                    outputs.append(Y.reshape(ptop,r,q)*math.sqrt(ptop))
                    del bank,Y
                if len(outputs)!=2:
                    report['candidates'].append(dict(r=r,p=ptop,skipped='soft_budget_after_first_replicate')); break
                for p in ps:
                    scores=[prefix_score(Y,p,C) for Y in outputs]
                    score=max(s['epsilon_squared_norm'] for s in scores)
                    cost=(actual_setup/2+(c['restart_length']+1)*actual_apply/(2*q))*p/ptop
                    report['candidates'].append(dict(r=r,p=p,rows=r*p,score=score,replicates=scores,
                        passed=score<=c['restart_probe_tolerance'],predicted_cycle_sketch_seconds=cost))
                del outputs
            passing=[v for v in report['candidates'] if v.get('passed')]
            current=next((v for v in passing if (v['r'],v['p'])==(R,P)),None)
            if passing:
                best=min(passing,key=lambda v:v['predicted_cycle_sketch_seconds'])
                if current is None or best['predicted_cycle_sketch_seconds']<.85*current['predicted_cycle_sketch_seconds']:
                    nr,np_=best['r'],best['p']; report['reason']='probe_choice'
                else: nr,np_=R,P; report['reason']='cost_hysteresis_keep_current'
            else: report['reason']='probe_no_candidate_passed_keep_or_increase'
        else: report['reason']='probe_preparation_budget'
    report.update(next_r=nr,next_p=np_,seconds=spent(),soft_budget_exceeded=bool(budget>0 and spent()>budget),
        solver_basis_whitening=False)
    return nr,np_,report


def solve_restarted(problem,cfg,hook=None):
    from .solver import TTArithmetic,core,guard,fused_image,channels,stored_basis_bytes
    from experiments.neumann_large_pc_20261029.tt_problem import (
        memory_snapshot,MemoryBudgetExceeded,sum_round_workspace_bytes,round_workspace_bytes)
    c=validate_restart_config({k:v for k,v in cfg.items() if k!='_memory_stats'})
    if problem.get('index')!=1 or not problem['metadata'].get('symmetric'):
        raise ValueError('Restarted Drazin adapter is restricted to the index-one symmetric Neumann case')
    begun=time.perf_counter(); history=[]; cycles=[]; tuning=[]; engine=None; S=None; x=None
    status='iteration_limit'; failure=None; memory_failure=None; final=None; steps=0; actions=0; fused=0; peak=1
    R,P=c['restart_initial_r'],c['restart_initial_p']; rejected=0; stagnant=0
    reduced_from=None; cooldown=0
    phase={key:0. for key in ('sketch_setup','sketch_rhs','sketch_columns','least_squares',
        'solution_recovery','actual_error_evaluation','restart_setup','tuning')}
    def elapsed(): return time.perf_counter()-begun
    def emit(row):
        row.update(memory=memory_snapshot(),tuning_seconds=phase['tuning'])
        history.append(row)
        if hook: hook(row)
    def measure(value):
        t=time.perf_counter(); ev=engine.evaluate
        rr=ev.transformed_residual(value); nr=ev._norm(rr); nx=engine.norm(value)
        leak=abs(engine.inner(problem['q'],value))
        metrics=dict(backward_error=nr/(ev.norm_A**2*nx+ev.norm_Ab),
            transformed_relative_residual=nr/ev.norm_Ab,transformed_residual_norm=nr,
            solution_norm=nx,generalized_nullspace_component=leak,
            relative_generalized_nullspace_component=leak/max(nx,np.finfo(float).tiny),
            diagnostic_vectors_expanded=False,global_matrix_formed=False)
        phase['actual_error_evaluation']+=time.perf_counter()-t
        return metrics,rr
    def target_met(metrics):
        return metrics['backward_error']<=c['target'] and metrics['relative_generalized_nullspace_component']<=c['target']
    def reconstruct(base,basis,y,tightening=1.):
        # Bound the sum of individual TT truncation budgets in absolute norm.
        # A rank cap may violate the budget: statistics report it and actual
        # transformed residual + nullspace checks govern acceptance regardless.
        L=len(y); out=base
        budget=.05*c['target']*engine.evaluate.norm_Ab/max(engine.evaluate.norm_A**2,np.finfo(float).tiny)
        local=tightening*budget/max(1,L)
        for v,h in zip(basis,y):
            guard(c,'Restart deterministic solution sum',sum_round_workspace_bytes([out,v],[1.,float(h)],rank_cap=c['rank_cap']))
            raw=core.ttn_linear_combination([out,v],[1.,float(h)])
            norm=engine.norm(raw)
            eps=min(tightening*c['update_eps'],local/max(norm,np.finfo(float).tiny))
            guard(c,'Restart solution direct TT-SVD',round_workspace_bytes(raw,rank_cap=c['rank_cap']))
            out=engine.update.round(raw,eps)
        return engine._remove_solution_nullspace(out,'Restart TT-SVD')
    try:
        engine=TTArithmetic(problem,c,method='tt_sdgmres_restart')
        x=engine.zero; final,r=measure(x)
        emit(dict(iteration=0,arnoldi_steps=0,correction_dimension=0,algorithm_seconds=0.,
            rank=1,basis_rank=None,cycle=0,cycle_iteration=0,sketch_r=R,sketch_p=P,
            sketch_rows=R*P,event='initial',**final))
        if target_met(final): status='actual_target_met'
        for cycle in range(1,c['restart_max_cycles']+1):
            if status=='actual_target_met': break
            if elapsed()>=c['max_seconds']: status='time_limit'; break
            if steps>=c['maxit']: status='iteration_limit'; break
            cycle_start=time.perf_counter(); base=x; start_r=r; start_metrics=dict(final)
            rho0=final['transformed_residual_norm']; best=None; probes_tail=[]
            t=time.perf_counter(); initial=engine.rounded(r); initial=engine._remove_solution_nullspace(initial,'Restart initial direction')
            beta=engine.norm(initial)
            if beta<=np.finfo(float).tiny: status='breakdown'; break
            basis=[engine.scaled(initial,1/beta)]; del initial
            phase['restart_setup']+=time.perf_counter()-t
            t=time.perf_counter(); production_seed=seed_for(c['seed'],1,cycle,R)
            S=gaussian_stack(problem['shape'],R,P,production_seed,c); setup=time.perf_counter()-t
            phase['sketch_setup']+=setup
            t=time.perf_counter(); g=S.apply(start_r).numpy(); rhs_time=time.perf_counter()-t
            phase['sketch_rhs']+=rhs_time
            columns=[]; B=None; y=None
            last_diag=dict(geometry_error=0.,consistency=0.); reason='cycle_length'; coltime=0.
            apply_time=rhs_time; apply_calls=1
            max_local=min(c['restart_length'],c['maxit']-steps)
            for local in range(1,max_local+1):
                if elapsed()>=c['max_seconds']: status='time_limit'; reason='time_limit'; break
                active=stored_basis_bytes(engine,basis,[])
                if active>c['basis_mib']*1024**2:
                    raise MemoryBudgetExceeded(dict(phase='restart stored basis',estimated_additional_bytes=active,
                        limit_bytes=c['basis_mib']*1024**2,reason='stored_basis_budget',**memory_snapshot()))
                v=basis[-1]; raw=engine.a(v); actions+=1
                # Direct contraction before any TT truncation; do not form A^2 v.
                t=time.perf_counter(); image=fused_image(S,raw,problem['scale'],channels(len(problem['shape']),1),c)
                dt=time.perf_counter()-t; phase['sketch_columns']+=dt; coltime+=dt; fused+=1
                columns.append(image.numpy()); B=np.column_stack(columns)
                t=time.perf_counter(); y,_,lsrank,svals=np.linalg.lstsq(B,g,rcond=1e-12)
                phase['least_squares']+=time.perf_counter()-t
                if not np.isfinite(y).all(): raise FloatingPointError('Nonfinite restart least squares')
                skres=g-B@y
                t=time.perf_counter(); candidate=reconstruct(base,basis,y)
                phase['solution_recovery']+=time.perf_counter()-t
                cm,cr=measure(candidate); steps+=1; peak=max(peak,engine.rank(v),engine.rank(candidate))
                t=time.perf_counter(); actual_sk=S.apply(cr).numpy()
                phase['sketch_rhs']+=time.perf_counter()-t
                apply_time+=time.perf_counter()-t; apply_calls+=1
                rho=cm['transformed_residual_norm']; target_floor=c['target']*engine.evaluate.norm_Ab
                last_diag=dict(geometry_error=abs(float(np.linalg.norm(actual_sk))/max(rho,np.finfo(float).tiny)-1),
                    consistency=float(np.linalg.norm(actual_sk-skres))/max(float(np.linalg.norm(actual_sk)),target_floor,np.finfo(float).tiny))
                retries=0
                while last_diag['consistency']>c['restart_consistency_threshold'] and retries<2 and not target_met(cm):
                    retries+=1
                    t=time.perf_counter(); candidate=reconstruct(base,basis,y,tightening=10.**(-retries))
                    phase['solution_recovery']+=time.perf_counter()-t
                    cm,cr=measure(candidate); rho=cm['transformed_residual_norm']
                    t=time.perf_counter(); actual_sk=S.apply(cr).numpy(); dt=time.perf_counter()-t
                    phase['sketch_rhs']+=dt; apply_time+=dt; apply_calls+=1
                    last_diag=dict(geometry_error=abs(float(np.linalg.norm(actual_sk))/max(rho,np.finfo(float).tiny)-1),
                        consistency=float(np.linalg.norm(actual_sk-skres))/max(float(np.linalg.norm(actual_sk)),target_floor,np.finfo(float).tiny))
                peak=max(peak,engine.rank(candidate))
                if best is None or rho<best[1]['transformed_residual_norm']: best=(candidate,cm,cr,local,dict(last_diag))
                emit(dict(iteration=steps,arnoldi_steps=steps,correction_dimension=local,cycle=cycle,
                    cycle_iteration=local,sketch_r=R,sketch_p=P,sketch_rows=R*P,sketch_seed=production_seed,
                    event='iteration',algorithm_seconds=elapsed(),rank=engine.rank(candidate),basis_rank=engine.rank(v),
                    reconstruction_retries=retries,
                    preconditioned_direction_rank=engine.rank(v),candidate_available=True,
                    residual_model='direct_S_A_squared_V_plus_base',ls_rank=int(lsrank),
                    ls_condition=float(svals[0]/svals[-1]) if len(svals) and svals[-1]>0 else None,
                    model_relative_residual=float(np.linalg.norm(skres))/max(float(np.linalg.norm(g)),np.finfo(float).tiny),
                    actual_target_met=target_met(cm),active_basis_bytes=active,retained_tt_basis_count=len(basis),
                    solution_recovery='sequential_absolute_budget_TT_SVD',stta_captures=0,
                    orthogonalization='ell_1',**last_diag,**cm))
                probes_tail=(probes_tail+[raw])[-2:]
                if target_met(cm):
                    best=(candidate,cm,cr,local,dict(last_diag)); status='actual_target_met'; reason='target'; break
                if last_diag['consistency']>c['restart_consistency_threshold']:
                    reason='reconstruction_consistency_risk'; break
                if lsrank<local: reason='small_ls_rank_deficient'; break
                if local==max_local: break
                raw_norm=engine.norm(raw); w=engine.rounded(raw)
                h=engine.inner(v,w); w=engine.sub(w,v,h); hn=engine.norm(w)
                if not math.isfinite(hn): raise FloatingPointError('Nonfinite Arnoldi remainder')
                if hn<=64*np.finfo(float).eps*max(raw_norm,np.finfo(float).tiny):
                    reason='breakdown'; break
                basis.append(engine.scaled(w,1/hn))
            improved=best is not None and best[1]['transformed_residual_norm']<rho0*(1-1e-12)
            accepted=bool(improved or (best is not None and target_met(best[1])))
            if accepted:
                x,final,r,selected_local,last_diag=best; rejected=0
                gamma=final['transformed_residual_norm']/rho0
                stagnant=stagnant+1 if gamma>.99 else 0
            else:
                x,final,r=base,start_metrics,start_r; rejected+=1; gamma=1.
                selected_local=0
                if best is not None: last_diag=best[4]
            emit(dict(iteration=steps,arnoldi_steps=steps,correction_dimension=selected_local,
                cycle=cycle,cycle_iteration=len(columns),sketch_r=R,sketch_p=P,sketch_rows=R*P,
                sketch_seed=production_seed,event='cycle_end',cycle_accepted=accepted,
                algorithm_seconds=elapsed(),rank=engine.rank(x),basis_rank=engine.rank(basis[-1]),
                solution_recovery='sequential_absolute_budget_TT_SVD',stta_captures=0,
                orthogonalization='ell_1',actual_target_met=target_met(final),**final))
            cycles.append(dict(cycle=cycle,first_iteration=steps-len(columns)+1,last_iteration=steps,
                r=R,p=P,rows=R*P,sketch_seed=production_seed,accepted=accepted,
                selected_cycle_iteration=selected_local,diagnostic_candidate_accepted=accepted,
                start_transformed_residual=rho0,end_transformed_residual=final['transformed_residual_norm'],
                gamma=gamma,reason=reason,seconds=time.perf_counter()-cycle_start,**last_diag))
            # Release the full cycle basis before spending a tuning budget.
            del basis,columns,B,y,best
            if status in ('actual_target_met','time_limit') or steps>=c['maxit']: break
            if rejected>=c['restart_max_rejections']: status='restart_rejected'; break
            if stagnant>=c['restart_stagnation_cycles']: status='restart_stagnation'; break
            if cycle==c['restart_max_cycles']: status='restart_cycle_limit'; break
            if elapsed()>=c['max_seconds']: status='time_limit'; break
            oldR,oldP=R,P
            if reduced_from is not None and not accepted:
                R,P=reduced_from; reduced_from=None; cooldown=2
                tune=dict(cycle=cycle,old_r=oldR,old_p=oldP,next_r=R,next_p=P,
                    reason='reduced_rows_rejected_rollback',seconds=0.,cooldown_remaining=cooldown,
                    candidates=[],empirical_only=True)
            else:
                reduced_from=None
                R,P,tune=tune_next(engine,c,R,P,cycle,[start_r,r]+probes_tail,last_diag,
                    time.perf_counter()-cycle_start,dict(setup=setup,apply=apply_time/apply_calls))
                if R*P<oldR*oldP:
                    if not accepted or cooldown:
                        R,P=oldR,oldP; tune.update(next_r=R,next_p=P,reason='rejected_or_cooldown_no_downsize')
                    else: reduced_from=(oldR,oldP)
                cooldown=max(0,cooldown-1)
                tune['cooldown_remaining']=cooldown
            phase['tuning']+=tune['seconds']; tuning.append(tune)
            del probes_tail,S
            S=None
        if steps>=c['maxit'] and status not in ('actual_target_met','time_limit'): status='iteration_limit'
    except (MemoryError,RuntimeError,ValueError,FloatingPointError,OSError,np.linalg.LinAlgError) as exc:
        failure=f'{type(exc).__name__}: {exc}'
        status='resource_limit' if isinstance(exc,MemoryError) else 'error'
        if isinstance(exc,MemoryError): memory_failure=getattr(exc,'evidence',dict(reason='allocator_failure',**memory_snapshot()))
    stats=engine.stats() if engine else None
    if stats is not None:
        stats['solution_recovery']=dict(method='sequential_absolute_budget_TT_SVD',stta_enabled=False,
            nullspace_projection='rank_reserved_exact_neumann_projection',rank_cap_may_violate_requested_budget=True)
    summary=dict(method='tt_sdgmres_restart',seed=c['seed'],status=status,failure=failure,
        iterations=steps,returned_correction_dimension=cycles[-1]['last_iteration']-cycles[-1]['first_iteration']+1 if cycles else 0,
        algorithm_seconds=elapsed(),phase_seconds=phase,final_metrics=final,
        actual_accuracy_target_met=bool(final and target_met(final)),rank_cap=c['rank_cap'],
        peak_basis_rank=peak,statistics=stats,A_actions=actions+fused,materialized_A_actions=actions,
        fused_A_sketches=fused,action_counter_scope='Arnoldi only; actual residual/restart verification actions timed separately',
        incomplete_orthogonalization_window=1,stta_enabled=False,kr_adaptive_enabled=False,
        preconditioner='none',system='restart r=A(b-A*x_base), min ||S*r-S*A^2*V*y||; x=x_base+V*y',
        restarting=True,whitening=False,operator_reuse=False,probe_gram_whitening=True,
        restart_length=c['restart_length'],restart_adaptive=c['restart_adaptive'],cycles=cycles,tuning_history=tuning,
        outer_sketch=dict(distribution='Gaussian_TTStack',within_cycle_fixed=True,independent_production_and_pilot=True),
        memory_diagnostics=dict(failure=memory_failure,guard_statistics=c.get('_memory_stats',{}),final=memory_snapshot()),
        timing='All setup, TT operations, actual residual evaluations and cycle-boundary tuning included; common RHS assembly excluded',
        theory_scope='Index-one symmetric Neumann adapter; empirical probe score is not an OSE certificate')
    return dict(summary=summary,history=history,solution=x)
