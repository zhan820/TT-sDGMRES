"""TT-sDGMRES paired experiment with periodic sign-function action correction.

All large objects are TT cores. The spectral/nullspace oracle appears only in
audit(); M7Action receives only a callable A, a shift and numerical budgets.
The existing sketch-select q=4 basis generator and KRP rounder are reused.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
import sys, time, math, json, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
for _folder in ('sketch_comparison_20261018', 'sketch_scaling_20261018',
                'ttstack_paper_sync_20261018', 'sketch_select_orth_20261019'):
    sys.path.insert(0, str(ROOT/'experiments'/_folder))
import problem_solver as common
from bounded_sketches import make_bounded_sketch
from fused_sketch import apply_operator_chain
from orthogonalization import SketchSelectOrthogonalizer
import numpy as np
import scipy.linalg as la
import torch
torch.set_num_threads(1)
core = common.core


def exact_sum(xs, weights):
    return core.ttn_linear_combination(xs, weights)


def trim_map(skmap,rows):
    import math
    assert skmap.rows==480 and skmap.blocks==60 and skmap.block_rank==8
    if rows==480:
        return
    assert rows==100
    skmap.blocks=13
    skmap.rows=104
    skmap.scale=math.sqrt(8./100.)
    skmap.cores=tuple(c[:13].clone() for c in skmap.cores)
    skmap.storage_bytes=sum(c.element_size()*c.numel() for c in skmap.cores)
    skmap.metadata.update(blocks=13,rows=104,retained_rows=100,final_scale=skmap.scale,
                          storage_bytes=skmap.storage_bytes)
    physical=skmap.apply
    skmap.apply=lambda x:physical(x)[:100]


def stable_norm(x):
    value = core.ttn_norm(x)
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite TT-QR norm')
    return value


def rounder(seed, cap):
    return common.KRPRounder(core, seed, initial_block=32, increment=32,
                             validation_samples=16, safety_factor=.5, max_rank=cap)


class M7Action:
    """Fixed-budget, fully reorthogonalized TT Arnoldi sign action.

    P_sigma x = (x + sign(A-sigma I)x)/2. No projector oracle, no null vector,
    no inverse of a large matrix. Small signm is evaluated on the stored H.
    TT truncation defects are not asserted to vanish. A fixed Krylov budget is
    NOT an action-error certificate, even when all small Ritz values are >0.
    """
    def __init__(self, action, sigma, max_dim=48, eps=1e-11, rank_cap=160,
                 seed=901, max_seconds=90, max_bytes=192*1024**2, output_eps=None):
        self.action, self.sigma = action, sigma
        self.max_dim, self.eps, self.rank_cap = max_dim, eps, rank_cap
        self.seed, self.max_seconds, self.max_bytes = seed, max_seconds, max_bytes
        self.output_eps=output_eps
        self.calls = 0
        self.logs = []

    def __call__(self, x):
        start = time.perf_counter()
        self.calls += 1
        info = dict(call=self.calls, status='running', function_dimension=0,
                    A_actions=0, tt_rounds=0, peak_rank=max(x.ranks),
                    action_error_certified=False, sigma=self.sigma)
        self.logs.append(info)
        rr = rounder(self.seed + self.calls*1009, self.rank_cap)
        try:
            beta = stable_norm(x)
            if beta == 0:
                info['status'] = 'zero_input'
                return x.copy()
            U = [x.scaled(1/beta)]
            H = np.zeros((self.max_dim+1, self.max_dim))
            for j in range(self.max_dim):
                if time.perf_counter()-start > self.max_seconds:
                    raise TimeoutError('M7 function-action time limit')
                av = self.action(U[j]); info['A_actions'] += 1
                # Two full MGS passes, each combined using TT KRP sum-round.
                coeff = np.array([core.ttn_inner(v, av) for v in U])
                H[:j+1,j] += coeff
                w = rr.sum_round([av]+U, [1.]+(-coeff).tolist(), self.eps)
                coeff2 = np.array([core.ttn_inner(v, w) for v in U])
                H[:j+1,j] += coeff2
                w = rr.sum_round([w]+U, [1.]+(-coeff2).tolist(), self.eps)
                wn = stable_norm(w)
                H[j+1,j] = wn
                m = j+1
                info.update(function_dimension=m,
                            peak_rank=max(info['peak_rank'], max(w.ranks)))
                if wn <= 1e-13 * max(stable_norm(av), 1e-30):
                    info['status'] = 'numerical_breakdown_uncertified'
                    break
                if m == self.max_dim:
                    info['status'] = 'fixed_budget_uncertified'
                    break
                nxt = w.scaled(1/wn)
                if sum(v.storage*8 for v in U)+nxt.storage*8 > self.max_bytes:
                    raise MemoryError('M7 retained TT basis limit')
                U.append(nxt)
            Hm = H[:m,:m]
            shifted = Hm - self.sigma*np.eye(m)
            eig = la.eigvals(shifted)
            info.update(ritz_min_real=float(np.min(eig.real)),
                        ritz_max_real=float(np.max(eig.real)),
                        negative_ritz_count=int(np.sum(eig.real<0)),
                        hessenberg_last_subdiagonal=float(H[m,m-1]))
            sign = la.signm(shifted)
            if np.iscomplexobj(sign):
                if np.linalg.norm(sign.imag)>1e-9*max(1.,np.linalg.norm(sign.real)):
                    raise FloatingPointError('Unexpected complex sign action')
                sign = sign.real
            weights = .5*beta*(np.eye(m)[:,0]+sign[:,0])
            # Avoid artificial roundoff perturbations for an exactly identity
            # small spectral filter; this is not a convergence certificate.
            if np.linalg.norm(sign-np.eye(m)) < 1e-14:
                y = x.copy()
                info['small_filter_identity'] = True
            else:
                y = rr.sum_round(U[:m], weights.tolist(), self.eps)
                info['small_filter_identity'] = False
            if self.output_eps is not None:
                y=rr.round(y,self.output_eps)
            info['peak_rank'] = max(info['peak_rank'], max(y.ranks))
            return y
        except Exception as exc:
            info.update(status='failed', error=repr(exc))
            raise
        finally:
            info['seconds'] = time.perf_counter()-start
            info['tt_rounds'] = rr.stats['calls']
            info['peak_rank'] = max(info['peak_rank'],rr.stats['max_output_rank'])
            info['round_stats'] = dict(rr.stats)


def make_problem(n=12, d=7, seed=102):
    p = common.setup_problem(n,d,seed,family='neumann')
    eig = (2-2*np.cos(np.pi*np.arange(n)/n))/(4*d)
    p['gap'] = float(eig[1]); p['operator_norm'] = float(d*eig[-1])
    return p


def operator_audit(p):
    q = p['constant']; ref = p['reference']; a = p['action']
    return dict(**p['metadata'], gap=p['gap'], spectral_max=p['operator_norm'],
                sigma=p['gap']/2, zero_multiplicity=1,
                null_action_norm=stable_norm(a(q)),
                reference_null_coefficient=core.ttn_inner(q,ref),
                index_argument='Each local connected path Laplacian is symmetric PSD with one zero. '
                'Its Kronecker sum has exactly one semisimple zero; index=1.',
                spectral_split='0 < sigma=gap/2 < every nonzero eigenvalue',
                global_dense_allocations=False)


def audit(p,x):
    """Offline oracle metrics; no result controls the solver or M7."""
    ref,q,a = p['reference'],p['constant'],p['action']
    err = core.ttn_axpy(x,ref,-1.,eps=None)
    nc = core.ttn_inner(q,x)
    correct = core.ttn_axpy(err,q,-nc,eps=None)
    r = core.ttn_axpy(p['b'],a(x),-1.,eps=None)
    tr = a(r)
    nr,nx = stable_norm(r),stable_norm(x)
    nb,ng = stable_norm(p['b']),stable_norm(a(p['b']))
    refn = stable_norm(ref)
    return dict(drazin_relative_error=stable_norm(err)/refn,
                null_relative_error=abs(nc)/refn,
                null_coefficient=nc,
                correct_space_relative_error=stable_norm(correct)/refn,
                true_transformed_residual=stable_norm(tr)/ng,
                transformed_backward_error=stable_norm(tr)/
                    (p['operator_norm']**2*nx+ng),
                ordinary_backward_error=nr/(p['operator_norm']*nx+nb),
                max_solution_rank=max(x.ranks),solution_norm=nx)


def projection_audit(p,before,after):
    coeff = core.ttn_inner(p['constant'],before)
    oracle = core.ttn_axpy(before,p['constant'],-coeff,eps=None)
    diff = core.ttn_axpy(after,oracle,-1.,eps=None)
    return dict(oracle_action_relative_error=stable_norm(diff)/max(stable_norm(before),1e-300),
                input_null_absolute=abs(coeff),
                output_null_absolute=abs(core.ttn_inner(p['constant'],after)))


def _stamp():
    if core.get_tt_device().type == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter()


def solve(p,cfg,arm,repeat,out):
    """Unrestarted original q=4 basis; corrected iterate changes only anchor.

    At correction: x_anchor <- M7(x_current), g <- A^a(b-A*x_anchor).
    Existing TT basis and SA^(a+1)V stay unchanged. Old LS coefficients are
    discarded; next LS uses refreshed Sg. No old Hessenberg coefficient is
    used to represent a modified basis vector. Direct images define the LS.
    """
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    start=_stamp(); offline=0.; audit_actions=0
    timer=common._Timer(); hist=[]; steps=[]; saved=[]; x=None
    seed=cfg['seeds'][repeat-1]
    local=rounder(seed,cfg['rank_cap'])
    final=rounder(seed+1000003,cfg['rank_cap'])
    online_actions=0; fused_layers=0; peak_rank=1; max_defect=0.; basis=[]
    columns=[]; anchor=None; status='iteration_limit'; phase='setup'; failure=None
    def elapsed(): return _stamp()-start-offline
    def action(x):
        nonlocal online_actions
        online_actions+=1
        return p['action'](x)
    assert arm=='plain'
    from types import SimpleNamespace
    m7=SimpleNamespace(calls=0,logs=[])
    def add_record(k,event,xx,sketch_residual,extra=None):
        nonlocal check_s,n_checks
        if k:
            tcheck=_stamp()
            residual=core.ttn_axpy(p['b'],action(xx),-1.,eps=None)
            metrics=dict(true_transformed_residual=stable_norm(action(residual))/gn)
            check_s+=_stamp()-tcheck
            n_checks+=1
        else:
            metrics=dict(true_transformed_residual=1.)
        row=dict(arm=arm,repeat=repeat,seed=seed,iteration=k,event=event,
                 elapsed_online_seconds=elapsed(),elapsed_wall_seconds=_stamp()-start,
                 audit_seconds=offline,sketched_relative_residual=sketch_residual,
                 A_actions=online_actions,A_fused_layers=fused_layers,
                 tt_rounds=local.stats['calls']+final.stats['calls']+
                 sum(z['tt_rounds'] for z in m7.logs),m7_calls=m7.calls,
                 m7_seconds=sum(z['seconds'] for z in m7.logs),
                 max_tt_rank=max(peak_rank,max(xx.ranks),
                                 max([z['peak_rank'] for z in m7.logs] or [1])),
                 max_arnoldi_relative_defect=max_defect,**metrics)
        if extra: row.update(extra)
        hist.append(row)
        row['basis_rank']=max((max(v.ranks) for v in basis),default=0)
        row['basis_bytes']=sum(v.storage*8 for v in basis)
        row['solution_rank']=max(xx.ranks)
        row.update(main_map_s=main_map_s,aux_map_s=timer.times['selection_sketch'],
                   selector_s=timer.times['selection_small'],main_ls_s=main_ls_s,check_s=check_s,n_checks=n_checks,
                   forced_splits=local.stats['forced_splits'],forced_calls=local.stats['forced_calls'],
                   final_forced_splits=final.stats['forced_splits'],final_forced_calls=final.stats['forced_calls'],
                   last_basis_rank=max(basis[-1].ranks) if basis else 0,
                   at_limit_calls=local.stats['at_limit_calls'],
                   ls_rank=int(ls_rank) if k else 0,sv_ratio=float(svs[-1]/svs[0]) if k and svs[0] else 0.)
        if k and (k%20==0 or event=='terminal_candidate' or k in (10,90,101)):
            print('TT_CHECK',k,'rel',format(row['true_transformed_residual'],'.5g'),'sk',format(sketch_residual,'.4g'),'rank',row['basis_rank'],'sec',round(elapsed(),3),'MiB',round(row['basis_bytes']/2**20,1),'checks',n_checks,'maps',round(main_map_s+timer.times['selection_sketch'],3),flush=True)
        with (out/'history.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
        saved[:]=[(k,event,[g.detach().cpu().numpy().copy() for g in xx.cores])]
        return row
    try:
        setup_start=_stamp()
        S=make_bounded_sketch('otts_r8',p['shape'],cfg['rows'],seed+31,
                             max_workspace_bytes=64*1024**2)
        theta=make_bounded_sketch('otts_r8',p['shape'],cfg['rows'],seed+59,
                                 max_workspace_bytes=64*1024**2)
        trim_map(S,cfg['main_rows'])
        trim_map(theta,cfg['aux_rows'])
        for skmap in (S, theta):
            skmap.cores=tuple(t.to(p['b'].device) for t in skmap.cores)
            skmap.metadata['device']=str(p['b'].device)
        orth=SketchSelectOrthogonalizer(common,theta,budget=4)
        setup_seconds=_stamp()-setup_start
        g=action(p['b']); gn=stable_norm(g)
        tmap=time.perf_counter()
        sg=common._as_numpy(S.apply(g)); sgn=float(la.norm(sg))
        assert len(sg)==cfg['main_rows']
        main_map_s=time.perf_counter()-tmap
        main_ls_s=0.; check_s=0.; n_checks=0
        x=p['b'].scaled(0.)
        add_record(0,'initial',x,1.)
        basis=[orth.initialize(g,timer)]
        assert len(orth.cache.columns[0])==cfg['aux_rows']
        for j in range(cfg['maxit']):
            k=j+1
            if j and elapsed()>=cfg['seconds']:
                status='time_limit'; break
            phase='image_sketch'
            tmap=time.perf_counter()
            projected=apply_operator_chain(S,p['operator_cores'],basis[j],2)
            columns.append(common._as_numpy(projected[:cfg['main_rows']]))
            main_map_s+=time.perf_counter()-tmap
            tls=time.perf_counter()
            fused_layers+=2
            W=np.column_stack(columns)
            y,_,ls_rank,svs=la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd')
            sk=float(la.norm(W@y-sg)/sgn)
            main_ls_s+=time.perf_counter()-tls
            check=(k%10==0 or sk<=cfg['tol'] or k==cfg['maxit'] or elapsed()>cfg['seconds'])
            if check:
                phase='reconstruction'
                xs=basis[:k]+([] if anchor is None else [anchor])
                weights=y.tolist()+([] if anchor is None else [1.])
                x=final.sum_round(xs,weights,cfg['solution_eps'])
                peak_rank=max(peak_rank,max(x.ranks))
                before=add_record(k,'pre_m7' if arm=='m7_every10' and k%10==0 else 'iterate',x,sk)
                if arm=='m7_every10' and k%10==0:
                    phase='m7_action'
                    previous=x
                    x=m7(x)
                    tt=_stamp()
                    pa=projection_audit(p,previous,x)
                    offline+=_stamp()-tt
                    m7.logs[-1].update(pa,outer_iteration=k)
                    phase='refresh_after_m7'
                    anchor=x
                    r=core.ttn_axpy(p['b'],action(anchor),-1.,eps=None)
                    g=action(r)
                    sg=common._as_numpy(S.apply(g))
                    sk=float(la.norm(sg)/sgn)
                    y=np.zeros(k)  # obsolete coefficients are never reused
                    before=add_record(k,'post_m7',x,sk,pa)
                # Common acceptance test uses only operator actions and sketches.
                # Offline reference/nullspace metrics are NEVER consulted.
                phase='true_residual_check'
                rel=before['true_transformed_residual']
                if sk<=cfg['tol'] and rel<=cfg['tol']:
                    status='converged_transformed_residual'; break
                if elapsed()>cfg['seconds']:
                    status='time_limit'; break
            if k==cfg['maxit']: break
            if elapsed()>=cfg['seconds']:
                status='time_limit'; break
            phase='basis_generation'
            av=action(basis[j])
            vi,wn=orth(av,basis,local,cfg['round_eps'],'pure_rr',timer)
            if vi is None:
                status='basis_breakdown'; break
            peak_rank=max(peak_rank,max(vi.ranks))
            if cfg['basis_bytes'] is not None and sum(v.storage*8 for v in basis)+vi.storage*8>cfg['basis_bytes']:
                status='basis_storage_limit'; break
            info=orth.steps[-1]
            if k%10==0:
                tt=_stamp()
                f=exact_sum([av]+[basis[i] for i in info['selected_indices']]+[vi],
                            [1.]+[-v for v in info['selected_coefficients']]+[-wn])
                defect=stable_norm(f)/max(stable_norm(av),1e-300)
                max_defect=max(max_defect,defect)
                steps.append(dict(iteration=k,relative_arnoldi_defect=defect,
                                  selected_indices=info['selected_indices']))
                offline+=_stamp()-tt
            basis.append(vi)
            del av
            if k%10==0: del f
    except Exception as exc:
        status='failed'; failure=dict(phase=phase,error=repr(exc),traceback=traceback.format_exc())
    if status!='time_limit' and columns and (not hist or hist[-1]['iteration']<len(columns)) and (not failure or 'rank cap' in failure['error'] and failure['phase']=='basis_generation'):
        # Resource exits between checkpoints still preserve the final available
        # least-squares iterate, rather than labeling an earlier sample final.
        try:
            used=basis[:len(columns)]+([] if anchor is None else [anchor])
            weights=y.tolist()+([] if anchor is None else [1.])
            x=final.sum_round(used,weights,cfg['solution_eps'])
            peak_rank=max(peak_rank,max(x.ranks))
            add_record(len(columns),'terminal_candidate',x,sk)
        except Exception as exc:
            if failure is None:
                failure=dict(phase='terminal_reconstruction',error=repr(exc),traceback=traceback.format_exc())
                status='failed'
    elapsed_end=elapsed()
    if x is not None and hist:
        # Preserve the last completed candidate on failure/time/resource limits.
        last=hist[-1]
    else: last={}
    summary=dict(arm=arm,repeat=repeat,seed=seed,status=status,
                 attempted_iterations=len(columns),last_completed_iteration=last.get('iteration',0),
                 online_seconds=elapsed_end,total_wall_seconds=_stamp()-start,
                 offline_audit_seconds=offline,setup_seconds=locals().get('setup_seconds',0.),
                 projection_seconds=sum(z['seconds'] for z in m7.logs),m7_calls=m7.calls,
                 function_dimensions=[z['function_dimension'] for z in m7.logs],
                 function_A_actions=sum(z['A_actions'] for z in m7.logs),
                 A_actions=online_actions,A_fused_layers=fused_layers,
                 audit_A_actions=audit_actions,
                 tt_rounds=local.stats['calls']+final.stats['calls']+sum(z['tt_rounds'] for z in m7.logs),
                 max_tt_rank=max(peak_rank,max([z['peak_rank'] for z in m7.logs] or [1])),
                 max_arnoldi_relative_defect=max_defect,
                 basis_storage_bytes=sum(v.storage*8 for v in basis),
                 local_round_stats=dict(local.stats),final_round_stats=dict(final.stats),
                 last_metrics={z:last.get(z) for z in ('drazin_relative_error','null_relative_error',
                    'correct_space_relative_error','true_transformed_residual','transformed_backward_error')},
                 main_map_s=main_map_s,aux_map_s=timer.times['selection_sketch'],
                   selector_s=timer.times['selection_small'],main_ls_s=main_ls_s,check_s=check_s,n_checks=n_checks,
                 failure=failure,global_dense_allocations=False,selected_indices=[i['selected_indices'] for i in orth.steps])
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'m7_actions.json').write_text(json.dumps(m7.logs,indent=2),encoding='utf-8')
    (out/'arnoldi_audit.json').write_text(json.dumps(steps,indent=2),encoding='utf-8')

    summary['_solution']=x
    return summary
