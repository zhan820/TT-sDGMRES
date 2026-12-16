"""TT-sDGMRES with optional one-shot final sign-function projection.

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


def stable_norm(x):
    value = core.ttn_norm(x)
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite TT-QR norm')
    return value


def rounder(seed, cap):
    return common.KRPRounder(core, seed, initial_block=8, increment=8,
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
                # Each of the two passes gathers all inner products before one sum-round.
                w = av
                for _ in range(2):
                    coeff = np.array([core.ttn_inner(v, w) for v in U])
                    H[:j+1,j] += coeff
                    weights = [1.]+(-coeff).tolist()
                    try:
                        w = rr.sum_round([w]+U, weights, self.eps)
                    except common._RR.RandomRoundFailure:
                        # Near exact cancellation a relative rounding test can
                        # fail even for a single eigenmode. Check for genuine
                        # breakdown without forming an unbounded formal TT sum.
                        if j or 2*(w.storage+U[0].storage)*8 > self.max_bytes:
                            raise
                        wn = stable_norm(exact_sum([w]+U, weights))
                        if wn > 1e-13*max(stable_norm(av), 1e-30):
                            raise
                        info['verified_breakdown'] = True
                        break
                else:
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
            margin = float(np.min(np.abs(eig.real)))
            info['ritz_margin'] = margin
            if margin <= 100*np.finfo(float).eps*max(1.,la.norm(shifted,2)):
                raise ArithmeticError('A Ritz value lies on the M7 separation line')
            sign = la.signm(shifted)
            if not np.isfinite(sign).all() or la.norm(sign@sign-np.eye(m)) > 1e-8:
                raise ArithmeticError('Invalid matrix sign on the reduced space')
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


ARMS=('plain','m7_final','m7_every10')


def solve(p,cfg,arm,repeat,out):
    """Use the same outer iteration for plain and m7_final.

    m7_final projects only after leaving the outer loop, then verifies the
    returned TT vector. The m7_every10 arm reproduces the legacy experiment.
    """
    if arm not in ARMS:
        raise ValueError(f'Unknown M7 arm: {arm}')
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    if (out/'history.jsonl').exists() or (out/'summary.json').exists():
        raise FileExistsError(f'Use a fresh run directory: {out}')
    start=time.perf_counter(); offline=0.; audit_actions=0
    timer=common._Timer(); hist=[]; steps=[]; saved=[]; x=None
    seed=cfg['seeds'][repeat-1]
    local=rounder(seed,cfg['rank_cap'])
    final=rounder(seed+1000003,cfg['rank_cap'])
    online_actions=0; fused_layers=0; peak_rank=1; max_defect=0.; basis=[]
    columns=[]; anchor=None; status='iteration_limit'; phase='setup'; failure=None
    def elapsed(): return time.perf_counter()-start-offline
    def action(x):
        nonlocal online_actions
        online_actions+=1
        return p['action'](x)
    m7=M7Action(action,p['gap']/2,max_dim=cfg['function_dim'],
                eps=cfg['function_round_eps'],rank_cap=cfg['rank_cap'],
                seed=seed+7000001,max_seconds=cfg['function_seconds'],
                output_eps=cfg['round_eps'] if arm=='m7_every10' else None)
    def add_record(k,event,xx,sketch_residual,extra=None):
        nonlocal offline,audit_actions
        tt=time.perf_counter()
        metrics=audit(p,xx); audit_actions+=3
        offline+=time.perf_counter()-tt
        row=dict(arm=arm,repeat=repeat,seed=seed,iteration=k,event=event,
                 elapsed_online_seconds=elapsed(),elapsed_wall_seconds=time.perf_counter()-start,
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
        with (out/'history.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
        saved.append((k,event,[g.numpy().copy() for g in xx.cores]))
        return row
    try:
        setup_start=time.perf_counter()
        S=make_bounded_sketch('otts_r8',p['shape'],cfg['rows'],seed+31,
                             max_workspace_bytes=64*1024**2)
        theta=make_bounded_sketch('otts_r8',p['shape'],cfg['rows'],seed+59,
                                 max_workspace_bytes=64*1024**2)
        orth=SketchSelectOrthogonalizer(common,theta,budget=4)
        setup_seconds=time.perf_counter()-setup_start
        g=action(p['b']); gn=stable_norm(g)
        sg=common._as_numpy(S.apply(g)); sgn=float(la.norm(sg))
        x=p['constant'].scaled(0.)
        add_record(0,'initial',x,1.)
        basis=[orth.initialize(g,timer)]
        for j in range(cfg['maxit']):
            k=j+1
            phase='image_sketch'
            columns.append(common._as_numpy(apply_operator_chain(S,p['operator_cores'],basis[j],2)))
            fused_layers+=2
            W=np.column_stack(columns)
            y=la.lstsq(W,sg,cond=None,check_finite=False,lapack_driver='gelsd')[0]
            sk=float(la.norm(W@y-sg)/sgn)
            check=(k%10==0 or sk<=cfg['tol'] or k==cfg['maxit'] or elapsed()>cfg['seconds'])
            if check:
                phase='reconstruction'
                xs=basis[:k]+([] if anchor is None else [anchor])
                weights=y.tolist()+([] if anchor is None else [1.])
                x=final.sum_round(xs,weights,cfg['round_eps'])
                peak_rank=max(peak_rank,max(x.ranks))
                add_record(k,'pre_m7' if arm=='m7_every10' and k%10==0 else 'iterate',x,sk)
                # Historical reproduction only. A final projection never updates the LS.
                if arm=='m7_every10' and k%10==0:
                    phase='m7_action'
                    previous=x
                    x=m7(x)
                    tt=time.perf_counter()
                    pa=projection_audit(p,previous,x)
                    offline+=time.perf_counter()-tt
                    m7.logs[-1].update(pa,outer_iteration=k)
                    phase='refresh_after_m7'
                    anchor=x
                    r=core.ttn_axpy(p['b'],action(anchor),-1.,eps=None)
                    g=action(r)
                    sg=common._as_numpy(S.apply(g))
                    sk=float(la.norm(sg)/sgn)
                    y=np.zeros(k)  # obsolete coefficients are never reused
                    add_record(k,'post_m7',x,sk,pa)
                # Common acceptance test uses only operator actions and sketches.
                # Offline reference/nullspace metrics are NEVER consulted.
                phase='true_residual_check'
                r=core.ttn_axpy(p['b'],action(x),-1.,eps=None)
                rel=stable_norm(action(r))/gn
                if sk<=cfg['tol'] and rel<=cfg['tol']:
                    status='converged_transformed_residual'; break
                if elapsed()>cfg['seconds']:
                    status='time_limit'; break
            if k==cfg['maxit']: break
            phase='basis_generation'
            av=action(basis[j])
            vi,wn=orth(av,basis,local,cfg['round_eps'],'pure_rr',timer)
            if vi is None:
                status='basis_breakdown'; break
            peak_rank=max(peak_rank,max(vi.ranks))
            if sum(v.storage*8 for v in basis)+vi.storage*8>cfg['basis_bytes']:
                status='basis_storage_limit'; break
            info=orth.steps[-1]
            if k%10==0:
                tt=time.perf_counter()
                f=exact_sum([av]+[basis[i] for i in info['selected_indices']]+[vi],
                            [1.]+[-v for v in info['selected_coefficients']]+[-wn])
                defect=stable_norm(f)/max(stable_norm(av),1e-300)
                max_defect=max(max_defect,defect)
                steps.append(dict(iteration=k,relative_arnoldi_defect=defect,
                                  selected_indices=info['selected_indices']))
                offline+=time.perf_counter()-tt
            basis.append(vi)
    except Exception as exc:
        status='failed'; failure=dict(phase=phase,error=repr(exc),traceback=traceback.format_exc())
    if failure is None and columns and (not hist or hist[-1]['iteration']<len(columns)):
        # Resource exits between checkpoints still preserve the final available
        # least-squares iterate, rather than labeling an earlier sample final.
        try:
            used=basis[:len(columns)]+([] if anchor is None else [anchor])
            weights=y.tolist()+([] if anchor is None else [1.])
            x=final.sum_round(used,weights,cfg['round_eps'])
            peak_rank=max(peak_rank,max(x.ranks))
            add_record(len(columns),'terminal_candidate',x,sk)
        except Exception as exc:
            if failure is None:
                failure=dict(phase='terminal_reconstruction',error=repr(exc),traceback=traceback.format_exc())
                status='failed'
    outer_status=status
    if arm=='m7_final' and failure is None and columns:
        # All normal exits, including non-checkpoint breakdown/storage limits,
        # have a reconstructed candidate here. Never re-enter the solver.
        phase='final_m7_action'
        try:
            previous=x
            x=m7(previous)
            phase='final_residual_check'
            r=core.ttn_axpy(p['b'],action(x),-1.,eps=None)
            transformed=action(r)
            rel=stable_norm(transformed)/gn
            sk=float(la.norm(common._as_numpy(S.apply(transformed)))/sgn)
            passed=bool(sk<=cfg['tol'] and rel<=cfg['tol'])
            if not passed and status=='converged_transformed_residual':
                status='final_residual_failed'
            phase='final_audit'
            tt=time.perf_counter()
            pa=projection_audit(p,previous,x)
            offline+=time.perf_counter()-tt
            pa.update(verified_true_residual=rel,verified_sketch_residual=sk,
                      final_residual_passed=passed)
            m7.logs[-1].update(pa)
            add_record(len(columns),'post_m7',x,sk,pa)
        except Exception as exc:
            status='failed'
            failure=dict(phase=phase,error=repr(exc),traceback=traceback.format_exc())
        finally:
            if m7.logs:
                m7.logs[-1]['outer_iteration']=len(columns)
    elapsed_end=elapsed()
    if x is not None and hist:
        # Preserve the last completed candidate on failure/time/resource limits.
        last=hist[-1]
    else: last={}
    summary=dict(arm=arm,repeat=repeat,seed=seed,status=status,outer_status=outer_status,
                 last_event=last.get('event'),final_residual_passed=last.get('final_residual_passed'),
                 attempted_iterations=len(columns),last_completed_iteration=last.get('iteration',0),
                 online_seconds=elapsed_end,total_wall_seconds=time.perf_counter()-start,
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
                 failure=failure,global_dense_allocations=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'m7_actions.json').write_text(json.dumps(m7.logs,indent=2),encoding='utf-8')
    (out/'arnoldi_audit.json').write_text(json.dumps(steps,indent=2),encoding='utf-8')
    np.savez_compressed(out/'candidate_tt_cores.npz',**{
        f'k{k}_{event}_core{mu}':g for k,event,cores in saved for mu,g in enumerate(cores)})
    return summary
