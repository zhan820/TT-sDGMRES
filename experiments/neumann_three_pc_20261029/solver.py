"""Index-one DGMRES on C=A M, with x=Z y, z_j=M_j v_j.

Full methods use full MGS and the Hessenberg-product small problem. The
sketched method uses ell=1 and directly contracts S C^2 v_j. Acceptance is
always the actual original-system transformed backward error. M is either
the identity (no preconditioning) or a fixed positive exponential sum whose
TT applications incur explicitly logged truncation.
"""
import math
import time
from contextlib import contextmanager
from experiments.five_case_comparison_20261023.backend import core,torch,np,la,canonicalize,make_rounder,make_sketch
from experiments.neumann_large_pc_20261029.tt_problem import (action,channels,fused_image,Evaluator,
    CappedExponentialSum,storage,guard,round_workspace_bytes,sum_round_workspace_bytes,
    qr_workspace_bytes,memory_snapshot,MemoryBudgetExceeded)

METHODS=('dgmres','tt_dgmres','tt_sdgmres','tt_sdgmres_kr_adaptive','tt_sdgmres_restart',
         'tt_sdgmres_fused','tt_sdgmres_fused_stta')


def make_kr_sketch(shape,rows,seed,workspace_bytes):
    """Row-wise Gaussian KR, with zero-copy rank-one fused-MPO views.

    ``fused_image`` consumes TTStack-shaped cores. Each independent KR row
    is exactly one rank-one block; reshaping its factors changes no random
    numbers, row order, distribution or normalization.
    """
    from experiments.sketch_scaling_20261018.bounded_sketches import BoundedKhatriRaoSketch
    sketch=BoundedKhatriRaoSketch(shape,int(rows),int(seed),int(workspace_bytes))
    sketch.blocks=sketch.rows
    sketch.block_rank=1
    sketch.cores=tuple(factor.reshape(sketch.rows,1,n,1)
                       for factor,n in zip(sketch.factors,sketch.shape))
    sketch.metadata.update(distribution='row_wise_independent_Gaussian_Khatri_Rao',
        fused_operator_adapter='zero_copy_rank_one_TT_views',orthogonalized=False)
    return sketch


def adaptive_round_workspace_bytes(vectors,cfg):
    """Protective estimate for fused KRP sums, without a formal block TT.

    Projected cores and right contractions grow linearly with the number of
    summands. Include two sets of tails, sampled ranges, bounded KRP scratch,
    output cores and reduced-SVD scratch; this is not an allocator certificate.
    """
    vectors=list(vectors)
    if not vectors: return 0
    shape=vectors[0].shape; cap=int(cfg['rank_cap'])
    ranks=[1]+[min(cap,sum(v.cores[k-1].shape[2] for v in vectors),
                   math.prod(shape[:k]),math.prod(shape[k:]))
               for k in range(1,len(shape))]+[1]
    width=max(int(cfg.get('kr_validation_samples',16)),max(ranks),
              min(cap,max(max(v.ranks) for v in vectors)))
    tails=8*width*sum(sum(g.shape[0] for g in v.cores[1:]) for v in vectors)
    factors=8*width*sum(shape)
    output=8*sum(a*n*b for a,n,b in zip(ranks,shape,ranks[1:]))
    peak=0
    for k,n in enumerate(shape[:-1]):
        projected=8*ranks[k]*n*sum(v.cores[k].shape[2] for v in vectors)
        ranges=8*ranks[k]*n*(4*ranks[k+1]+3*width)
        transfer=8*ranks[k+1]*sum(v.cores[k].shape[2] for v in vectors)
        peak=max(peak,2*projected+ranges+transfer)
    scratch=int(cfg.get('kr_round_workspace_mib',cfg.get('sketch_workspace_mib',64)))*1024**2
    return int(2*tails+2*factors+5*output+peak+scratch)


def preconditioner_mode(cfg):
    mode=cfg.get('preconditioner','exponential_sum_right')
    if mode not in ('none','exponential_sum_right'):
        raise ValueError(f'Unknown preconditioner: {mode!r}')
    return mode


def stored_basis_bytes(engine,basis,directions):
    """Count identity-preconditioned directions only once with their basis."""
    unique={id(v):v for v in basis+directions}
    return sum(engine.bytes(v) for v in unique.values())


class TTArithmetic:
    def __init__(self,p,cfg,method='tt_dgmres'):
        self.p,self.cfg=p,cfg
        self.mode=preconditioner_mode(cfg)
        self.M=CappedExponentialSum(p,cfg) if self.mode!='none' else None
        self.adaptive_kr=method=='tt_sdgmres_kr_adaptive'
        if self.adaptive_kr:
            from .adaptive_kr_round import PaperAdaptiveKRPRounder
            options=dict(max_rank=cfg['rank_cap'],
                initial_fraction=cfg.get('kr_initial_fraction',.1),
                increment_fraction=cfg.get('kr_increment_fraction',.05),
                validation_samples=cfg.get('kr_validation_samples',16),
                safety_factor=cfg.get('kr_safety_factor',.5),
                final_round=True,final_round_fraction=cfg.get('kr_final_round_fraction',.5),
                max_workspace_bytes=int(cfg.get('kr_round_workspace_mib',cfg.get('sketch_workspace_mib',64)))*1024**2)
            self.rounder=PaperAdaptiveKRPRounder(core,300000+int(cfg.get('seed',0)),**options)
            self.update=PaperAdaptiveKRPRounder(core,400000+int(cfg.get('seed',0)),**options)
        else:
            self.rounder=make_rounder('deterministic',0,dict(max_tt_rank=cfg['rank_cap']))
            self.update=make_rounder('deterministic',1,dict(max_tt_rank=cfg['rank_cap']))
        self.stream=None
        self.solution_projection=dict(calls=0,reserved_rank_rounds=0,max_removed_coefficient=0.)
        self.projection_rounder=None
        if method=='tt_sdgmres' and cfg.get('solution_recovery','deterministic')=='stta':
            from .streamed_solution import StreamingSolution
            self.stream=StreamingSolution(p,cfg,seed=200000+int(cfg.get('seed',0)))
        self.evaluate=Evaluator(p,cfg)
        self.b=p['b']; self.zero=p['q'].scaled(0.)
    def a(self,x): return action(x,self.p['scale'],self.cfg)
    def m(self,x): return x if self.M is None else self.M(x)
    def rounded(self,x):
        workspace=(adaptive_round_workspace_bytes([x],self.cfg) if self.adaptive_kr else
                   round_workspace_bytes(x,rank_cap=self.cfg['rank_cap']))
        guard(self.cfg,'TT Arnoldi rounding',workspace)
        return self.rounder.round(x,self.cfg['round_eps'])
    def sub(self,x,v,h):
        workspace=(adaptive_round_workspace_bytes([x,v],self.cfg) if self.adaptive_kr else
                   sum_round_workspace_bytes([x,v],[1.,-float(h)],rank_cap=self.cfg['rank_cap']))
        guard(self.cfg,'TT MGS subtraction',workspace)
        return self.rounder.sum_round([x,v],[1.,-float(h)],self.cfg['round_eps'])
    def combine(self,z,y):
        if self.adaptive_kr:
            if not z: return self.zero
            guard(self.cfg,'Adaptive KR fused solution Sum+Round',adaptive_round_workspace_bytes(z,self.cfg))
            out=self.update.sum_round(z,y,self.cfg['update_eps'])
            return self._remove_solution_nullspace(out,'Adaptive KR')
        if self.stream is not None:
            out=self.stream.recover(y,self.cfg['update_eps'])
            # STTA need not preserve the zero-mean Drazin solution subspace.
            # Reserve one rank if necessary, then remove the rank-one null mode
            # exactly (up to floating point); do not round after this projection.
            return self._remove_solution_nullspace(out,'STTA')
        out=self.zero
        for v,h in zip(z,y):
            guard(self.cfg,'TT solution reconstruction',sum_round_workspace_bytes([out,v],[1.,float(h)],rank_cap=self.cfg['rank_cap']))
            out=self.update.sum_round([out,v],[1.,float(h)],self.cfg['update_eps'])
        return out
    def _remove_solution_nullspace(self,out,label):
        cap=int(self.cfg['rank_cap'])
        coefficient=self.inner(self.p['q'],out)/self.inner(self.p['q'],self.p['q'])
        if coefficient!=0. and cap>1:
            if self.rank(out)>=cap:
                if self.projection_rounder is None:
                    self.projection_rounder=make_rounder('deterministic',2,dict(max_tt_rank=cap-1))
                guard(self.cfg,label+' reserve one nullspace-projection rank',round_workspace_bytes(out,rank_cap=cap-1))
                out=self.projection_rounder.round(out,self.cfg['update_eps'])
                self.solution_projection['reserved_rank_rounds']+=1
                coefficient=self.inner(self.p['q'],out)/self.inner(self.p['q'],self.p['q'])
            guard(self.cfg,label+' remove Neumann nullspace component',
                  sum_round_workspace_bytes([out,self.p['q']],[1.,-coefficient],rank_cap=cap))
            out=core.ttn_linear_combination([out,self.p['q']],[1.,-coefficient])
            self.solution_projection['calls']+=1
            self.solution_projection['max_removed_coefficient']=max(
                self.solution_projection['max_removed_coefficient'],abs(coefficient))
        return out
    def norm(self,x):
        guard(self.cfg,'TT norm QR',qr_workspace_bytes(x))
        return float(core.ttn_norm(x))
    def inner(self,x,y):
        workspace=max(8*(3*gb.shape[0]*ga.shape[1]*ga.shape[2]
            +ga.shape[2]*gb.shape[2]+ga.shape[0]*gb.shape[0]) for ga,gb in zip(x.cores,y.cores))
        guard(self.cfg,'TT inner product',workspace)
        return float(core.ttn_inner(x,y))
    def scaled(self,x,h):
        guard(self.cfg,'TT normalization copy',storage(x)+8*x.cores[0].numel())
        return x.scaled(h)
    def rank(self,x): return max(x.ranks)
    def bytes(self,x): return storage(x)
    def stats(self):
        pc=self.M.statistics() if self.M is not None else dict(calls=0)
        pc.update(mode=self.mode,enabled=self.M is not None)
        return dict(preconditioner=pc,rounding=dict(self.rounder.stats),update_rounding=dict(self.update.stats),
            solution_nullspace_projection=dict(self.solution_projection),
            solution_projection_rounding=dict(self.projection_rounder.stats) if self.projection_rounder else None,
            solution_recovery=self.stream.statistics() if self.stream is not None else
                dict(method='paper_adaptive_KRP_fused_Sum_Round',stta_enabled=False,
                     formal_block_TT_sum=False,full_basis_retained=True,
                     nullspace_projection='exact_rank_one_correction_after_recovery') if self.adaptive_kr else
                dict(method='sequential_deterministic_TT_SVD',stta_enabled=False))


class FullArithmetic:
    """Complete vectors and matrix-free A. Never used when allocation is infeasible."""
    def __init__(self,p,cfg):
        self.mode=preconditioner_mode(cfg)
        self.shape=p['shape']; self.p=p
        v=p['b'].cores[0].numpy()[0]
        for g in p['b'].cores[1:]: v=np.tensordot(v,g.numpy(),axes=([-1],[0]))
        self.b=v[...,0].reshape(-1).copy(); self.zero=np.zeros_like(self.b)
        self.multiplier=None; self.design=None
        if self.mode!='none':
            from scipy.fft import dctn,idctn
            from experiments.neumann_expsum_20261025.preconditioner import source_sinc_quadrature
            self.dctn,self.idctn=dctn,idctn
            lam=np.zeros(self.shape)
            n,d=self.shape[0],len(self.shape)
            one=p['metadata']['parameters']['diffusion']/d*np.sin(np.pi*np.arange(n)/(2*n))**2
            for axis in range(d):
                shape=[1]*d; shape[axis]=n; lam+=one.reshape(shape)
            nodes,weights,self.design=source_sinc_quadrature(p['metadata']['smallest_positive_eigenvalue'],p['metadata']['operator_spectral_norm'],cfg['exponential_q'])
            self.multiplier=np.zeros(self.shape)
            for t,w in zip(nodes,weights): self.multiplier+=w*np.exp(-t*lam)
            self.multiplier[(0,)*d]=0.
        self.norm_ab=self.norm(self.a(self.b)); self.calls=0
    def a(self,x):
        value=x.reshape(self.shape); out=np.zeros_like(value)
        for axis in range(len(self.shape)):
            l=[slice(None)]*len(self.shape); r=l.copy(); l[axis]=slice(None,-1); r[axis]=slice(1,None)
            l,r=tuple(l),tuple(r); diff=(value[l]-value[r])*self.p['scale']
            out[l]+=diff; out[r]-=diff
        return out.reshape(-1)
    def m(self,x):
        if self.mode=='none': return x
        self.calls+=1
        c=self.dctn(x.reshape(self.shape),type=2,norm='ortho',workers=1)
        return self.idctn(c*self.multiplier,type=2,norm='ortho',workers=1).reshape(-1)
    def rounded(self,x): return x.copy()
    def sub(self,x,v,h): return x-h*v
    def combine(self,z,y):
        out=self.zero.copy()
        for v,h in zip(z,y): out+=h*v
        return out
    def norm(self,x): return float(la.norm(x))
    def inner(self,x,y): return float(np.dot(x,y))
    def scaled(self,x,h): return x*h
    def rank(self,x): return None
    def bytes(self,x): return x.nbytes
    def evaluate(self,x):
        nr=self.norm(self.a(self.b-self.a(x))); nx=self.norm(x)
        return dict(backward_error=nr/(self.p['metadata']['operator_spectral_norm']**2*nx+self.norm_ab),
            transformed_relative_residual=nr/self.norm_ab,solution_norm=nx,
            generalized_nullspace_component=abs(float(x.sum()))/math.sqrt(x.size))
    def stats(self):
        return dict(preconditioner=dict(mode=self.mode,enabled=self.mode!='none',quadrature=self.design,calls=self.calls),rounding=None)


def memory_feasibility(n,d,available_bytes):
    vector_bytes=8*int(n)**int(d)
    budget=int(.65*available_bytes)
    return dict(vector_bytes=vector_bytes,minimum_working_bytes=12*vector_bytes,
        available_bytes=int(available_bytes),allocation_budget_bytes=budget,
        feasible=12*vector_bytes<=budget,
        policy='Preflight before global allocation; 12 vectors is a startup lower bound, not maximum basis storage')


def validate_actual_check_config(cfg):
    """Validate the optional diagnostic schedule without changing old presets."""
    if cfg.get('maxit_semantics','correction_dimension') not in ('correction_dimension','arnoldi_steps'):
        raise ValueError('maxit_semantics must be correction_dimension or arnoldi_steps')
    for key,default,minimum in (('actual_check_every',1,0),('actual_check_retry_steps',10,1)):
        value=cfg.get(key,default)
        if isinstance(value,bool) or not isinstance(value,int) or value<minimum:
            raise ValueError(key+' must be an integer >= '+str(minimum))
    tolerance=cfg.get('sketch_check_tolerance',cfg['target'])
    if isinstance(tolerance,bool) or not isinstance(tolerance,(int,float)) or not math.isfinite(tolerance) or tolerance<=0:
        raise ValueError('sketch_check_tolerance must be finite and positive')


def solve(problem,method,cfg,hook=None):
    if method not in METHODS: raise ValueError(method)
    if method in ('tt_sdgmres_fused','tt_sdgmres_fused_stta'):
        from .fused_solver import solve_fused
        return solve_fused(problem,cfg,hook,use_stta=method=='tt_sdgmres_fused_stta')
    if method=='tt_sdgmres_restart':
        from .restart_solver import solve_restarted
        return solve_restarted(problem,cfg,hook)
    cfg={key:value for key,value in cfg.items() if key!='_memory_stats'}
    validate_actual_check_config(cfg)
    check_every=cfg.get('actual_check_every',1)
    retry_steps=cfg.get('actual_check_retry_steps',10)
    model_tolerance=cfg.get('sketch_check_tolerance',cfg['target'])
    maxit_semantics=cfg.get('maxit_semantics','correction_dimension')
    pc_mode=preconditioner_mode(cfg)
    begun=time.perf_counter(); adaptive_kr=method=='tt_sdgmres_kr_adaptive'
    sketching=method in ('tt_sdgmres','tt_sdgmres_kr_adaptive')
    history=[]; failure=None; memory_failure=None; status='iteration_limit'; arnoldi_steps=0; returned_k=0
    engine=None; x=None; final_metrics=None; peak_rank=1; basis=[]; directions=[]; action_count=0; S=None
    returned_iteration=0; pending=None; last_check_iteration=None
    actual_error_evaluations=0; solution_recoveries=0
    H=np.zeros((cfg['maxit']+2,cfg['maxit']+1)); columns=[]
    phase_seconds={name:0. for name in ('sketch_setup','sketch_rhs','sketch_columns',
        'least_squares','solution_recovery','actual_error_evaluation')}
    @contextmanager
    def phase(name):
        started=time.perf_counter()
        try:
            yield
        finally:
            phase_seconds[name]+=time.perf_counter()-started
    def evaluate(value):
        nonlocal actual_error_evaluations
        actual_error_evaluations+=1
        with phase('actual_error_evaluation'):
            return engine.evaluate(value)
    def emit(row):
        row['memory']=memory_snapshot()
        history.append(row)
        if hook: hook(row)
    def elapsed(): return time.perf_counter()-begun
    def target(metrics):
        accepted=metrics['backward_error']<=cfg['target']
        if getattr(engine,'stream',None) is not None or adaptive_kr:
            accepted=accepted and metrics['relative_generalized_nullspace_component']<=cfg['target']
        return accepted
    def recover(k,y,j):
        nonlocal x,final_metrics,returned_k,returned_iteration,last_check_iteration,solution_recoveries,peak_rank
        solution_recoveries+=1
        with phase('solution_recovery'):
            candidate=engine.combine(directions[:k],y)
        metrics=evaluate(candidate)
        # A failed recovery/validation must never replace the last verified x.
        x,final_metrics,returned_k,returned_iteration=candidate,metrics,k,j
        last_check_iteration=j
        value=engine.rank(x)
        if value is not None: peak_rank=max(peak_rank,value)
        return metrics
    try:
        engine=FullArithmetic(problem,cfg) if method=='dgmres' else TTArithmetic(problem,cfg,method)
        streaming=bool(getattr(engine,'stream',None))
        recovery_label=('paper_adaptive_KRP_fused_Sum_Round' if adaptive_kr else
                        'STTA' if streaming else 'sequential_deterministic_TT_SVD')
        x=engine.zero
        initial=evaluate(x)
        final_metrics=initial
        emit(dict(iteration=0,correction_dimension=0,arnoldi_steps=0,algorithm_seconds=0.,
            rank=engine.rank(x),basis_rank=None,preconditioned_direction_rank=None,
            actual_error_evaluated=True,solution_recovered=False,event='initial',
            model_relative_residual=1.,**initial))
        g=engine.a(engine.m(engine.b)); action_count+=1
        first=engine.rounded(g); beta=engine.norm(first)
        if beta<=np.finfo(float).tiny: raise FloatingPointError('Zero initial transformed direction')
        basis=[engine.scaled(first,1/beta)]
        if sketching:
            with phase('sketch_setup'):
                if adaptive_kr:
                    guard(cfg,'KR outer sketch factors',8*int(cfg['rows'])*sum(problem['shape']))
                    S=make_kr_sketch(problem['shape'],cfg['rows'],1000+cfg['seed'],cfg['sketch_workspace_mib']*1024**2)
                else:
                    S=make_sketch(problem['shape'],cfg['rows'],1000+cfg['seed'],cfg['block_rank'],cfg['sketch_workspace_mib']*1024**2)
            with phase('sketch_rhs'):
                rhs_sketch=S.apply(g).numpy()
        del g,first
        # The Hessenberg-product method needs one look-ahead Arnoldi vector.
        # A strict step budget includes this step, so its final correction space
        # has maxit-1 columns unless an earlier invariant-subspace breakdown occurs.
        total_steps=cfg['maxit'] if sketching or maxit_semantics=='arnoldi_steps' else cfg['maxit']+1
        for j in range(1,total_steps+1):
            if elapsed()>cfg['max_seconds']: status='time_limit'; break
            active=stored_basis_bytes(engine,basis,directions)
            if streaming: active+=engine.stream.storage_bytes
            if active>cfg['basis_mib']*1024**2:
                raise MemoryBudgetExceeded(dict(phase='stored basis',estimated_additional_bytes=active,
                    limit_bytes=cfg['basis_mib']*1024**2,reason='stored_basis_budget',
                    accounting='unique stored basis bytes; not additional workspace',**memory_snapshot()))
            v=basis[-1] if streaming else basis[j-1]
            z=engine.m(v)
            if streaming: engine.stream.capture(z)
            else: directions.append(z)
            raw=engine.a(z); action_count+=1
            # Norm's QR scratch need not coexist with the rounded copy.
            raw_norm=engine.norm(raw); w=engine.rounded(raw)
            if not sketching: del raw
            indices=[j-1] if sketching else range(j)
            for i in indices:
                old=v if sketching else basis[i]
                h=engine.inner(old,w); H[i,j-1]=h; w=engine.sub(w,old,h)
            hn=engine.norm(w); H[j,j-1]=hn; arnoldi_steps=j
            breakdown=hn<=64*np.finfo(float).eps*max(raw_norm,np.finfo(float).tiny)
            if not math.isfinite(hn): raise FloatingPointError('Nonfinite Arnoldi remainder')
            if sketching:
                # C^2 v = A M(A M v), reducing to A^2 v when M=I.
                # The final A is contracted directly with S in either mode.
                with phase('sketch_columns'):
                    second_z=engine.m(raw)
                    image=fused_image(S,second_z,problem['scale'],channels(len(problem['shape']),1),cfg)
                    del second_z,raw
                    columns.append(image.numpy()); matrix=np.column_stack(columns)
                    rhs=rhs_sketch; k=j
                    model='direct_S_A_squared_V' if pc_mode=='none' else 'direct_S_C_squared_V'
            elif breakdown:
                k=min(j,cfg['maxit']); matrix=(H[:j,:j]@H[:j,:j])[:,:k]
                rhs=np.zeros(j); rhs[0]=beta; model='invariant_H_squared'
            elif j==1:
                emit(dict(iteration=j,arnoldi_steps=j,correction_dimension=0,algorithm_seconds=elapsed(),
                    rank=None,basis_rank=engine.rank(v),preconditioned_direction_rank=engine.rank(z),
                    candidate_available=False,actual_error_evaluated=False,solution_recovered=False,
                    **{key:None for key in initial},residual_model='Arnoldi_lookahead'))
                if j<total_steps: basis.append(engine.scaled(w,1/hn))
                del w
                continue
            else:
                k=j-1; matrix=H[:k+2,:k+1]@H[:k+1,:k]
                rhs=np.zeros(k+2); rhs[0]=beta; model='Hessenberg_product'
            with phase('least_squares'):
                y,_,rank,_=la.lstsq(matrix,rhs,lapack_driver='gelsd',check_finite=False)
            if not np.isfinite(y).all(): raise FloatingPointError('Nonfinite least squares')
            model_residual=float(la.norm(matrix@y-rhs))/max(la.norm(rhs),np.finfo(float).tiny)
            pending=(j,k,y.copy())
            suspected=model_residual<=model_tolerance and (last_check_iteration is None or j-last_check_iteration>=retry_steps)
            scheduled=bool(check_every and j%check_every==0)
            terminal=breakdown or j>=total_steps or k>=cfg['maxit'] or elapsed()>=cfg['max_seconds']
            checked=scheduled or suspected or terminal
            metrics=recover(k,y,j) if checked else {key:None for key in initial}
            ranks=[r for r in (engine.rank(v),engine.rank(z)) if r is not None]
            if ranks: peak_rank=max(peak_rank,*ranks)
            accepted=checked and target(metrics)
            emit(dict(iteration=j,arnoldi_steps=j,correction_dimension=k,algorithm_seconds=elapsed(),
                rank=engine.rank(x) if checked else None,basis_rank=engine.rank(v),preconditioned_direction_rank=engine.rank(z),
                candidate_available=checked,actual_error_evaluated=checked,solution_recovered=checked,
                event='iteration',residual_model=model,ls_rank=int(rank),
                model_relative_residual=model_residual,
                actual_target_met=accepted if checked else None,active_basis_bytes=active,
                retained_tt_basis_count=len(basis),
                solution_recovery=recovery_label,
                stta_captures=j if streaming else 0,
                orthogonalization='ell_1' if sketching else 'full_MGS',**metrics))
            if accepted:
                del w
                status='actual_target_met'; break
            if breakdown:
                del w
                status='breakdown'; break
            if j>=total_steps or k>=cfg['maxit']:
                del w
                break
            if elapsed()>=cfg['max_seconds']:
                del w
                status='time_limit'; break
            next_vector=engine.scaled(w,1/hn)
            if streaming: basis=[next_vector]
            else: basis.append(next_vector)
            del w,next_vector
        if pending is not None and returned_iteration!=pending[0]:
            # A time limit at the top of the next iteration still returns and
            # independently checks the latest computed small-problem solution.
            j,k,y=pending
            metrics=recover(k,y,j)
            row=dict(history[-1])
            row.update(iteration=j,arnoldi_steps=j,correction_dimension=k,
                algorithm_seconds=elapsed(),rank=engine.rank(x),candidate_available=True,
                actual_error_evaluated=True,solution_recovered=True,event='final_validation',
                actual_target_met=target(metrics),**metrics)
            emit(row)
            if target(metrics): status='actual_target_met'
        if final_metrics is None: final_metrics=evaluate(x)
    except (MemoryError,RuntimeError,ValueError,FloatingPointError,OSError) as exc:
        failure=f'{type(exc).__name__}: {exc}'
        status='resource_limit' if isinstance(exc,MemoryError) else 'error'
        if isinstance(exc,MemoryError):
            memory_failure=getattr(exc,'evidence',dict(reason='allocator_failure',**memory_snapshot()))
        if final_metrics is None and engine is not None and x is not None:
            try: final_metrics=evaluate(x)
            except Exception: pass
    statistics=engine.stats() if engine else None
    if failure and adaptive_kr and engine is not None:
        statistics['rounding_failure_details']={name:dict(getattr(getattr(engine,name,None),'last_info',{}))
                                               for name in ('rounder','update')}
    if engine is not None and getattr(engine,'stream',None) is not None:
        engine.stream.close()
    summary=dict(method=method,seed=cfg['seed'],status=status,failure=failure,iterations=arnoldi_steps,
        returned_correction_dimension=returned_k,algorithm_seconds=elapsed(),
        returned_solution_iteration=returned_iteration,
        final_iteration_verified=bool(final_metrics is not None and (pending is None or returned_iteration==pending[0])),
        actual_error_evaluations=actual_error_evaluations,solution_recoveries=solution_recoveries,
        actual_check_every=check_every,actual_check_retry_steps=retry_steps,sketch_check_tolerance=model_tolerance,
        maxit_semantics=maxit_semantics,
        phase_seconds=dict(phase_seconds),
        outer_sketch=dict(S.metadata) if S is not None else None,
        A_actions=action_count+len(columns),materialized_A_actions=action_count,fused_A_sketches=len(columns),
        peak_basis_rank=peak_rank if method!='dgmres' else None,final_metrics=final_metrics,
        actual_accuracy_target_met=bool(final_metrics and final_metrics['backward_error']<=cfg['target'] and
            (not (getattr(engine,'stream',None) or adaptive_kr) or final_metrics['relative_generalized_nullspace_component']<=cfg['target'])),
        rank_cap=cfg['rank_cap'] if method!='dgmres' else None,statistics=statistics,
        incomplete_orthogonalization_window=1 if sketching else None,
        stta_enabled=bool(engine is not None and getattr(engine,'stream',None) is not None),
        stta_acceptance=None if adaptive_kr else 'Actual transformed backward error and relative nullspace leakage must both meet target; no convergence certificate from STTA sketches alone.',
        kr_adaptive_enabled=adaptive_kr,
        kr_adaptive_acceptance=('Actual transformed backward error and relative Neumann nullspace leakage must both meet target; KRP range tests are empirical.' if adaptive_kr else None),
        memory_diagnostics=dict(failure=memory_failure,guard_statistics=cfg.get('_memory_stats',{}),final=memory_snapshot()),
        preconditioner=pc_mode,
        system=('C=A, solve min ||A(b-A V y)||, recover x=V y' if pc_mode=='none' else
                'C=A M, solve min ||C(b-C V y)||, recover x=sum_j y_j M_j(v_j)'),
        preconditioner_truncation_note=('No preconditioner is constructed or applied; original A residual governs acceptance.' if pc_mode=='none' else
                'The fixed exponential sum is linear; its TT applications and stored Z incur logged compression error. Original A residual governs acceptance.'),
        timing='All solver setup, preconditioner applications, orthogonalization, solution reconstruction and actual evaluations included; common RHS assembly excluded',
        restarting=False,whitening=False,operator_reuse=False)
    return dict(summary=summary,history=history,solution=x)
