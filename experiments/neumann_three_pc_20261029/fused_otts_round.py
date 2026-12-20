"""OTTS randomize-then-orthogonalize for implicit Neumann products and TT sums.

Section 5.2.1: project each summand separately and add its small samples.
Section 5.2.2: retain the operator bond in contraction environments, never
assemble the TT cores of A*x.  Each range uses fresh OTTS suffix samples;
independent validation is empirical, not a probability certificate.  A final
TT-SVD acts only on the already reduced representation. No STTA is used.
"""
import math
import time
from dataclasses import dataclass
from experiments.five_case_comparison_20261023.backend import core, torch, make_rounder
from experiments.sketch_comparison_20261018.sketches import OrthogonalTTStackSketch
from experiments.neumann_large_pc_20261029.tt_problem import channels, local_laplacian, guard


@dataclass
class Term:
    x: object
    weight: float = 1.
    scale: object = None

    def plan(self, k):
        return channels(self.x.d, 1)[k] if self.scale is not None else (1, 1, [(0, 0, 0, 1.)])

    def powers(self, k):
        g = self.x.cores[k]
        return [g, local_laplacian(g, self.scale)] if self.scale is not None else [g]


class FusedOTTSRounder:
    def __init__(self, cfg, seed):
        self.cfg = cfg
        self.cap = int(cfg['rank_cap'])
        self.R = int(cfg.get('fused_round_block_rank', 4))
        self.initial = int(cfg.get('fused_round_initial', 16))
        self.increment = int(cfg.get('fused_round_increment', 16))
        self.validation = int(cfg.get('fused_round_validation', 16))
        self.generator = torch.Generator(device='cpu').manual_seed(int(seed))
        self.finish = make_rounder('deterministic', int(seed)+1, dict(max_tt_rank=self.cap))
        self.stats = dict(method='implicit_OTTS_randomize_then_orthogonalize', stta_enabled=False,
            matvec_calls=0, sum_calls=0, calls=0, seconds=0., validation_tests=0,
            expansions=0, forced_rank_cap_calls=0, range_repairs=0,
            product_core_assemblies=0, formal_sum_assemblies=0,
            max_projected_entries=0, max_sample_entries=0, max_summands=0,
            certified_probability_bound=False, final_round_on_reduced_cores=True)
        self.last_info = {}

    def matvec(self, x, scale, eps):
        self.stats['matvec_calls'] += 1
        return self.compress([Term(x, 1., scale)], eps)

    def sum_round(self, vectors, weights, eps):
        if len(vectors) != len(weights) or not vectors:
            raise ValueError('Nonempty matching TT summands and coefficients are required')
        self.stats['sum_calls'] += 1
        return self.compress([Term(x, float(a)) for x,a in zip(vectors,weights)], eps)

    def _project(self, term, left, k):
        g = term.x.cores[k]; hl, hr, entries = term.plan(k)
        q, n, rr = left.shape[0], g.shape[1], g.shape[2]
        guard(self.cfg, 'fused RTO reduced local projection',
              8*(2*q*n*hr*rr + 3*g.numel()))
        left = left.reshape(q, hl, g.shape[0])
        out = g.new_zeros(q, n, hr, rr)
        powers = term.powers(k)
        for a,b,p,f in entries:
            part = left[:,a,:] @ powers[p].reshape(g.shape[0], n*rr)
            out[:,:,b,:].add_(part.reshape(q,n,rr), alpha=f)
        return out.reshape(q*n,hr*rr)

    def _suffix(self, term, start, sketch, width):
        env = torch.ones(sketch.blocks,1,1,1,dtype=torch.float64)
        for k in range(term.x.d-1,start-1,-1):
            g, random = term.x.cores[k], sketch.cores[k-start]
            hl, hr, entries = term.plan(k)
            left,n,right = g.shape; cl,cr = random.shape[1],random.shape[3]
            per_block=8*(3*left*n*cr+2*cl*hl*left+cr*hr*right)
            batch=max(1,min(sketch.blocks,int(self.cfg.get('sketch_workspace_mib',64))*1024**2//max(1,per_block)))
            guard(self.cfg,'fused RTO suffix environment',8*(3*g.numel()+sketch.blocks*cl*hl*left)+batch*per_block)
            out=g.new_zeros(sketch.blocks,cl,hl,left)
            powers=term.powers(k)
            for begin in range(0,sketch.blocks,batch):
                end=min(sketch.blocks,begin+batch); count=end-begin
                C=random[begin:end].reshape(count,cl,n*cr)
                for a,b,p,f in entries:
                    E=env[begin:end,:,b,:].reshape(count*cr,right)
                    part=powers[p].reshape(left*n,right)@E.T
                    part=part.reshape(left,n,count,cr).permute(2,1,3,0).reshape(count,n*cr,left)
                    out[begin:end,:,a,:].add_(torch.bmm(C,part),alpha=f)
            env=out
        # Each OTTS row has second moment I/R. Undo this for a unit-second-
        # moment sample column. The 1/sqrt(P) outer-map scale is not applied.
        return env.permute(2,3,0,1).reshape(env.shape[2]*env.shape[3],-1)[:,:width]*math.sqrt(sketch.block_rank)

    def sample(self, terms, zs, k, width):
        shape=tuple(terms[0].x.shape[k+1:]); R=min(self.R,math.prod(shape))
        blocks=math.ceil(width/R)
        # Guard Gaussian input, QR scratch and output before drawing any core.
        needed=8*blocks*R*R*sum(shape)
        guard(self.cfg,'OTTS suffix maps and sample',4*needed+8*zs[0].shape[0]*width)
        seed=int(torch.randint(0,2**31-1,(1,),generator=self.generator).item())
        S=OrthogonalTTStackSketch(shape,blocks*R,seed,block_rank=R)
        sample=zs[0].new_zeros(zs[0].shape[0],width)
        for term,z in zip(terms,zs):
            sample.add_(z@self._suffix(term,k+1,S,width))
        self.stats['max_sample_entries']=max(self.stats['max_sample_entries'],sample.numel())
        return sample

    @staticmethod
    def residual(Y,Q):
        for _ in range(2):
            if Q.shape[1]: Y=Y-Q@(Q.T@Y)
        return Y

    @staticmethod
    def basis(Y,cap):
        if cap<1 or not bool(torch.count_nonzero(Y)):
            return Y.new_empty((Y.shape[0],0))
        Q,R=torch.linalg.qr(Y,mode='reduced')
        U,s,_=torch.linalg.svd(R,full_matrices=False)
        # Rank revelation is on the small triangular factor. Scaling by the
        # tall ambient dimension would discard directions needed at 1e-12.
        keep=min(cap,int(torch.count_nonzero(s>4*torch.finfo(Y.dtype).eps*min(R.shape)*s[0])))
        return Q@U[:,:keep]

    def compress(self, terms, eps):
        begun=time.perf_counter(); self.stats['calls']+=1
        try:
            return self._compress(terms,eps)
        finally:
            self.stats['seconds']+=time.perf_counter()-begun

    def _compress(self, terms, eps):
        if not math.isfinite(eps) or eps<=0: raise ValueError('Positive finite rounding tolerance required')
        template=terms[0].x; merged={}
        for term in terms:
            if term.x.shape!=template.shape or not math.isfinite(term.weight):
                raise ValueError('Invalid implicit TT sum')
            if any(g.dtype!=torch.float64 or g.device.type!='cpu' or not bool(torch.isfinite(g).all()) for g in term.x.cores):
                raise ValueError('Finite CPU float64 cores required')
            key=(id(term.x),term.scale)
            if key in merged: merged[key].weight+=term.weight
            else: merged[key]=Term(term.x,term.weight,term.scale)
        terms=[t for t in merged.values() if t.weight!=0.]
        self.last_info=dict(empirical_tolerance_met=True,forced_rank_cap=False,local_errors=[])
        if not terms: return template.scaled(0.)
        self.stats['max_summands']=max(self.stats['max_summands'],len(terms))
        d=template.d
        lefts=[torch.tensor([[t.weight]],dtype=torch.float64) for t in terms]
        output=[]; nrm=None
        for k in range(d-1):
            qleft=lefts[0].shape[0]
            entries=sum(qleft*template.shape[k]*t.plan(k)[1]*t.x.cores[k].shape[2] for t in terms)
            guard(self.cfg,'fused RTO retained summand projections',16*entries)
            self.stats['max_projected_entries']=max(self.stats['max_projected_entries'],entries)
            zs=[self._project(t,L,k) for t,L in zip(terms,lefts)]
            natural=min(zs[0].shape[0],sum(z.shape[1] for z in zs),math.prod(template.shape[k+1:]))
            cap=min(self.cap,natural)
            initial=min(cap,max(self.initial,max(t.x.ranks[k] for t in terms)))
            width=initial+min(8,max(0,natural-initial))
            Y=self.sample(terms,zs,k,max(1,width))
            if nrm is None:
                nrm=float(torch.linalg.vector_norm(Y))/math.sqrt(width)
                if not math.isfinite(nrm): raise FloatingPointError('Invalid OTTS norm estimate')
                # No small random sketch can certify an exact zero tensor.
                if nrm==0.: raise FloatingPointError('Zero OTTS sample of a nontrivial implicit expression')
            threshold=.25*eps*nrm/math.sqrt(max(1,d-1))
            Q=self.basis(Y,cap); stalled=0; repaired=False
            while True:
                Y=self.sample(terms,zs,k,self.validation)
                E=self.residual(Y,Q); error=float(torch.linalg.vector_norm(E))/math.sqrt(self.validation)
                self.stats['validation_tests']+=1
                if not math.isfinite(error): raise FloatingPointError('Nonfinite OTTS validation')
                if error<=threshold: break
                if Q.shape[1]>=cap:
                    self.last_info['empirical_tolerance_met']=False
                    self.last_info['forced_rank_cap'] |= cap<natural
                    break
                new=self.basis(E,min(self.increment,cap-Q.shape[1]))
                new=self.basis(self.residual(new,Q),cap-Q.shape[1])
                if new.shape[1]==0:
                    stalled+=1
                    # A complete range of the horizontally arranged reduced
                    # cores also spans the summed unfolding. This does not
                    # assemble a block TT, nor an A*x product core.
                    if stalled>=2 and not repaired and min(zs[0].shape[0],sum(z.shape[1] for z in zs))<=cap:
                        guard(self.cfg,'fused RTO local range repair',32*entries)
                        Q=self.basis(torch.cat(zs,dim=1),cap); repaired=True
                        self.stats['range_repairs']+=1
                        continue
                    if stalled>=4:
                        self.last_info['empirical_tolerance_met']=False
                        break
                    continue
                Q=torch.cat((Q,new),dim=1); self.stats['expansions']+=1
            if Q.shape[1]==0: raise FloatingPointError('OTTS sampled range is empty')
            self.last_info['local_errors'].append(dict(bond=k+1,rank=Q.shape[1],natural_cap=natural,
                estimate=error,threshold=threshold,met=error<=threshold))
            output.append(Q.reshape(qleft,template.shape[k],Q.shape[1]).contiguous())
            lefts=[Q.T@z for z in zs]
        # Only the last, already reduced, core is summed explicitly.
        last=None
        for term,L in zip(terms,lefts):
            value=self._project(term,L,d-1)
            last=value if last is None else last+value
        output.append(last.reshape(lefts[0].shape[0],template.shape[-1],1))
        value=core.TTN(output)
        if self.last_info['forced_rank_cap']: self.stats['forced_rank_cap_calls']+=1
        self.last_info['input_norm_estimate']=nrm
        # The empirical range-test budget and this truncation budget are
        # recorded separately; success is ultimately checked on the true x.
        return self.finish.round(value,eps*.5)
