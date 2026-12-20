"""CPU-only correctness check for the overflow model (4**7 states).

Run python -B check_overflow_reconstruction.py in this directory. No notebook
or benchmark data are modified. Add --svd to test an oversampled subspace when
the cap would otherwise force a rejected basis truncation. In each arm, reuse
the same basis and coefficients for two independent solution rank budgets.
Use --single-check to share one sliced norm between logging and stopping.
Evaluate true transformed residuals by an independent stencil. Timings here
would be CPU diagnostic times only and are deliberately not reported.
"""
import os
import sys
import tempfile
import subprocess
from pathlib import Path

from chain_cap_comparison import payload, change
from chain_ceiling import BLOCKS


def improve_forced_basis(files, eng):
    """Inject the refinement into the local rounder only, never the final one."""
    key, = [k for k in files if k.endswith('/random_round.py')]
    change(files, eng, "    local=rounder(seed,cfg['rank_cap'])",
           """    local=rounder(seed,cfg['rank_cap'])
    local.refine_capped_basis=True""")
    change(files, key, '                    # Keep q in full. The usual projection below propagates',
           """                    if getattr(self, 'refine_capped_basis', False):
                        extra = min(16, z.shape[0]-cap, z.shape[1]-cap,
                                    math.prod(shape[k+1:])-cap)
                        if extra > 0:
                            # Reserve independent columns for checking the new subspace.
                            fresh = z @ self._tails(xs, k+1, extra+v, True)[0]
                            train2 = torch.cat((sample, fresh[:, :extra]), dim=1)
                            left, tri = torch.linalg.qr(train2, mode='reduced')
                            u = torch.linalg.svd(tri, full_matrices=False).U
                            q = left @ u[:, :cap]
                            held = fresh[:, extra:]
                            estimate = float(torch.linalg.vector_norm(
                                held - q @ (q.T @ held))) / math.sqrt(v)
                            if not math.isfinite(estimate):
                                raise RandomRoundFailure('Invalid refined subspace')
                            self.stats['validation_tests'] += 1
                            self.stats['qr_calls'] += 1
                            self.stats['refinements'] = self.stats.get('refinements',0)+1
                            if estimate <= threshold:
                                break
                            self.stats['failed_validation_tests'] += 1
                    # Retain the capped basis. The usual projection below propagates""")


def single_check(files, eng):
    """Evaluate the residual once in the timed path. Keep dense audits separate."""
    change(files, eng, """        nonlocal offline,audit_actions
        tt=_stamp()
        metrics=p['_audit'](xx) if '_audit' in p else audit(p,xx); audit_actions+=3
        offline+=_stamp()-tt""",
           """        nonlocal online_actions
        if k:
            residual = core.ttn_axpy(p['b'], action(xx), -1., eps=None)
            rel = image_norm(p['operator_cores'], residual) / gn
            online_actions += 1
            del residual
        else:
            rel = 1.
        metrics = dict(true_transformed_residual=rel)""")
    change(files, eng, """                r=core.ttn_axpy(p['b'],action(x),-1.,eps=None)
                rel=stable_norm(action(r))/gn""",
           """                rel=before['true_transformed_residual']""")


def check(strategy, budget, refine, share_norm):
    obj = payload(True)
    files = obj['files']
    if strategy == 'recent1':
        files.update(obj['recent'])
    eng, = obj['recent']
    if refine:
        improve_forced_basis(files,eng)
    change(files, eng, 'def solve(p,cfg,arm,repeat,out):',
           BLOCKS + '\ndef solve(p,cfg,arm,repeat,out):')
    if share_norm:
        single_check(files, eng)
    change(files, eng, "                peak_rank=max(peak_rank,max(x.ranks))",
           """                p['compare'](k, xs, weights, x, sk, final.stats['forced_calls'],
                             local.stats['forced_calls'], max(max(v.ranks) for v in xs))
                peak_rank=max(peak_rank,max(x.ranks))""")
    # Only tiny problems below. A dense diagnostic isolates reconstruction
    # from the sketch and the basis. It never affects the computed candidate.
    worker = '''
import chain_runner as cr
from engine import torch, image_norm, rounder, solve, core
from pathlib import Path
import sys
strategy, cap=sys.argv[1], int(sys.argv[2])
assert cap in (16,32)
cfg=dict(seeds=[20261114], rank_cap=cap, maxit=40, rows=480, round_eps=1.e-6,
         solution_eps=1.e-6, seconds=1000., tol=1.e-8, basis_bytes=None)

@torch.inference_mode()
def run():
    p=cr.build('overflow',4,7,'cpu')
    cr.precheck(p)
    def dense(t):
        return cr.tt.to_dense(t.cores)
    b=dense(p['b'])
    op=p['A_operator']
    norm=torch.linalg.vector_norm
    scale=norm(op@b)
    higher=rounder(cfg['seeds'][0]+1000003, 2*cap)
    recorded=[]
    def compare(k, xs, weights, x, sk, fsol, fbasis, maxrank):
        pre=sum(a*dense(v) for a,v in zip(weights,xs))
        wide=higher.sum_round(xs,weights,cfg['solution_eps'])
        def residual(u): return op@(b-op@u)
        before=residual(pre)
        def assess(z):
            post=residual(dense(z))
            r=core.ttn_axpy(p['b'],p['action'](z),-1.,eps=None)
            stream=image_norm(p['operator_cores'],r)/float(scale)
            direct=float(norm(post)/scale)
            assert abs(stream-direct)<1.e-10
            return direct,float(norm(post-before)/scale)
        a,ga=assess(x)
        b2,gb=assess(wide)
        recorded.append(a)
        print('COMPARE',strategy,cap,k,maxrank,fbasis,fsol,higher.stats['forced_calls'],
              sk,float(norm(before)/scale),a,b2,ga,gb,flush=True)
    p['compare']=compare
    s=solve(p,cfg,'plain',1,Path('check')/(strategy+str(cap)))
    assert s['failure'] is None and s['last_completed_iteration']==40,s['failure']
    import json
    path=Path('check')/(strategy+str(cap))/'history.jsonl'
    hist=[json.loads(row)['true_transformed_residual'] for row in path.read_text().splitlines()]
    assert len(hist)==5 and max(abs(x-y) for x,y in zip(hist,[1.]+recorded))<1.e-10
    print('REFINEMENTS',s['local_round_stats'].get('refinements',0),flush=True)
run()
'''
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for name, src in {**files, 'tiny.py':worker}.items():
            dest=folder/name
            assert folder.resolve() in dest.resolve().parents
            dest.parent.mkdir(exist_ok=True,parents=True)
            dest.write_text(src,encoding='utf8')
        subprocess.run([sys.executable,'-B','-u','tiny.py',strategy,str(budget)],cwd=tmp,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
                                OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'),check=True)


if __name__=='__main__':
    print('CPU tiny 4**7', 'SVD refinement' if '--svd' in sys.argv else 'QR baseline')
    print('COMPARE strategy cap k peak_basis forced_basis forced_solution forced_wide '
          'sketch before after after_wide reconstruction_gap wide_gap',flush=True)
    for rule in ('recent1','q4'):
        for budget in (16,32):
            check(rule,budget,'--svd' in sys.argv,'--single-check' in sys.argv)
