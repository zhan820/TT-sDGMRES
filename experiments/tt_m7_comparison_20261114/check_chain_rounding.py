"""Local CPU check for the two TT rounding sites, using the Colab solver sources.

Run from the project root with
    python -B experiments/tt_m7_comparison_20261114/check_chain_rounding.py
Only the small Markov model is used. This check has a fixed number of steps,
no timing comparison, and does not modify the notebook or the GPU results.
At each checkpoint the same TT basis and the same sketched least-squares
coefficients are used for both reconstructions. The auxiliary unsketched
minimum is computed in the original space by an independent dense SVD.
"""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

WORKER = r"""
from chain_runner import build, precheck, tt, run_full, solve
import engine
import numpy as np
import torch
import scipy.linalg as la
from pathlib import Path
import csv, json

@torch.inference_mode()
def check():
    p = build('markov', 5, 6, 'cpu')
    print('Precheck', precheck(p))
    cfg = json.loads(Path('config.json').read_text())
    cfg.update(n=5, d=6, N=5**6, rank_cap=512, solution_eps=1e-8, maxit=100,
               tol=1e-30, seconds=600., basis_bytes=None)
    A = p['A_operator']
    b = tt.to_dense(p['b'].cores)
    g = (A @ b).numpy()
    normg = la.norm(g)
    rows = []
    f = run_full(p,cfg,tiny=True)
    assert f['steps']==cfg['maxit']
    ref = {row['step']:row for row in f['trace']}
    for eps in (1e-6,1e-8,1e-10):
        cfg['round_eps'] = eps
        V, AV2 = [], []
        tight = engine.rounder(cfg['seeds'][0]+1000003, cfg['rank_cap'])
        def observe(basis,y,sk,x):
            k = len(y)
            for v in basis[len(V):k]:
                z = tt.to_dense(v.cores)
                V.append(z.numpy())
                AV2.append((A @ (A @ z)).numpy())
            B = np.column_stack(AV2)
            rhs = g-B@y
            unrounded = np.column_stack(V)@y
            xx = tt.to_dense(x.cores)
            post = (A @ (b - A @ xx)).numpy()
            tightened = tight.sum_round(basis,y.tolist(),1e-10)
            xx_tight = tt.to_dense(tightened.cores)
            post_tight = (A @ (b - A @ xx_tight)).numpy()
            best,_,rank,s = la.lstsq(B,g,lapack_driver='gelsd')
            row = dict(model='markov',n=5,d=6,seed=cfg['seeds'][0],basis_eps=eps,
                       solution_eps=cfg['solution_eps'],step=k,full_true=ref[k]['residual'],
                       full_sketch=ref[k]['sketch_residual'],tt_sketch=sk,
                       tt_span_min=la.norm(g-B@best)/normg,tt_before=la.norm(rhs)/normg,
                       tt_after=la.norm(post)/normg,
                       reconstruction_impact=la.norm(post-rhs)/normg,
                       relative_x_change=la.norm(xx.numpy()-unrounded)/la.norm(unrounded),
                       tight_eps=1e-10,tt_after_tight=la.norm(post_tight)/normg,
                       tight_impact=la.norm(post_tight-rhs)/normg,
                       tight_solution_rank=max(tightened.ranks),
                       image_matrix_rank=rank,condition=s[0]/s[-1],
                       max_basis_rank=max(max(v.ranks) for v in basis),solution_rank=max(x.ranks))
            assert row['tt_span_min'] <= row['tt_before']+1e-11
            rows.append(row)
            print('CHECK',eps,k,' '.join('%.3e'%row[key] for key in
                  ('full_true','tt_span_min','tt_before','tt_after','tt_after_tight')),flush=True)
        engine.observe = observe
        result = solve(p,cfg,'plain',1,Path('check_'+str(eps)))
        assert result['failure'] is None, result['failure']
        assert result['last_completed_iteration']==cfg['maxit']
        assert abs(result['last_metrics']['true_transformed_residual']-rows[-1]['tt_after'])<1e-10
    with open('check.csv','w',encoding='utf8',newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

check()
"""

def main():
    import json
    from chains_same_gpu import tt_payload, OUT
    obj = tt_payload('markov','cpu')
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name, src in obj['files'].items():
            if name.endswith('/engine.py'):
                marker = "                x=final.sum_round(xs,weights,cfg['solution_eps'])"
                assert src.count(marker)==1
                src = src.replace(marker,marker+"\n                observe(basis,y,sk,x)")
            dest = root / name
            assert root in dest.resolve().parents
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(src,encoding='utf8')
        (root/'config.json').write_text(json.dumps(obj['config']),encoding='utf8')
        (root/'worker.py').write_text(WORKER,encoding='utf8')
        env = dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONUTF8='1')
        subprocess.run([sys.executable,'-B','-u','worker.py'],cwd=root,check=True,env=env)
        data = (root/'check.csv').read_bytes()
        assert len(list(csv.DictReader(data.decode('utf8').splitlines()))) == 30
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'cpu_rounding_check.csv').write_bytes(data)

if __name__=='__main__':
    main()
