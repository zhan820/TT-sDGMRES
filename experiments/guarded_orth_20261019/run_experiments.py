"""Single-thread paired pilot and frozen confirmation experiments."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse, gc, hashlib, json, random, sys, time, traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'experiments/pure_rr_convergence_20261019'))
import solver
from problems import setup_problem
sys.path.insert(0, str(ROOT/'experiments/sketch_scaling_20261018'))
from bounded_sketches import make_bounded_sketch
from orthogonalization import GuardedOrthogonalizer, JointGuardedOrthogonalizer
import numpy as np
import torch
from threadpoolctl import threadpool_limits

OUT = ROOT/'output/experiments/guarded_orth_20261019'
SEEDS = [(107,20261018),(131,20261019),(163,20261020)]
CASES = [dict(name='N8x4', n=8,d=4,seed=103,family='neumann'),
         dict(name='N12x5',n=12,d=5,seed=105,family='neumann'),
         dict(name='J2_10x4',n=10,d=4,seed=109,family='jordan_neumann'),
         dict(name='J3_8x4',n=8,d=4,seed=113,family='jordan3_neumann')]


def run(case, seeds, mode, stage, kappa=30, maxit=200, rows=480,overlap=.7):
    p = setup_problem(case['n'],case['d'],case['seed'],case['family'])
    gc.collect()
    t = time.perf_counter()
    sketch = make_bounded_sketch('otts_r8',p['shape'],rows,seeds[0])
    setup_time = time.perf_counter()-t
    original = solver.next_basis
    orthclass=JointGuardedOrthogonalizer if mode=='joint' else GuardedOrthogonalizer
    orth = orthclass(solver.common,original,kappa_max=kappa,overlap_max=overlap)
    stored = {}
    def baseline(av,basis,rr,eps,style,timer):
        ans = original(av,basis,rr,eps,'pure_rr',timer)
        stored['basis'] = list(basis)+([] if ans[0] is None else [ans[0]])
        return ans
    with patch.object(solver,'next_basis',baseline if mode=='ell1' else orth):
        result = solver.solve(p,sketch,seed=seeds[1],maxit=maxit,tol=1e-9,
                              round_eps=1e-11,max_seconds=240,
                              basis_style='pure_rr',final_modes=('whole',))
    data = dict(case=case,sketch_seed=seeds[0],round_seed=seeds[1],mode=mode,
                stage=stage,kappa_max=kappa,overlap_max=overlap,rows=rows,maxit=maxit,tol=1e-9,round_eps=1e-11,
                setup_seconds=setup_time,summary=result['summary'],history=result['history'],
                orth_steps=orth.steps if mode!='ell1' else [])
    data['reconstructions']=[]
    for item in result['reconstructions']:
        x=item.pop('solution')
        if x is not None:
            item['diagnostics']=solver.common.diagnose(p,x)
        data['reconstructions'].append(item)
    used=(orth.basis if mode!='ell1' else stored.get('basis',[]))[:len(result['history'])]
    # Offline independent full-vector SVD only for the explicitly small cases.
    if used and np.prod(p['shape']) <= 5000:
        dense=[]
        for v in used:
            z=v.cores[0][0]
            for core in v.cores[1:]:
                z=torch.tensordot(z,core,dims=([-1],[0]))
            dense.append(z[...,0].reshape(-1).numpy())
        sig=np.linalg.svd(np.column_stack(dense),compute_uv=False)
        data['offline_basis_condition']=float(sig[0]/sig[-1])
    if mode!='ell1' and orth.gram is not None:
        active_gram=orth.gram[:len(result['history']),:len(result['history'])]
        data['final_gram_condition']=float(np.sqrt(np.linalg.cond(active_gram)))
    rec=data['reconstructions'][0]
    s=data['summary']
    data['total_seconds']=setup_time+s['iteration_seconds']+rec['reconstruction_seconds']
    path=OUT/(stage+'.jsonl')
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    repairs=sum(len(x['correction_terms']) for x in orth.steps)
    full=sum(x['global_fallbacks'] for x in orth.steps)
    print(f"{case['name']} seed={seeds[0]} {mode} K={kappa} k={s['iterations']} "
          f"{s['iteration_status']} rec={rec['reconstruction_status']} "
          f"t={data['total_seconds']:.2f}s repair={repairs} full={full} "
          f"forward={rec.get('diagnostics',{}).get('drazin_forward_error')}",flush=True)
    gc.collect()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','pilot_overlap','confirmation'])
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.stage=='pilot_overlap':
            case=dict(name='pilot_J2_6x4',n=6,d=4,seed=117,family='jordan_neumann')
            for overlap in [.2,.3,.5]:
                run(case,(181,20261100),'guarded','pilot_overlap',30,maxit=160,rows=384,overlap=overlap)
        elif args.stage=='pilot':
            case=dict(name='pilot_J2_6x4',n=6,d=4,seed=117,family='jordan_neumann')
            for mode,kappa in [('ell1',30),('guarded',10),('guarded',30),('guarded',100)]:
                run(case,(181,20261100),mode,'pilot',kappa,maxit=160,rows=384)
        else:
            config=dict(cases=CASES,seeds=SEEDS,kappa_max=30,subset_cap=8,overlap_max=.7,
                        maxit=200,rows=480,tol=1e-9,round_eps=1e-11,
                        methods=['ell1','joint'],stopping='Direct sketched residual only',
                        final='One whole-basis randomized adaptive KRP sum-round, no STTA',
                        diagnostics='Only after timed solver, no acceptance or stop changes',
                        source_hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest()
                            for f in [Path(__file__),Path(__file__).with_name('orthogonalization.py'),
                                      Path(solver.__file__)]})
            protocol=OUT/'protocol.json'
            normalized=json.loads(json.dumps(config))
            if protocol.exists():
                assert json.loads(protocol.read_text(encoding='utf-8'))==normalized
            else:
                protocol.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
            output=OUT/'confirmation.jsonl'
            done={(x['case']['name'],x['sketch_seed'],x['mode']) for x in
                  map(json.loads,output.read_text(encoding='utf-8').splitlines())} if output.exists() else set()
            jobs=[(c,s,m) for c in CASES for s in SEEDS for m in ('ell1','joint')]
            random.Random(2026101903).shuffle(jobs)
            for c,s,m in jobs:
                if (c['name'],s[0],m) not in done:
                    run(c,s,m,'confirmation')


if __name__=='__main__':
    main()
