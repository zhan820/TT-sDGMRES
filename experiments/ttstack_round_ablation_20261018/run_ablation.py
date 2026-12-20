# -*- coding: utf-8 -*-
"""2x2 outer-sketch/inner-rounding ablation with all observations retained."""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import argparse
import csv
import json
import math
import platform
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/sketch_comparison_20261018'))
from problem_solver import setup_problem, solve, diagnose, core, _make_rounder
from sketches import make_sketch
import numpy as np
import scipy
import torch
from threadpoolctl import threadpool_limits,threadpool_info
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

OUT=ROOT/'output/experiments/ttstack_round_ablation_20261018'
CASES=[dict(name='N8x3',n=8,d=3,seed=101,family='neumann'),
       dict(name='N10x4',n=10,d=4,seed=102,family='neumann'),
       dict(name='J8x4',n=8,d=4,seed=104,family='jordan_neumann')]
SEEDS=[17,29,43,59,71]
SETTINGS=dict(maxit=96,tol=1e-9,round_eps=1e-11,window=4,max_seconds=120.0)
CONFIGS=[dict(name='KR_KRP',outer='kr',inner='randomized'),
         dict(name='TTS_KRP',outer='ttstack_r8',inner='randomized'),
         dict(name='KR_TTS',outer='kr',inner='ttstack_r4'),
         dict(name='TTS_TTS',outer='ttstack_r8',inner='ttstack_r4')]


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return x.item()
    return x


def write(out,name,row):
    with (out/(name+'.jsonl')).open('a',encoding='utf-8') as f:
        f.write(json.dumps(clean(row),ensure_ascii=False,allow_nan=False)+'\n')
        f.flush()


def load(out,name):
    p=out/(name+'.jsonl')
    return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []


def get_problem(c):return setup_problem(c['n'],c['d'],c['seed'],family=c['family'])


def run_one(out,name,case,config,seed,settings=SETTINGS):
    key=f"{case['name']}_{config['name']}_{seed}"
    problem=get_problem(case)
    params=dict(settings,seed=20261018+1009*seed,rounding=config['inner'])
    row=dict(key=key,case=case['name'],config=config,seed=seed,params=params,
             problem=problem['metadata'],rows=256)
    tick=time.perf_counter()
    try:
        # New rounder import occurs outside the solver timer in every arm.
        _make_rounder(config['inner'],params['seed'])
        st=time.perf_counter(); sketch=make_sketch(config['outer'],problem['shape'],256,seed)
        row['setup_seconds']=time.perf_counter()-st
        sketch.apply(problem['b'])
        result=solve(problem,sketch,**params)
        row.update(summary=result['summary'],history=result['history'],
                   total_seconds=row['setup_seconds']+result['summary']['total_seconds'],
                   outer_metadata=sketch.metadata,status='completed')
        # Evaluation is outside solver timer and never changes its stop.
        row['diagnostics']=diagnose(problem,result['solution'])
        z=row['diagnostics']
        row['accuracy_met']=bool(z['transformed_rel_residual']<=1e-5 and z['drazin_forward_error']<=1e-3)
    except Exception as er:
        row.update(status='error',error=repr(er),traceback=traceback.format_exc(),
                   failed_wall_seconds=time.perf_counter()-tick,accuracy_met=False)
    write(out,name,row)
    print(f"{name} {key}: {row['status']} k={row.get('summary',{}).get('iterations')} "
          f"t={row.get('total_seconds',row.get('failed_wall_seconds')):.3f}s "
          f"error={row.get('diagnostics',{}).get('drazin_forward_error')}",flush=True)
    return row


def pilot(out):
    done={r['key'] for r in load(out,'pilot')}
    for case in CASES:
        # Independent seed=11; both inner ranks tested only in this pilot.
        configs=[dict(name='TTS_KRP',outer='ttstack_r8',inner='randomized'),
                 dict(name='TTS_TTS4',outer='ttstack_r8',inner='ttstack_r4'),
                 dict(name='TTS_TTS8',outer='ttstack_r8',inner='ttstack_r8')]
        random.Random(case['seed']).shuffle(configs)
        for cfg in configs:
            if f"{case['name']}_{cfg['name']}_11" not in done:
                run_one(out,'pilot',case,cfg,11)


def formal(out,inner_rank):
    configs=[dict(c) for c in CONFIGS]
    for c in configs:
        if c['name'].endswith('_TTS'):c['inner']=f'ttstack_r{inner_rank}'
    path=out/'protocol.json'
    protocol=dict(cases=CASES,seeds=SEEDS,settings=SETTINGS,configs=configs,
        rows=256,inner_block_rank=inner_rank,outer_block_rank=8,
        precision='float64',torch_threads=torch.get_num_threads(),blas=threadpool_info(),
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,platform=platform.platform()),
        accuracy_evaluation='post-run transformed relative residual <=1e-5 and Drazin forward error <=1e-3',
        stopping='sketched LS residual <=1e-9 only; no physical residual checks',
        seed_policy='paired outer seeds; paired round seed=20261018+1009*seed; independent streams',
        sample_settings=dict(initial_block=8,increment=8,validation_samples=16,safety_factor=0.5),
        inner_replacement='TTStack applies to range samples, shared norm estimator, and fresh independent validation samples; same empirical adaptive rank policy',
        comparison='Four arms re-run on current machine; do not mix old timing batches',
        time_policy='setup+solve includes all local and final rounding; problem, sketch warmup and post-run diagnose excluded',
        main_selection='Inner R fixed after independent seed11 pilot and before any formal seed',
        date=time.strftime('%Y-%m-%d %H:%M:%S'))
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        assert old['configs']==configs and old['settings']==SETTINGS,'Protocol changed; use a new directory'
    else:path.write_text(json.dumps(clean(protocol),indent=2,ensure_ascii=False),encoding='utf-8')
    done={r['key'] for r in load(out,'solver')}
    # Shuffle every block (case,seed), so all arms see comparable time drift.
    jobs=[(c,s) for c in CASES for s in SEEDS]
    random.Random(20261018).shuffle(jobs)
    for case,seed in jobs:
        order=[dict(c) for c in configs]
        random.Random(case['seed']+seed).shuffle(order)
        for cfg in order:
            key=f"{case['name']}_{cfg['name']}_{seed}"
            if key not in done:run_one(out,'solver',case,cfg,seed)


def q(v):
    a=np.array(v,dtype=float)
    return dict(n=len(a),median=float(np.median(a)),q25=float(np.quantile(a,.25)),q75=float(np.quantile(a,.75))) if len(a) else dict(n=0)


def summarize(out):
    data=load(out,'solver')
    protocol=json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    expected={(c['name'],f['name'],s) for c in protocol['cases'] for f in protocol['configs'] for s in SEEDS}
    observed={(r['case'],r['config']['name'],r['seed']) for r in data}
    assert len(data)==len(expected)==60 and len(observed)==60 and observed==expected
    result=[]
    paired=[]
    for case in CASES:
        for cfg in protocol['configs']:
            rr=sorted([r for r in data if r['case']==case['name'] and r['config']['name']==cfg['name']],key=lambda r:r['seed'])
            row=dict(case=case['name'],config=cfg['name'],outer=cfg['outer'],inner=cfg['inner'],
                     runs=len(rr),errors=sum(r['status']=='error' for r in rr),
                     accuracy_met=sum(r.get('accuracy_met',False) for r in rr))
            for k in ['total_seconds']:
                row[k]=q([r[k] for r in rr if k in r])
            for k in ['iterations','peak_basis_rank','peak_unrounded_image_rank','sketched_relative_residual']:
                row[k]=q([r['summary'][k] for r in rr if 'summary' in r])
            for k in ['transformed_rel_residual','drazin_forward_error','nullleak']:
                row[k]=q([r['diagnostics'][k] for r in rr if 'diagnostics' in r])
            for k in ['round','reconstruction','sketch','matvec','ls','inner','norm']:
                row['time_'+k]=q([r['summary']['timings'][k] for r in rr if 'summary' in r])
            for k in ['validation_tests','basis_expansions','failed_validation_tests','gaussian_columns']:
                row[k]=q([r['summary']['round_stats'][k]+r['summary']['final_round_stats'][k] for r in rr if 'summary' in r])
            for baseline in ['KR_KRP','TTS_KRP']:
                ratios=[]
                for r in rr:
                    base=next(b for b in data if b['case']==r['case'] and b['config']['name']==baseline and b['seed']==r['seed'])
                    ok='total_seconds' in r and 'total_seconds' in base
                    if ok:ratios.append(r['total_seconds']/base['total_seconds'])
                    paired.append(dict(case=r['case'],config=cfg['name'],seed=r['seed'],baseline=baseline,
                                       time_ratio=r['total_seconds']/base['total_seconds'] if ok else None,
                                       both_accuracy_met=bool(r.get('accuracy_met') and base.get('accuracy_met'))))
                row['paired_ratio_'+baseline]=q(ratios)
            result.append(row)
    for r in data:
        assert r['params']['rounding']==r['config']['inner']
        if 'summary' in r:assert r['summary']['physical_residual_checks_in_solver']==0
    out.joinpath('summary.json').write_text(json.dumps(clean(result),ensure_ascii=False,indent=2),encoding='utf-8')
    out.joinpath('paired_ratios.json').write_text(json.dumps(clean(paired),ensure_ascii=False,indent=2),encoding='utf-8')
    flat=[]
    for r in result:
        fr={k:v for k,v in r.items() if not isinstance(v,dict)}
        for k,v in r.items():
            if isinstance(v,dict):fr.update({k+'_'+kk:vv for kk,vv in v.items()})
        flat.append(fr)
    with out.joinpath('summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    print(json.dumps([{k:r[k] for k in ['case','config','errors','accuracy_met','total_seconds','paired_ratio_KR_KRP','paired_ratio_TTS_KRP']} for r in result],indent=2))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['pilot','formal','summary']);ap.add_argument('--inner-rank',type=int,default=4);ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if args.stage=='pilot':pilot(args.out)
        if args.stage=='formal':formal(args.out,args.inner_rank)
        if args.stage=='summary':summarize(args.out)


if __name__=='__main__':main()
