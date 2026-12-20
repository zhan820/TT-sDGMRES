# -*- coding: utf-8 -*-
"""Larger TT-DGMRES scaling, original adaptive KRP rounding unchanged."""
from __future__ import annotations

import os
for _k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_k]='1'
import argparse
import csv
import ctypes
import gc
import hashlib
import json
import math
import platform
import random
import sys
import time
import traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/sketch_comparison_20261018'))
from problem_solver import setup_problem,solve,diagnose
from bounded_sketches import make_bounded_sketch
import numpy as np
import scipy
import torch
from threadpoolctl import threadpool_limits,threadpool_info
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

OUT=ROOT/'output/experiments/sketch_scaling_20261018'
METHODS=['kr','ttstack_r8']
SEEDS=[107,131,163,197,229]
CASE_SEEDS={'N16x5':[107,131,163], 'N12x6':[107,131,163]}
CANDIDATES=[dict(name='N10x4',n=10,d=4,seed=102,family='neumann'),
            dict(name='N12x5',n=12,d=5,seed=105,family='neumann'),
            dict(name='N16x5',n=16,d=5,seed=106,family='neumann'),
            dict(name='N12x6',n=12,d=6,seed=107,family='neumann')]
SETTINGS=dict(maxit=160,tol=1e-9,round_eps=1e-11,window=4,seed=20261018,
              rounding='randomized',max_seconds=120.0,max_basis_bytes=512*1024**2)
ROWS=384
WORKSPACE=256*1024**2


def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.generic):return x.item()
    return x


def load(out,name):
    p=out/(name+'.jsonl')
    return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []


def append(out,name,row):
    with (out/(name+'.jsonl')).open('a',encoding='utf-8') as f:
        f.write(json.dumps(clean(row),ensure_ascii=False,allow_nan=False)+'\n');f.flush()


def memory():
    if sys.platform!='win32':return {}
    class Mem(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
                  ('total_physical',ctypes.c_ulonglong),('available_physical',ctypes.c_ulonglong),
                  ('total_page',ctypes.c_ulonglong),('available_page',ctypes.c_ulonglong),
                  ('total_virtual',ctypes.c_ulonglong),('available_virtual',ctypes.c_ulonglong),
                  ('extended',ctypes.c_ulonglong)]
    m=Mem();m.length=ctypes.sizeof(Mem)
    return {k:int(getattr(m,k)) for k in ['total_physical','available_physical','load']} if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else {}


def one(out,stage,case,method,seed,settings,rows):
    key=f"{case['name']}_{method}_{seed}"
    problem=setup_problem(case['n'],case['d'],case['seed'],family=case['family'])
    row=dict(key=key,case=case['name'],case_config=case,method=method,seed=seed,
             rows=rows,settings=settings,problem=problem['metadata'],
             started=time.strftime('%Y-%m-%d %H:%M:%S'),memory_before=memory())
    tick=time.perf_counter()
    try:
        gc.collect()
        st=time.perf_counter()
        sketch=make_bounded_sketch(method,problem['shape'],rows,seed,max_workspace_bytes=WORKSPACE)
        setup=time.perf_counter()-st
        sketch.apply(problem['b'])
        result=solve(problem,sketch,**settings)
        row.update(status='completed',setup_seconds=setup,total_seconds=setup+result['summary']['total_seconds'],
                   summary=result['summary'],history=result['history'],sketch_metadata=sketch.metadata,
                   sketch_storage_bytes=sketch.storage_bytes)
        # Only post-run reporting; it never affects the algorithm's stop.
        row['diagnostics']=diagnose(problem,result['solution'])
        z=row['diagnostics']
        row['accuracy_met']=bool(z['transformed_rel_residual']<=1e-5 and z['drazin_forward_error']<=1e-3)
        del result,sketch
    except Exception as er:
        row.update(status='error',error=repr(er),traceback=traceback.format_exc(),
                   failed_wall_seconds=time.perf_counter()-tick,accuracy_met=False)
    row['memory_after']=memory()
    append(out,stage,row)
    s=row.get('summary',{});z=row.get('diagnostics',{})
    print(f"{stage} {key}: {row['status']}/{s.get('status')} "
          f"k={s.get('iterations')} t={row.get('total_seconds',row.get('failed_wall_seconds',0)):.3f}s "
          f"ranks={s.get('peak_basis_rank')}/{s.get('peak_unrounded_image_rank')} "
          f"res={z.get('transformed_rel_residual')} err={z.get('drazin_forward_error')}",flush=True)
    gc.collect()
    return row


def pilot(out,selected):
    done={r['key'] for r in load(out,'pilot')}
    for c in CANDIDATES:
        if selected and c['name'] not in selected:continue
        # Same independent pilot seed, KR first estimates feasible resources.
        for method in METHODS:
            key=f"{c['name']}_{method}_11"
            if key not in done:one(out,'pilot',c,method,11,SETTINGS,ROWS)


def freeze(out,selected):
    cases=[c for c in CANDIDATES if not selected or c['name'] in selected]
    settings=dict(SETTINGS,max_seconds=180.0)
    p=dict(cases=cases,methods=METHODS,seeds=SEEDS,
           case_seeds={c['name']:CASE_SEEDS.get(c['name'],SEEDS) for c in cases},
           settings=settings,rows=ROWS,
           max_workspace_bytes=WORKSPACE,
           dtype='float64',device='CPU',torch_threads=1,blas=threadpool_info(),
           python=sys.version,numpy=np.__version__,torch=torch.__version__,scipy=scipy.__version__,platform=platform.platform(),
           memory_at_freeze=memory(),started=time.strftime('%Y-%m-%d %H:%M:%S'),
           inner_rounding='original Gaussian Khatri-Rao adaptive rounder, unchanged sample widths8/8/16 and safety_factor=.5',
           outer_ttstack='R=8, P=rows/8; compare same rows and same problem, same inner Round RNG',
           stopping='only sketched LS relative residual <=tol; true transformed residual and known Drazin error after run only',
           accuracy_evaluation='transformed relative residual <=1e-5 and Drazin forward error <=1e-3',
           pairing='method/KR by same problem and outer seed; both completions and physical accuracy required for speed comparison',
           timing='setup+solver includes complete basis generation and final reconstruction; excludes problem, warmup and diagnose',
           resource='512MiB retained basis cap and 180s formal soft iteration cap; pilot uses120s; final reconstruction included; resource-limit is not success',
           case_selection='Candidate ladder decided before independent seed11 pilot; formal N10x4,N12x5,N16x5 frozen before held-out seeds. N12x6 exploratory pilot only. Largest case uses3 paired seeds because KR pilot took94s, smaller cases5. Pilot failures retained.',
           workspace_selection='Exploratory pilot used64MiB. Before formal seeds, raise BOTH methods to256MiB because the KR fixed reorder at image rank800,n16 alone exceeds64MiB. Formal speeds must not be inferred from pilot timings.',
           note='No full physical tensor/matrix is assembled, including diagnostics; N and actual TT storage ranks reported together.')
    sources=[Path(__file__),Path(__file__).with_name('bounded_sketches.py'),
             ROOT/'experiments/sketch_comparison_20261018/problem_solver.py',
             ROOT/'experiments/sketch_comparison_20261018/sketches.py',
             ROOT/'experiments/rounding_comparison_20261016/random_round.py']
    p['source_hashes']={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources}
    path=out/'protocol.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        for k in ['cases','methods','seeds','case_seeds','settings','rows','max_workspace_bytes']:assert old[k]==p[k],(k,'Protocol changed; choose new out dir')
        return old
    path.write_text(json.dumps(clean(p),ensure_ascii=False,indent=2),encoding='utf-8')
    return p


def formal(out,selected):
    p=freeze(out,selected)
    done={r['key'] for r in load(out,'solver')}
    jobs=[(c,s) for c in p['cases'] for s in p['case_seeds'][c['name']]]
    random.Random(2026101802).shuffle(jobs)
    for c,s in jobs:
        order=METHODS.copy();random.Random(c['seed']+s).shuffle(order)
        for method in order:
            if f"{c['name']}_{method}_{s}" not in done:one(out,'solver',c,method,s,p['settings'],p['rows'])


def q(values):
    a=np.asarray(values,dtype=float)
    return dict(n=len(a),median=float(np.median(a)),q25=float(np.quantile(a,.25)),q75=float(np.quantile(a,.75)),min=float(np.min(a)),max=float(np.max(a))) if len(a) else dict(n=0)


def summarize(out):
    p=json.loads((out/'protocol.json').read_text(encoding='utf-8'));raw=load(out,'solver')
    expected={(c['name'],m,s) for c in p['cases'] for m in METHODS for s in p['case_seeds'][c['name']]}
    assert len(raw)==len(expected) and {(r['case'],r['method'],r['seed']) for r in raw}==expected
    assert len({r['key'] for r in raw})==len(expected)
    results=[];paired=[]
    for c in p['cases']:
        for method in METHODS:
            rr=[r for r in raw if r['case']==c['name'] and r['method']==method]
            r=dict(case=c['name'],N=c['n']**c['d'],n=c['n'],d=c['d'],rows=p['rows'],method=method,runs=len(rr),
                   errors=sum(z['status']=='error' for z in rr),accuracy_met_runs=sum(z.get('accuracy_met',False) for z in rr),
                   sketch_stop_runs=sum(z.get('summary',{}).get('status')=='sketch_tolerance_met' for z in rr))
            r['total_seconds']=q([z['total_seconds'] for z in rr if 'total_seconds' in z])
            for k in ['iterations','peak_basis_rank','peak_unrounded_image_rank','basis_storage_bytes']:
                r['peak_image_rank' if k=='peak_unrounded_image_rank' else k]=q([z['summary'][k] for z in rr if 'summary' in z])
            for k in ['sketch','round','reconstruction','matvec','ls','inner','norm']:
                r['time_'+k]=q([z['summary']['timings'][k] for z in rr if 'summary' in z])
            for k in ['transformed_rel_residual','drazin_forward_error','nullleak']:
                r[k]=q([z['diagnostics'][k] for z in rr if 'diagnostics' in z])
            tr=[];sr=[];allratios=[]
            for z in rr:
                b=next(b for b in raw if b['case']==c['name'] and b['method']=='kr' and b['seed']==z['seed'])
                completed='total_seconds' in z and 'total_seconds' in b
                eligible=bool(completed and z.get('accuracy_met') and b.get('accuracy_met') and
                              z['summary']['status']=='sketch_tolerance_met' and b['summary']['status']=='sketch_tolerance_met')
                ratio=z['total_seconds']/b['total_seconds'] if completed else None
                if completed:allratios.append(ratio)
                if eligible:
                    tr.append(ratio);sr.append(z['summary']['timings']['sketch']/b['summary']['timings']['sketch'])
                paired.append(dict(case=c['name'],N=r['N'],method=method,seed=z['seed'],eligible=eligible,
                                   total_ratio=ratio,sketch_ratio=z['summary']['timings']['sketch']/b['summary']['timings']['sketch'] if completed else None,
                                   own_status=z.get('summary',{}).get('status',z['status']),baseline_status=b.get('summary',{}).get('status',b['status'])))
            r['paired_kr_time_ratio']=q(tr);r['paired_kr_sketch_ratio']=q(sr);r['all_completed_time_ratio']=q(allratios)
            results.append(r)
    for r in raw:
        assert r['settings']==p['settings'] and r['settings']['rounding']=='randomized'
        if 'summary' in r:
            assert r['summary']['physical_residual_checks_in_solver']==0
            assert r['summary']['round_stats']['norm_policy']=='shared_KRP_estimate'
            assert r['summary']['round_stats']['deterministic_rounding_fallbacks']==0
    (out/'summary.json').write_text(json.dumps(clean(results),ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'paired_ratios.json').write_text(json.dumps(clean(paired),ensure_ascii=False,indent=2),encoding='utf-8')
    flat=[]
    for r in results:
        fr={k:v for k,v in r.items() if not isinstance(v,dict)}
        for k,v in r.items():
            if isinstance(v,dict):fr.update({k+'_'+kk:vv for kk,vv in v.items()})
        flat.append(fr)
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    check=dict(expected=len(expected),observed=len(raw),unique=True,settings_match=True,
               inner_rounding='KRP',physical_residual_checks=0,errors=sum(r['status']=='error' for r in raw),
               accuracy_met=sum(r.get('accuracy_met',False) for r in raw),
               resource_limited=sum(r.get('summary',{}).get('status') in ['time_limit','basis_storage_limit'] for r in raw))
    (out/'integrity_checks.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    print(json.dumps([{k:r[k] for k in ['case','method','errors','accuracy_met_runs','total_seconds','paired_kr_time_ratio','paired_kr_sketch_ratio','peak_basis_rank','peak_image_rank']} for r in results],indent=2))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['pilot','formal','summary']);ap.add_argument('--cases',nargs='*');ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if args.stage=='pilot':pilot(args.out,args.cases)
        if args.stage=='formal':formal(args.out,args.cases)
        if args.stage=='summary':summarize(args.out)


if __name__=='__main__':main()
