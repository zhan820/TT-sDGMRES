"""Recheck the pilot and final GPU records and rebuild the manuscript table."""
import csv
import hashlib
import json
import math
import itertools
from collections import Counter
from functools import lru_cache
import numpy as np
from pathlib import Path
from statistics import median
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'output/experiments/tt_m7_comparison_20261114/paper_checks/tt_baseline'

@lru_cache(None)
def reference(d):
    """Spectral norms for the saved n=12 tensor-product Neumann problem."""
    n = 12
    u = np.exp(-10*((np.arange(n)+.5)/n-.5)**2)
    D = np.diff(np.eye(n),axis=0)
    L = n**2*(D.T@D)
    eig,Q = np.linalg.eigh(L)
    assert abs(eig[0]) < 1e-11 and eig[1]>0
    eig[0]=0.
    w = (Q.T@u)**2
    ab = []
    xd = []
    for combo in itertools.combinations_with_replacement(range(n),d):
        if combo[-1]==0:
            continue
        mult=math.factorial(d)//math.prod(math.factorial(k) for k in Counter(combo).values())
        weight=mult*math.prod(w[i] for i in combo)
        freq2=math.fsum(eig[i] for i in combo)**2
        ab.append(weight*freq2)
        xd.append(weight/freq2)
    u2=u@u
    direct=d*((L@u)@(L@u))*u2**(d-1)+d*(d-1)*(u@L@u)**2*u2**(d-2)
    assert math.isclose(math.fsum(ab),direct,rel_tol=1e-12)
    return float(eig[1]),math.sqrt(math.fsum(ab)),math.sqrt(math.fsum(xd))


def verify():
    with ZipFile(OUT / 'tt_baseline.zip') as pack:
        script = hashlib.sha256(pack.read('tt_baseline.py')).hexdigest()
        source = pack.read('source.sha256').decode().strip()
    cases = {}
    for name, eps, count in [('pilot',1e-10,2),('formal',1e-13,18)]:
        folder = OUT / name
        data = [json.loads(f.read_text(encoding='utf8')) for f in sorted(folder.glob('*.json'))]
        assert len(data) == count
        with (folder/'summary.csv').open(encoding='utf8',newline='') as f:
            summary=list(csv.DictReader(f))
        assert len(summary) == count
        for row in data:
            assert row['source_hash']==source and row['script_hash']==script
            assert row['gpu']=='Tesla T4' and row['n']==12 and row['eps']==eps
            assert row['tol']==1e-8 and row['cap']==200 and row['problem']['index']==1
            assert len(row['trace'])==row['k'] and row['arnoldi']==row['k']+1
            assert abs(row['eta']-row['verified_eta']) < 1e-11
            assert (row['eta'] <= row['tol']) == (row['status']=='converged')
            assert (row['status']=='converged') == (name=='formal')
            assert row['basis_count']==row['k']+2 and row['forced_x']==0
            key=(name,row['d'],row['seed'],row['method'])
            assert key not in cases
            cases[key]=row
            saved,=[v for v in summary if (int(v['d']),int(v['seed']),v['method'])==key[1:]]
            assert all(row[k]==float(saved[k]) for k in ('seconds','eta','verified_eta','basis_MiB','k'))
    bounds=[]
    for (stage,d,seed,method),v in sorted(cases.items()):
        eig1,ab,xd=reference(d)
        reg=ab*max(v['eta'],v['verified_eta'])/eig1**2
        const=abs(v['x_mean'])*math.sqrt(12**d)
        assert abs(v['x_norm']-xd) <= math.hypot(reg,const)+1e-11*xd
        bounds.append(dict(stage=stage,d=d,seed=seed,method=method,lambda2=eig1,norm_Ab=ab,
                           norm_Drazin=xd,null_rel=const/xd,relative_error_bound=math.hypot(reg,const)/xd))
    with (OUT/'solution_bounds.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(bounds[0]))
        writer.writeheader()
        writer.writerows(bounds)
    table=[]
    for d in [5,6,7]:
        a,b=([cases['formal',d,20262114+i*1000,method] for i in range(3)]
             for method in ('TT-DGMRES','TT-sDGMRES'))
        for x,y in zip(a,b):
            for k in ['operator_hash','rhs_hash']:
                assert x['problem'][k]==y['problem'][k]
        for rows in (a,b):
            out=dict(d=d,method=rows[0]['method'],repeats=len(rows))
            for name in ['k','seconds','eta','basis_MiB','peak_rank','projections','basis_calls',
                         'forced_basis','fallback_basis','relative_constant']:
                out[name]=median(x[name] for x in rows)
            out['min_s']=min(x['seconds'] for x in rows)
            out['max_s']=max(x['seconds'] for x in rows)
            out['arnoldi_s']=median(x['split_seconds']['arnoldi'] for x in rows)
            out['ratio_of_medians']=median(x['seconds'] for x in a)/out['seconds']
            out['median_of_ratios']=median(x['seconds']/y['seconds'] for x,y in zip(a,rows))
            table.append(out)
    with (OUT/'comparison.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print('Maximum residual check discrepancy',max(abs(x['verified_eta']-x['eta']) for x in cases.values()))
    print('Maximum relative constant component',max(x['relative_constant'] for x in cases.values()))
    print('All paired records verified.')


if __name__=='__main__':
    verify()
