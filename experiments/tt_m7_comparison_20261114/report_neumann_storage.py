"""Read the completed Colab cell, re-count every basis, and draw the two storage panels."""
from pathlib import Path
import base64, csv, hashlib, json, math, re, sys, zlib, zipfile
from neumann_storage import OUT, BASE, NB, ORDERS, ARCHIVE, HERE
from plot_neumann_storage import draw

MIB=2**20
methods={'dgmres':'DGMRES','krp16':'TT-sDGMRES (KRP)','two16':'TT-sDGMRES (TTStack)'}
def measured(path):
    nb=json.loads(path.read_text(encoding='utf8'))
    code=next(cell for cell in nb['cells'] if cell['metadata'].get('id')=='storage-run')
    text=''.join(''.join(item.get('text',[])) for item in code['outputs'])
    runs=[]
    for sha,b in re.findall(r'STORAGE_DATA\s+([\da-f]{64})\s+([\w+/=]+)',text):
        data=zlib.decompress(base64.b64decode(b))
        assert hashlib.sha256(data).hexdigest()==sha
        runs.append(json.loads(data))
    print('Verified new records',len(runs))
    assert 'STORAGE_VERIFIED 14' in text and len(runs)==14
    return runs

def read7():
    with zipfile.ZipFile(ARCHIVE) as z:
        return [json.loads(z.read('dgmres.json'))]+[r for r in json.loads(z.read('records.json')) if r['method'] in ('krp16','two16')]

def tt_counts(r):
    n=r['config']['n']
    return [sum(a*b for a,b in zip([1]+v,v+[1]))*n*8 for v in r['basis_ranks']]

def audit(r):
    c=r['config']
    method,d,k=r['method'],c['d'],r['steps']
    assert c['n']==12 and c['N']==12**d and c['restart'] is None and c['initial_guess']=='zero'
    assert c['maxit']==300 and c['seconds']==1000 and c['period']==10 and c['tol']==1e-8
    assert r['env']['gpu']=='NVIDIA L4' and r['env']['dtype']=='torch.float64'
    assert r['problem']['params']['boundary']=='Neumann' and r['problem']['index']==1
    assert r['peak_allocated_bytes']>0 and r['peak_basis_bytes']>0
    val=r.get('verified_residual',r.get('dense_check'))
    assert math.isfinite(val) and abs(val-r['residual'])<max(2e-10,val*1e-5)
    if r['status']=='converged': assert max(val,r['residual'])<=1e-8
    if method=='dgmres':
        assert d<=7 and r['cycles']==1
        count=r['arnoldi_steps']
        assert r['peak_basis_bytes']==8*(12**d)*count
        sketch=0
    else:
        assert c['round_eps']==c['solution_eps']==1e-8 and c['rank_cap']==200
        assert r['main_rows']==r['aux_rows']==480 and r['candidate_size']==16
        assert all(len(ids)<=4 for ids in r['stats']['selected_indices'])
        if r['status']=='converged': assert r['sketch_residual']<=c['tol']
        sketch=2*480*8*12*(d if method=='krp16' else 8*(d-1)+1)
        if d!=7: assert r['sketch_bytes']==sketch
        count=len(r['basis_ranks'])
        assert count==k and sum(tt_counts(r))==r['peak_basis_bytes']
    return dict(d=d,N=12**d,method=method,name=methods[method],gpu=r['env']['gpu'],
            status=r['status'],steps=k,basis_count=count,basis_MiB=r['peak_basis_bytes']/MIB,
            peak_GPU_MiB=r['peak_allocated_bytes']/MIB,host_basis_MiB=r.get('host_basis_bytes',0)/MIB,
            sketch_pair_MiB=sketch/MIB,max_basis_TT_rank=max((max(q) for q in r['basis_ranks']),default=None),
            solve_s=r['online'],residual=r['residual'],verified_residual=val,
            verification=r.get('verification_kind','dense stencil'),source=('Fig. 5.1' if d==7 else 'Neumann_storage'))

def export_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def report(runs):
    keyed={(r['config']['d'],r['method']):r for r in runs}
    keys=[(d,m) for d in range(3,9) for m in methods if not (d==8 and m=='dgmres')]
    assert len(keyed)==len(keys)==len(runs) and set(keys)==set(keyed)
    rows=[audit(keyed[k]) for k in keys]
    fixed=[]
    for d in range(3,9):
        arms=[keyed[d,m] for m in methods if (d,m) in keyed]
        assert all(r['problem']==arms[0]['problem'] for r in arms)
        assert len({r['env']['gpu'] for r in arms})==1
        for f in ('seed','sample_seed','problem_seed'):assert len({r['config'][f] for r in arms})==1
        a,b=arms[-2:]
        k=min(a['steps'],b['steps'])
        for r in [a,b]:
            counts=tt_counts(r)
            fixed.append(dict(d=d,method=r['method'],common_steps=k,basis_at_common_step_MiB=sum(counts[:k])/MIB,
                              final_steps=r['steps'],additional_basis_MiB=sum(counts[k:])/MIB,
                              sketch_pair_MiB=2*480*8*12*(d if r is a else 8*(d-1)+1)/MIB))
    draw(rows,OUT)
    export_csv('storage.csv',rows)
    export_csv('common_steps.csv',fixed)
    (OUT/'records.json').write_text(json.dumps([keyed[k] for k in keys],ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    for r in rows:
        print(r['d'],r['method'],r['status'],r['steps'],round(r['basis_MiB'],5),round(r['peak_GPU_MiB'],4),'%.2e'%r['verified_residual'])
    return rows

if __name__=='__main__':
    path=Path(sys.argv[1]) if len(sys.argv)>1 else NB
    runs=measured(path)
    report(runs+read7())
    if path.resolve()!=NB.resolve():
        NB.write_bytes(path.read_bytes())
