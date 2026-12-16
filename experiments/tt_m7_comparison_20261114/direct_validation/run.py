"""Plan, validate or execute the two-case direct TT-sDGMRES studies."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zipfile
from collections import defaultdict
from statistics import median

HERE = Path(__file__).resolve().parent
FAMILY = 'tt_m7_comparison_20261114'
ARCH_SHA = '0b32f35e5aef537552c457ce20eedeff153c48facfca49582bc51e0430c53daf'
CASES = ('poisson', 'jordan')
TARGET = .6
BASE = 1e-12


def design(smoke):
    return dict(
        embedded=dict(n=7,d=3,q=4,rows=[32,64],ranks=[2,8],repeats=2) if smoke else
                 dict(n=12,d=7,q=12,rows=[128,256,480,768,1024,2048,5152],
                      ranks=[2,4,8,16],repeats=100),
        diag=dict(n=7,d=3,steps=4,rows=480,repeats=1,levels=[BASE,1e-4]) if smoke else
             dict(n=8,d=4,steps=16,rows=480,repeats=5,levels=[BASE,1e-10,1e-8,1e-6,1e-4]),
        smoke=smoke, cases=list(CASES), delta=TARGET, source=ARCH_SHA)


def backend(folder, cpu):
    """Load the same source-only snapshot from Fig. 5.1 on both platforms."""
    if (HERE/'suite_models.py').is_file():
        root = HERE
    else:
        archive = HERE.parents[2]/'output'/'experiments'/FAMILY/'neumann_sketches_12pow7/neumann_sketches.zip'
        if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCH_SHA:
            raise RuntimeError('Fig. 5.1 archive hash mismatch')
        root = Path(folder).resolve()
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.startswith('sources/') and name.endswith('.py'):
                    f = (root/name[8:]).resolve()
                    if root not in f.parents:
                        raise ValueError(name)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    data = z.read(name)
                    if cpu and name.endswith(('sketches.py','fused_sketch.py','original_krp.py')):
                        # Match the archived Fig. 5.1 CPU check. The GPU sources stay unchanged.
                        data = data.replace(b'device.type != "cuda"', b'device.type != "cpu"')
                        data = data.replace(b'.to("cuda")', b'.to("cpu")')
                    f.write_bytes(data)
    sys.path[:0] = [str(root/'experiments'/FAMILY),str(root)]
    return root


def write_json(path,obj):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False),encoding='utf8')
    tmp.replace(path)


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(data):
    from scipy.stats import beta
    from theory import bounds
    groups = defaultdict(list)
    result = []
    for row in data:
        groups[tuple(row[k] for k in ('case','n','d','q','method','s','R','P'))].append(row)
    for keys, rows in sorted(groups.items()):
        case,n,d,q,method,s,R,P = keys
        count = len(rows)
        if len({x['map_seed'] for x in rows}) != count:
            raise ValueError("Repeated independent-trial seed")
        ds = [x['delta'] for x in rows]
        k = sum(x > TARGET for x in ds)
        # Pointwise two-sided exact binomial intervals for each fixed configuration.
        low = beta.ppf(.025,k,count-k+1) if k else 0.
        high = beta.ppf(.975,k+1,count-k) if k<count else 1.
        info = dict(bound_37a=None,bound_37b=None,bound_moment=None,moment_order=None,h=None)
        if method == 'BTTS':
            info.update(bounds((n,)*d,q,R,P,TARGET))
        result.append(dict(case=case,n=n,d=d,q=q,method=method,s=s,R=R,P=P,
                           delta_median=median(ds),delta_max=max(ds),failures=k,
                           trials=count,failure_rate=k/count,ci_low=low,ci_high=high,**info))
    return result


def export(out, plan, parts):
    from report import plot
    cp = out/'records'
    def read(key):
        return json.loads((cp/(key+'.json')).read_text(encoding='utf8'))
    e = plan['embedded']
    t = plan['diag']
    summaries, diag = [], []
    if 'embedding' in parts:
        obs = [r for c in CASES for i in range(e['repeats']) for r in read(f'embed_{c}_{i}')]
        summaries = summary(obs)
        expected = (len(e['rows'])-int(5152 in e['rows']))*(1+2*len(e['ranks']))+int(5152 in e['rows'])
        if len(summaries)!=2*expected or any(x['trials']!=e['repeats'] for x in summaries):
            raise ValueError("Incomplete sampling grid")
        write_csv(out/'embedding_trials.csv',obs)
        write_csv(out/'embedding_summary.csv',summaries)
        for s in summaries:
            if s['method']=='BTTS' and s['R']==8 and s['s'] in (64,480,5152):
                print('EMBEDDING',s['case'],s['s'],s['failures'],s['trials'],s['delta_median'],flush=True)
    if 'diag' in parts:
        diag = [r for c in CASES for i in range(t['repeats']) for j in range(len(t['levels']))
                for r in read(f'diag_{c}_{i}_{j}')]
        unique = {(r['case'], r['eps_b'],r['eps_x'],r['repeat'],r['step']) for r in diag}
        if len(unique) != len(diag) or len(diag) != 2*t['steps']*t['repeats']*(2*len(t['levels'])-1):
            raise ValueError("Incomplete diagnostics")
        write_csv(out/'diagnostics.csv',diag)
        stats = []
        for c in CASES:
            group = [r for r in diag if r['case']==c]
            audit = dict(case=c, steps=len(group), eligible=sum(x['eligible'] for x in group),
                         resolved=sum(x['gap_resolved'] for x in group),
                         max_identity_defect=max(x['identity_defect'] for x in group),
                         max_column_defect=max(x['column_defect'] for x in group),
                         max_sketch_defect=max(x['sketch_defect'] for x in group))
            for label in ('412','421','429'):
                v = [x['check_'+label] for x in group if x['check_'+label] is not None]
                audit['applicable_'+label] = len(v)
                audit['violations_'+label] = v.count(False)
            stats.append(audit)
            print('DIAGNOSTIC', audit, flush=True)
        write_csv(out/'diagnostic_audit.csv',stats)
    plot(out, summaries, diag, smoke=plan['smoke'])


def perform(out,plan,device,expected_gpu,parts):
    from engine import torch
    from embedding import trial, make_space
    from diagnostics import diagnostic
    hardware = 'CPU'
    if device=='cuda':
        hardware = torch.cuda.get_device_name(0)
        if not expected_gpu or expected_gpu.lower() not in hardware.lower():
            raise RuntimeError(f'Requested {expected_gpu}, got {hardware}')
        torch.backends.cuda.matmul.allow_tf32 = False
    elif not plan['smoke']:
        raise RuntimeError("Formal measurements require the explicitly requested GPU")
    print('CHECK ONLY' if plan['smoke'] else 'MEASUREMENT', hardware, torch.__version__,flush=True)
    key = dict(plan,device=device,hardware=hardware,torch=str(torch.__version__),
               sources={s:hashlib.sha256((HERE/s).read_bytes()).hexdigest() for s in
                        ('run.py','diagnostics.py','embedding.py','theory.py')})
    cp = out/'records'
    cp.mkdir(parents=True, exist_ok=True)
    marker = out/'settings.json'
    if marker.exists():
        if key != json.loads(marker.read_text(encoding='utf8')):
            raise RuntimeError('Existing experiment has different sources, device or settings')
    elif any(cp.iterdir()):
        raise RuntimeError('Records without a manifest')
    else:
        write_json(marker,key)
    # One run per distinct basis tolerance. Vary eps_x on the common tight basis.
    if 'diag' in parts:
        g = plan['diag']
        for case in CASES:
            for i in range(g['repeats']):
                for j,b in enumerate(g['levels']):
                    path = cp/f'diag_{case}_{i}_{j}.json'
                    if not path.exists():
                        x = g['levels'] if j==0 else [BASE]
                        data = diagnostic(case,g['n'],g['d'],i,g['steps'],g['rows'],b,x,device)
                        write_json(path,data)
                print('DIAG',case,i+1,'/',g['repeats'],flush=True)
        export(out,plan,['diag'])
    if 'embedding' in parts:
        e = plan['embedded']
        for case in CASES:
            basis = None
            for i in range(e['repeats']):
                path = cp/f'embed_{case}_{i}.json'
                if not path.exists():
                    if basis is None:
                        basis,audit = make_space(case,e['n'],e['d'],e['q'],device,plan['smoke'])
                        write_json(out/f'space_{case}.json',audit)
                        print('SPACE',case,audit,flush=True)
                    records = trial(basis,20271145+i,e['rows'],e['ranks'],plan['smoke'])
                    write_json(path,[dict(r,case=case,n=e['n'],d=e['d'],q=e['q']) for r in records])
                if i==0 or (i+1)%10==0 or i+1==e['repeats']:
                    print('SKETCH',case,i+1,'/',e['repeats'],flush=True)
        export(out,plan,['embedding'])


def main():
    ap=argparse.ArgumentParser()
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument('--run',action='store_true')
    modes.add_argument('--smoke',action='store_true')
    modes.add_argument('--report',action='store_true')
    ap.add_argument('--device',choices=['cpu','cuda'])
    ap.add_argument('--gpu')
    ap.add_argument('--part',choices=['all','diag','embedding'],default='all')
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if not (args.run or args.smoke or args.report):
        print(json.dumps(design(False),indent=2))
        return
    if not args.out:
        ap.error('Specify --out to keep checks separate from measurements.')
    parts = ['diag','embedding'] if args.part=='all' else [args.part]
    if args.report:
        key = json.loads((args.out/'settings.json').read_text(encoding='utf8'))
        export(args.out,key,parts)
        return
    if args.run and (args.device!='cuda' or not args.gpu):
        ap.error('Formal run requires --device cuda --gpu MODEL')
    with tempfile.TemporaryDirectory(prefix='btts_direct_') as tmp:
        backend(tmp, args.smoke and args.device != 'cuda')
        perform(args.out,design(args.smoke),args.device or 'cpu',args.gpu,parts)
    print('CHECK COMPLETE' if args.smoke else 'MEASUREMENTS COMPLETE',flush=True)


if __name__ == '__main__':
    main()

