import argparse, json, time, hashlib, platform, shutil
from pathlib import Path
from engine import make_problem, operator_audit, solve, ROOT, core

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',default='pilot')
    ap.add_argument('--n',type=int,default=12);ap.add_argument('--d',type=int,default=7)
    ap.add_argument('--maxit',type=int,default=160);ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--seconds',type=float,default=300.)
    ap.add_argument('--function-dim',type=int,default=24)
    ap.add_argument('--rank-cap',type=int,default=160)
    ap.add_argument('--basis-mib',type=int,default=256)
    ap.add_argument('--function-round-eps',type=float,default=1e-11)
    ap.add_argument('--arms',nargs='+',default=['plain','m7_every10'])
    args=ap.parse_args()
    out=ROOT/'output/experiments/tt_m7_comparison_20261114'/args.tag
    if (out/'protocol.json').exists(): raise FileExistsError('Use a fresh tag; preserve existing runs')
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(n=args.n,d=args.d,N=args.n**args.d,maxit=args.maxit,rows=480,
             round_eps=1e-8,tol=1e-8,rank_cap=args.rank_cap,basis_bytes=args.basis_mib*1024**2,
             seconds=args.seconds,function_dim=args.function_dim,function_round_eps=args.function_round_eps,
             function_seconds=90.,seeds=[20261114+37*i for i in range(args.repeats)],
             repeats=args.repeats,period=10,restart=None,initial_guess='zero',
             problem_seed=102,python=platform.python_version(),
             timing='Online includes sketch setup, reconstruction, M7 and true-residual acceptance. '
             'Offline oracle/Arnoldi audits excluded from online, included in wall.',
             policy='Common KRP rounder and cap; failed validation raises, no fallback. '
             'M7 uses A-only Arnoldi sign action, never nullspace oracle. '
             'At correction anchor changes and sketch RHS is refreshed; basis images remain valid.',
             stopping='Both sketched and actual transformed relative residual <= tol. '
             'No Drazin or nullspace oracle in stopping. M7 only at multiples of 10, no extra final call.')
    cfg['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in Path(__file__).parent.glob('*.py')}
    deps=[ROOT/'experiments'/folder/file for folder,file in [
        ('sketch_comparison_20261018','problem_solver.py'),
        ('sketch_comparison_20261018','sketches.py'),
        ('sketch_scaling_20261018','bounded_sketches.py'),
        ('ttstack_paper_sync_20261018','fused_sketch.py'),
        ('sketch_select_orth_20261019','orthogonalization.py'),
        ('rounding_comparison_20261016','random_round.py')]]
    deps += [(Path(__file__).resolve().parents[4] / 'pytorch_version')/name
             for name in ('tt_core.py','runtime_setup.py')]
    cfg['dependency_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in deps}
    snapshot=out/'executed_sources';snapshot.mkdir()
    for p in list(Path(__file__).parent.glob('*.py'))+deps:
        target=snapshot/(p.parent.name+'__'+p.name)
        shutil.copy2(p,target)
    (out/'protocol.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    p=make_problem(args.n,args.d,cfg['problem_seed'])
    (out/'operator_audit.json').write_text(json.dumps(operator_audit(p),indent=2),encoding='utf-8')
    # Prohibit an accidental large dense reconstruction, including in audits.
    if args.n**args.d>10000:
        def forbidden(*a,**k): raise AssertionError('Full tensor reconstruction forbidden')
        core.TTN.dense=forbidden
    rows=[]
    for rep in range(1,args.repeats+1):
        arms=args.arms if rep%2 else list(reversed(args.arms))
        for arm in arms:
            print('START',args.tag,rep,arm,flush=True)
            row=solve(p,cfg,arm,rep,out/f'{arm}_r{rep}')
            rows.append(row)
            print('END',rep,arm,row['status'],'iterations',row['attempted_iterations'],
                  'seconds',round(row['online_seconds'],3),'metrics',row['last_metrics'],
                  'failure',row['failure']['error'] if row['failure'] else None,flush=True)
            (out/'all_summaries.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    print('DONE',out,flush=True)

if __name__=='__main__': main()
