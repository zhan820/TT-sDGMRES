"""Transparent stress screening and paired TT experiments; no injected iterate noise."""
import argparse
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'sio_anchor_comparison_20261115'))
from engine import solve,online_problem,core,np,torch
from stress_problems import make_stress_problem,audit_stress,operator_audit_stress


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--shears',nargs='+',type=float,default=[0.,4.,8.,16.])
    p.add_argument('--n',type=int,default=12); p.add_argument('--d',type=int,default=6)
    p.add_argument('--maxit',type=int,default=120); p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--seconds',type=float,default=180.)
    p.add_argument('--rank-cap',type=int,default=128)
    p.add_argument('--round-eps',type=float,default=1e-8)
    p.add_argument('--tol',type=float,default=1e-8)
    p.add_argument('--seed',type=int,default=20261201)
    p.add_argument('--problem-seed',type=int,default=102)
    p.add_argument('--reference',default='paired_cp')
    p.add_argument('--spectrum',choices=['spread_mixed','few_mixed','few_positive'],default='spread_mixed')
    p.add_argument('--pairs',type=int,default=3)
    p.add_argument('--arms',nargs='+',default=['plain_sio','anchored_sio'])
    p.add_argument('--stage',choices=['screen','formal','sensitivity'],default='formal')
    args=p.parse_args()
    out=ROOT/'output/experiments/sio_pollution_stress_20261115'/args.tag
    out.mkdir(parents=True,exist_ok=False)
    cfg=dict(n=args.n,d=args.d,N=args.n**args.d,shears=args.shears,
        cases=[(f'oblique_shear_{s:g}' if args.spectrum=='spread_mixed' else f'oblique_{args.spectrum}_shear_{s:g}') for s in args.shears],arms=args.arms,
        maxit=args.maxit,repeats=args.repeats,seconds=args.seconds,rank_cap=args.rank_cap,
        basis_bytes=512*1024**2,rows=480,orth_budget=4,round_eps=args.round_eps,tol=args.tol,
        check_every=10,audit_every=10,seeds=[args.seed+37*j for j in range(args.repeats)],
        problem_seed=args.problem_seed,reference=args.reference,reference_pairs=args.pairs,spectrum=args.spectrum,
        stage=args.stage,restart=None,initial_guess='zero',index=1,
        python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
        precision='CPU float64, one BLAS/Torch thread',sketch='O-TTStack r8, 480 rows, independent S and Theta',
        SIO_definition='Sketch-and-select pinv, top four coefficients without subset refit',
        baseline='Unmodified previous solver: physical basis Ab; LS columns SA^2V; one sum-round',
        anchored='Unmodified previous solver: latent basis b; LS columns SA^3U; latent sum-round + A + output round',
        stopping='Actual post-output true and sketched transformed residuals both <= tol',
        timing='Online includes setup and actual stopping checks; all oracle/audit/log/core-copy diagnostics excluded, included in wall; final export excluded',
        screen_selection='All candidate records retained. Screen only baseline; select by pollution magnitude and numerical audit, never by anchored superiority. Formal seeds independent.',
        screening_target_null_relative_error=1e-4,online_null_monitor=False,iterate_pollution_injection=False,
        global_dense_allocations=False,
        stress_metrics='Q(x-reference), Q norm, distance to range, projected-decomposition cancellation, total Drazin error',
        resource_limit_type='Soft checkpoints; basis budget is not process memory ceiling')
    old=HERE.parent/'sio_anchor_comparison_20261115'
    files=list(HERE.glob('*.py'))+[old/x for x in ['engine.py','imports.py','problems.py']]
    dependencies=[('tt_m7_comparison_20261114','engine.py'),
        ('sketch_comparison_20261018','problem_solver.py'),
        ('sketch_comparison_20261018','sketches.py'),
        ('sketch_scaling_20261018','bounded_sketches.py'),
        ('ttstack_paper_sync_20261018','fused_sketch.py'),
        ('sketch_select_orth_20261019','orthogonalization.py'),
        ('rounding_comparison_20261016','random_round.py')]
    files += [ROOT/'experiments'/folder/name for folder,name in dependencies]
    files += [Path(core.__file__),Path(sys.modules['runtime_setup'].__file__)]
    files=list(dict.fromkeys(files))
    cfg['source_sha256']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    snap=out/'executed_sources'; snap.mkdir()
    for f in files:shutil.copy2(f,snap/(f.parent.name+'__'+f.name))
    (out/'protocol.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    if cfg['N']>10000:
        def forbidden(*a,**kw): raise AssertionError('Global dense reconstruction forbidden')
        core.TTN.dense=forbidden
    summaries=[]
    for shear in args.shears:
        problem=make_stress_problem(n=args.n,d=args.d,shear=shear,seed=args.problem_seed,
                                   reference=args.reference,pairs=args.pairs,spectrum=args.spectrum)
        case=problem['metadata']['case']; folder=out/case; folder.mkdir()
        (folder/'operator_audit.json').write_text(json.dumps(operator_audit_stress(problem),ensure_ascii=False,indent=2),encoding='utf-8')
        (folder/'reference_audit.json').write_text(json.dumps(audit_stress(problem,problem['reference']),ensure_ascii=False,indent=2),encoding='utf-8')
        for repeat in range(1,args.repeats+1):
            order=args.arms if repeat%2 else list(reversed(args.arms))
            for arm in order:
                target=folder/f'{arm}_r{repeat}'
                print('START',args.tag,case,repeat,arm,flush=True)
                result=solve(online_problem(problem),cfg,arm,repeat,target,
                             audit_fn=lambda x,p=problem:audit_stress(p,x))
                result.update(case=case,shear=shear)
                rows=[json.loads(z) for z in (target/'history.jsonl').read_text(encoding='utf-8').splitlines()]
                extras=['projector_norm','output_null_relative_error','reference_null_coefficient',
                    'distance_to_range_relative','projected_decomposition_cancellation_ratio',
                    'null_coefficient_precision_discrepancy']
                result['last_stress_metrics']={k:rows[-1].get(k) for k in extras}
                result['max_null_relative_error']=max(z['null_relative_error'] for z in rows)
                (target/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
                summaries.append(result)
                (out/'all_summaries.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf-8')
                print('END',case,repeat,arm,result['status'],'k',result['last_completed_iteration'],
                    'seconds',round(result['online_seconds'],3),'peak_null',result['max_null_relative_error'],
                    'last',result['last_metrics'],'failure',result['failure']['error'] if result['failure'] else None,flush=True)
    print('DONE',out,flush=True)


if __name__=='__main__': main()
