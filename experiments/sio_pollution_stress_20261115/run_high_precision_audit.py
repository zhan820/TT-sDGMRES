"""Offline 60-digit audit of saved final stress-experiment TT cores.

No solver is rerun. The anchor source is reconstructed once from its saved
latent state, using the same unrounded MPO action as the original solver.
"""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import mpmath as mp
from stress_problems import (make_stress_problem,high_precision_null_audit,
                            np,torch,core,stable_norm)


ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/'output/experiments/sio_pollution_stress_20261115/formal_few_mixed_12p6'


def load_tensor(archive,iteration,label,d):
    keys=[f'k{iteration}_{label}_core{mu}' for mu in range(d)]
    for key in keys:
        if key not in archive:
            raise KeyError(f'Missing saved core {key}')
    return core.TTN([torch.as_tensor(archive[key].copy(),dtype=torch.float64) for key in keys])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',type=Path,default=DEFAULT)
    parser.add_argument('--shears',nargs='+',type=float,default=[16.])
    parser.add_argument('--dps',type=int,default=60)
    parser.add_argument('--peak-only',action='store_true',
        help='Audit each run\'s maximum recorded null-error checkpoint, without rerunning final audits')
    args=parser.parse_args()
    cfg=json.loads((args.run_dir/'protocol.json').read_text(encoding='utf-8'))
    output=args.run_dir/'high_precision_audit'
    output.mkdir(exist_ok=True)
    rows=[]; details=[]; references=[]
    started=time.perf_counter()
    for shear in args.shears:
        p=make_stress_problem(n=cfg['n'],d=cfg['d'],shear=shear,
            seed=cfg['problem_seed'],reference=cfg['reference'],
            pairs=cfg['reference_pairs'],spectrum=cfg['spectrum'])
        case=p['metadata']['case']
        refn=stable_norm(p['reference']); qn=stable_norm(p['constant'])
        ref_hp=high_precision_null_audit(p,p['reference'],args.dps)
        references.append(dict(case=case,**ref_hp))
        for repeat in range(1,cfg['repeats']+1):
            for arm in cfg['arms']:
                tic=time.perf_counter()
                folder=args.run_dir/case/f'{arm}_r{repeat}'
                summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
                if args.peak_only:
                    history=[json.loads(line) for line in (folder/'history.jsonl').read_text(encoding='utf-8').splitlines()]
                    selected=max(history,key=lambda r:r['null_relative_error'])
                    k=selected['iteration']
                    old=selected['null_relative_error']
                else:
                    k=summary['last_completed_iteration']
                    old=summary['last_metrics']['null_relative_error']
                with np.load(folder/'candidate_tt_cores.npz',allow_pickle=False) as archive:
                    x=load_tensor(archive,k,'x',cfg['d'])
                    latent=(load_tensor(archive,k,'latent',cfg['d'])
                            if arm=='anchored_sio' and not args.peak_only else None)
                hp=high_precision_null_audit(p,x,args.dps)
                main_abs=abs(hp['error_null_coefficient_float'])*qn/refn
                row=dict(case=case,arm=arm,repeat=repeat,iteration=k,
                    status=summary['status'],decimal_digits=args.dps,
                    checkpoint_selection=('Maximum recorded double-precision null_relative_error'
                        if args.peak_only else 'Last completed checkpoint'),
                    reference_norm=refn,projector_norm=p['metadata']['measured_projector_norm'],
                    null_relative_error_original=old,
                    null_relative_error_mp=main_abs,
                    null_relative_error_absolute_difference=abs(main_abs-old),
                    null_relative_error_relative_difference=abs(main_abs-old)/max(main_abs,1e-300),
                    output_null_coefficient_mp=hp['output_null_coefficient_mp'],
                    reference_null_coefficient_mp=hp['reference_null_coefficient_mp'],
                    error_null_coefficient_mp=hp['error_null_coefficient_mp'],
                    source_null_coefficient_mp=None,rounding_null_coefficient_mp=None,
                    round_error_norm=None,round_error_relative_norm=None,
                    source_null_relative=None,rounding_null_relative=None,
                    output_round_relation_defect_mp=None)
                detail=dict(case=case,arm=arm,repeat=repeat,iteration=k,output=hp)
                if latent is not None:
                    source=p['action'](latent)
                    error=core.ttn_axpy(x,source,-1.,eps=None)
                    hp_source=high_precision_null_audit(p,source,args.dps)
                    hp_round=high_precision_null_audit(p,error,args.dps)
                    error_norm=stable_norm(error); source_norm=stable_norm(source)
                    with mp.workdps(args.dps):
                        output_coefficient=mp.mpf(hp['output_null_coefficient_mp'])
                        source_coefficient=mp.mpf(hp_source['output_null_coefficient_mp'])
                        round_coefficient=mp.mpf(hp_round['output_null_coefficient_mp'])
                        identity_defect=mp.nstr(output_coefficient-source_coefficient-round_coefficient,args.dps)
                    row.update(source_null_coefficient_mp=hp_source['output_null_coefficient_mp'],
                        rounding_null_coefficient_mp=hp_round['output_null_coefficient_mp'],
                        round_error_norm=error_norm,
                        round_error_relative_norm=error_norm/max(source_norm,1e-300),
                        source_null_relative=abs(float(source_coefficient))*qn/refn,
                        rounding_null_relative=abs(float(round_coefficient))*qn/refn,
                        output_round_relation_defect_mp=identity_defect)
                    detail.update(source=hp_source,rounding_error=hp_round,
                        source_norm=source_norm,round_error_norm=error_norm,
                        source_max_rank=max(source.ranks),latent_max_rank=max(latent.ranks))
                row['offline_audit_seconds']=time.perf_counter()-tic
                rows.append(row); details.append(detail)
                print(case,arm,repeat,'Qerr=',f'{main_abs:.6g}',
                      'Qsource=',row['source_null_relative'],
                      'Qround=',row['rounding_null_relative'],
                      'seconds=',round(row['offline_audit_seconds'],3),flush=True)
    csv_name='peak_null_audit.csv' if args.peak_only else 'final_null_audit.csv'
    json_name='peak_audit.json' if args.peak_only else 'audit.json'
    source_name=('executed_run_high_precision_peak_audit.py' if args.peak_only
                 else 'executed_run_high_precision_audit.py')
    with (output/csv_name).open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    report=dict(decimal_digits=args.dps,elapsed_offline_seconds=time.perf_counter()-started,
        checkpoint_selection=('Each run\'s largest recorded double-precision null-error checkpoint is independently verified. This does not claim all checkpoints were rescanned in high precision.'
            if args.peak_only else 'Final completed checkpoint'),
        solver_rerun=False,oracle_used_online=False,full_tensor_reconstruction=False,
        definition='Q error uses ell^T(x-reference); raw ell^T x and reference floor are retained separately.',
        anchor_definition='source=A(saved latent), round error=stored output-source. Signed relation Qx=Qsource+Qround is audited. Qsource includes stored operator and action floating errors.',
        precision_scope='All local physical contractions and rank contractions of stored float64 cores use mpmath. Norms remain stable float64 TT QR norms. No claim that the manufactured floating operator is exactly singular.',
        references=references,rows=rows,details=details,
        executed_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/json_name).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    (output/source_name).write_bytes(Path(__file__).read_bytes())
    print('DONE',output,flush=True)


if __name__=='__main__':
    main()
