"""Independent record/provenance checks on completed paired experiments."""
import json,hashlib,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/experiments/tt_m7_comparison_20261114'
report={}
for tag in ('formal','formal_extended','small_tt_control'):
    folder=OUT/tag
    if not (folder/'all_summaries.json').exists(): continue
    cfg=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    summaries=json.loads((folder/'all_summaries.json').read_text(encoding='utf-8'))
    assert len(summaries)==2*cfg['repeats']
    assert cfg['N']==cfg['n']**cfg['d']
    timing_max=0.;same_basis=[];filt=[]
    for s in summaries:
        assert not s['global_dense_allocations']
        assert s['last_completed_iteration']<=s['attempted_iterations']
        timing_max=max(timing_max,abs(s['total_wall_seconds']-s['online_seconds']-s['offline_audit_seconds']))
        if s['status']=='converged_transformed_residual':
            assert s['last_metrics']['true_transformed_residual']<=cfg['tol']
        logs=json.loads((folder/f"{s['arm']}_r{s['repeat']}"/'m7_actions.json').read_text(encoding='utf-8'))
        assert len(logs)==s['m7_calls']
        for z in logs:
            assert z['action_error_certified'] is False
            if z['status']!='failed':
                assert z.get('outer_iteration',z['call']*cfg['period'])%cfg['period']==0
                filt.append(z)
    assert timing_max<.1
    for rep in range(1,cfg['repeats']+1):
        aa=json.loads((folder/f'plain_r{rep}'/'arnoldi_audit.json').read_text(encoding='utf-8'))
        bb=json.loads((folder/f'm7_every10_r{rep}'/'arnoldi_audit.json').read_text(encoding='utf-8'))
        amap={x['iteration']:x for x in aa}
        for b in bb:
            if b['iteration'] not in amap:continue
            a=amap[b['iteration']]
            assert a['selected_indices']==b['selected_indices']
            assert abs(a['relative_arnoldi_defect']-b['relative_arnoldi_defect'])<1e-13
            same_basis.append([rep,b['iteration']])
    numeric_hashes={}
    for rel,h in cfg['source_sha256'].items():
        if Path(rel).name in ('engine.py','run.py'):
            current=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
            numeric_hashes[rel]=current==h
    for name,h in cfg['dependency_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
    if tag!='formal':assert all(numeric_hashes.values())
    report[tag]=dict(passed=True,record_count=len(summaries),N=cfg['N'],
                    time_accounting_max_difference=timing_max,
                    paired_identical_basis_audit_points=same_basis,
                    current_numerical_source_matches=numeric_hashes,
                    successful_function_actions=len(filt),
                    identity_small_filters=sum(z.get('small_filter_identity',False) for z in filt),
                    max_offline_action_error=max([z.get('oracle_action_relative_error',0.) for z in filt] or [0.]))
(OUT/'postcheck.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
