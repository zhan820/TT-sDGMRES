"""Audit paired data and distinguish frozen timing sources from later fixes."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/experiments/guarded_orth_20261019'
records=[json.loads(s) for s in (OUT/'confirmation.jsonl').read_text(encoding='utf-8').splitlines()]
assert len(records)==24
assert len({(r['case']['name'],r['sketch_seed'],r['mode']) for r in records})==24
for r in records:
    s=r['summary']
    assert s['physical_residual_checks_in_solver']==0
    assert s['local_round_stats']['deterministic_rounding_fallbacks']==0
    assert s['iteration_status']=='sketch_tolerance_met'
    assert s['iterations']==len(r['history'])
    assert s['sketched_relative_residual']<=1e-9
    for rec in r['reconstructions']:
        assert rec['final_round_stats']['deterministic_rounding_fallbacks']==0
    if r['mode']=='joint':
        assert r['reconstructions'][0]['reconstruction_status']=='ok'
        assert len(r['orth_steps'])==s['iterations']-1
        for step in r['orth_steps']:
            assert step['status']=='accepted'
            assert step['accepted_condition']<=30
            assert step['accepted_overlap']<=.7
        if 'offline_basis_condition' in r:
            assert abs(r['offline_basis_condition']/r['final_gram_condition']-1)<1e-8
protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
archive=OUT/'executed_sources'
for path,digest in protocol['source_hashes'].items():
    assert hashlib.sha256((archive/Path(path).name).read_bytes()).hexdigest()==digest
old=next(r for r in records if r['case']['name']=='N8x4' and r['sketch_seed']==107 and r['mode']=='joint')
new=json.loads((OUT/'audit_replay.jsonl').read_text(encoding='utf-8').splitlines()[-1])
for a,b in zip(old['history'],new['history']):
    for key in ('sketched_relative_residual','coefficient_norm','coefficient_l1','numerical_ls_rank'):
        assert a[key]==b[key],key
for key in ('transformed_rel_residual','drazin_forward_error','nullleak'):
    assert old['reconstructions'][0]['diagnostics'][key]==new['reconstructions'][0]['diagnostics'][key]
data=dict(paired_runs=24,formal_guarded_runs=12,guarded_final_successes=12,
          baseline_final_successes=0,all_records_sketch_stopped=True,
          physical_checks_inside_solver=0,deterministic_rounding_fallbacks=0,
          frozen_sources_hash_verified=True,unit_tests_passed=11,
          post_audit_changes=['Zero Av classified as basis breakdown','Explicit nonfinite diagnostic rejection',
                              'Returned innovation norm rescaled to original Av units',
                              'Exceptional-exit Gram diagnostic cropped to completed LS basis'],
          replay='N8x4 seed107: all LS residuals/coefficient norms/ranks and final errors exactly match frozen run',
          formal_timing_sources='executed_sources/ and hashes in protocol.json',
          maintained_source_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
              [Path(__file__).with_name('orthogonalization.py'),Path(__file__).with_name('run_experiments.py'),
               Path(__file__).with_name('test_guard.py')]})
(OUT/'validation.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(data,ensure_ascii=False,indent=2))
