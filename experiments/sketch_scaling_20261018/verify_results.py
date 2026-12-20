# -*- coding: utf-8 -*-
"""Verify frozen sources, complete cohort, original truncation, and pairing."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/experiments/sketch_scaling_20261018'


def main():
    p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    raw=[json.loads(s) for s in (OUT/'solver.jsonl').read_text(encoding='utf-8').splitlines()]
    expected={(c['name'],m,s) for c in p['cases'] for m in p['methods'] for s in p['case_seeds'][c['name']]}
    assert len(raw)==len(expected) and len({r['key'] for r in raw})==len(raw)
    assert {(r['case'],r['method'],r['seed']) for r in raw}==expected
    for filename,sha in p['source_hashes'].items():
        assert hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()==sha,filename
    for r in raw:
        assert r['settings']==p['settings']
        assert r['rows']==p['rows']
        if 'summary' in r:
            s=r['summary']
            assert s['physical_residual_checks_in_solver']==0
            assert s['rounding']=='randomized'
            assert s['round_stats']['norm_policy']=='shared_KRP_estimate'
            assert s['round_stats']['deterministic_rounding_fallbacks']==0
            assert s['final_round_stats']['deterministic_rounding_fallbacks']==0
            assert abs(r['total_seconds']-r['setup_seconds']-s['total_seconds'])<1e-8
            assert r['sketch_metadata']['max_workspace_bytes']==p['max_workspace_bytes']
    prefix={}
    for case in p['cases']:
        runs=[r for r in raw if r['case']==case['name'] and 'history' in r]
        for step in range(min(len(r['history']) for r in runs)):
            assert len({r['history'][step]['basis_max_rank'] for r in runs})==1,(case['name'],step)
            norms=[r['history'][step]['next_direction_norm'] for r in runs if 'next_direction_norm' in r['history'][step]]
            assert not norms or max(norms)-min(norms)<1e-14,(case['name'],step,'different basis')
        prefix[case['name']]=True
    result=dict(expected=len(expected),observed=len(raw),unique=True,source_hashes_match=True,
                parameters_match=True,inner_rounding='original KRP',physical_residual_checks=0,
                no_deterministic_fallback=True,common_basis_prefix=prefix,
                completed=sum(r['status']=='completed' for r in raw),
                accuracy_met=sum(r.get('accuracy_met',False) for r in raw),
                errors=[dict(key=r['key'],error=r['error']) for r in raw if r['status']=='error'])
    (OUT/'final_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
