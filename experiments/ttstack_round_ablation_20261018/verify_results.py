# -*- coding: utf-8 -*-
"""Read-only verification of the new factorial experiment."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/experiments/ttstack_round_ablation_20261018'


def main():
    p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    rows=[json.loads(s) for s in (OUT/'solver.jsonl').read_text(encoding='utf-8').splitlines()]
    expected={(c['name'],cfg['name'],seed) for c in p['cases'] for cfg in p['configs'] for seed in p['seeds']}
    assert len(rows)==len(expected)==60
    assert {(r['case'],r['config']['name'],r['seed']) for r in rows}==expected
    assert len({r['key'] for r in rows})==60
    for r in rows:
        assert r['rows']==p['rows']
        assert all(r['params'][k]==val for k,val in p['settings'].items())
        assert r['params']['seed']==20261018+1009*r['seed']
        assert r['params']['rounding']==r['config']['inner']
        if r['status']=='completed':
            assert r['summary']['physical_residual_checks_in_solver']==0
            assert r['summary']['round_stats'].get('deterministic_rounding_fallbacks',0)==0
            assert r['summary']['final_round_stats'].get('deterministic_rounding_fallbacks',0)==0
            assert abs(r['total_seconds']-r['setup_seconds']-r['summary']['total_seconds'])<1e-9
            z=r['diagnostics']
            assert r['accuracy_met']==bool(z['transformed_rel_residual']<=1e-5 and z['drazin_forward_error']<=1e-3)
        else:
            assert r['status']=='error' and r['error'] and r['traceback']
            assert not r['accuracy_met']
    completed=[r for r in rows if r['status']=='completed']
    result=dict(attempts=len(rows),completed=len(completed),errors=len(rows)-len(completed),
        protocol_match=True,all_unique=True,physical_residual_checks=0,
        deterministic_fallbacks=0,accuracy_met=sum(r['accuracy_met'] for r in rows),
        all_completed_accuracy_met=all(r['accuracy_met'] for r in completed),
        max_transformed_residual=max(r['diagnostics']['transformed_rel_residual'] for r in completed),
        max_forward_error=max(r['diagnostics']['drazin_forward_error'] for r in completed),
        errors_preserved=[dict(key=r['key'],error=r['error'],seconds=r['failed_wall_seconds']) for r in rows if r['status']=='error'])
    (OUT/'integrity_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
