"""Integrity checks on the actual benchmark, separate from timing."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"output/experiments/sketch_comparison_20261018"


def main():
    protocol=json.loads((OUT/"protocol_final.json").read_text(encoding="utf-8"))
    result={}
    data={}
    for name,expected in [("micro",270),("geometry",270),("solver",60)]:
        rows=[json.loads(s) for s in (OUT/(name+".jsonl")).read_text(encoding="utf-8").splitlines()]
        assert len(rows)==expected,(name,len(rows))
        assert len({r['key'] for r in rows})==expected,(name,"duplicate keys")
        assert all(r["status"]!="error" for r in rows),(name,"error rows; inspect raw results")
        data[name]=rows
        result[name]=dict(observed=len(rows),expected=expected,unique_keys=expected,errors=0)
    solver=data['solver']
    expected={(c['name'],m,s) for c in protocol['cases'] for m in protocol['solver_methods'] for s in protocol['seeds']}
    observed={(r['case'],r['method'],r['seed']) for r in solver}
    assert observed==expected,"Incorrect formal cases/methods/seeds"
    for r in solver:
        assert r['settings']==protocol['solver_settings'],r['key']
        assert r['rows']==protocol['main_rows'],r['key']
        assert r['summary']['physical_residual_checks_in_solver']==0,r['key']
        assert r['summary']['rounding']=='randomized',r['key']
        assert abs(r['total_seconds']-r['setup_seconds']-r['summary']['total_seconds'])<1e-9,r['key']
        assert r['summary']['round_stats'].get('failures',0)==0,r['key']
    result['solver'].update(protocol_match=True,physical_residual_checks=0,
        randomized_rounding=True,accuracy_met=sum(r['accuracy_met'] for r in solver),
        sketch_stop_met=sum(r['summary']['status']=='sketch_tolerance_met' for r in solver),
        max_transformed_rel_residual=max(r['diagnostics']['transformed_rel_residual'] for r in solver),
        max_forward_error=max(r['diagnostics']['drazin_forward_error'] for r in solver))
    # Same Round stream gives the same basis prefix, independently of S.
    for case in {r['case'] for r in solver}:
        runs=[r for r in solver if r['case']==case]
        for step in range(min(len(r['history']) for r in runs)):
            assert len({r['history'][step]['basis_max_rank'] for r in runs})==1,(case,step)
            wn=[r['history'][step]['next_direction_norm'] for r in runs if 'next_direction_norm' in r['history'][step]]
            assert not wn or max(wn)-min(wn)<1e-14,(case,step,"different basis sequence")
    result['solver']['common_basis_prefix_check']=True
    for p in OUT.glob('space_*.json'):
        space=json.loads(p.read_text(encoding='utf-8'))
        space['basis_settings']=dict(maxit=24,round_eps=1e-8,window=2,seed=20261018,rounding='randomized')
        # Adds provenance for already computed observations; no values change.
        p.write_text(json.dumps(space,indent=2),encoding='utf-8')
        result[p.stem]=dict(retained_rank=space['retained_rank'],retained_condition=space['retained_condition'])
    (OUT/'integrity_checks.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
