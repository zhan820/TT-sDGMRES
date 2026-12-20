"""Validate the actual n=34 setup using TT contractions only."""
import json
from pathlib import Path
from run_experiment import PRESET, make_problem, action, actual_check, RowKR, tt
import numpy as np


def main():
    checks=[]
    assert PRESET['n']==34
    assert PRESET['target']==PRESET['round_eps']==1e-5
    assert PRESET['rank_cap'] is None and PRESET['preconditioner']=='none'
    for d in (3,9):
        cfg=dict(PRESET,d=d)
        p=make_problem(34,d,cfg)
        right_null=tt.norm_tt(action(p['mpo'],p['q']))
        left_null=tt.norm_tt(action([g.transpose(1,2) for g in p['mpo']],p['q']))
        solution_null=abs(tt.inner_tt(p['q'],p['xstar']))
        rhs_null=tt.inner_tt(p['q'],p['b'])
        sketch=RowKR(p['shape'],cfg['rows'],3)
        explicit_tt_second=action(p['mpo'],action(p['mpo'],p['xstar']))
        independent=sketch.apply(explicit_tt_second)
        fused=sketch.apply_power(p['mpo'],p['xstar'],2)
        fused_error=np.linalg.norm(fused-independent)/np.linalg.norm(independent)
        metrics=actual_check(p,p['xstar'],sketch,np.linalg.norm(sketch.apply(p['g'])),cfg)
        assert max(right_null,left_null,solution_null)<1e-12
        assert abs(rhs_null-.1)<1e-12
        assert fused_error<1e-12
        assert metrics['rho_true']<1e-8
        checks.append(dict(n=34,d=d,global_dimension=34**d,
            right_null_norm=right_null,left_null_norm=left_null,
            reference_null_component=solution_null,rhs_null_component=rhs_null,
            fused_relative_error=float(fused_error),reference_true_residual=metrics['rho_true'],
            diagnostic_rounding_bound=metrics['diagnostic_rounding_bound'],dense_global_objects=False))
    report=dict(passed=True,checks=checks)
    Path(__file__).with_name('validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
