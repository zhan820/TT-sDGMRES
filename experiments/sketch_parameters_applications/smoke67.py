"""Small CPU correctness checks only, never performance evidence."""
import json
from pathlib import Path
import torch
import tt_ops as tt
from problems import make_problem, dense_oracle_checks
from experiment67 import cases67, run_case67

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
out=Path(__file__).resolve().parent/'checks67_cpu'
out.mkdir(exist_ok=True)
case=dict(family='coupled',n=3,order=2,index=1,convection=1.,coupling=1.)
p=make_problem(case,with_full=True)
oracle=dense_oracle_checks(p)
for key in ('mpo_matrix_relative_error','drazin_reference_relative_error',
            'reference_transformed_relative_residual','reference_null_component_relative'):
    assert oracle[key]<1e-11,(key,oracle[key])
original=tt.to_dense
def forbidden(*args,**kwargs):
    raise AssertionError('TT-only input construction must not expand vectors.')
tt.to_dense=forbidden
try:
    make_problem(case,with_full=False)
finally:
    tt.to_dense=original
rows=[]
for exp in (6,7):
    for c in cases67(exp,smoke=True):
        rows.append(run_case67(c,out,'cpu'))
        if c['config'].get('record_true_each_step'):
            assert len(rows[-1]['true_history'])>=rows[-1]['iterations']-c['index']
summary=dict(purpose='CPU correctness checks only',formal=False,cases=len(rows),
             all_converged=all(r['converged'] for r in rows),oracle=oracle)
(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary))
