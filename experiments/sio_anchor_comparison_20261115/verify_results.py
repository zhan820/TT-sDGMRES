"""Independent consistency checks on completed experiment files."""
import hashlib
import json
import statistics
from pathlib import Path

root=Path(__file__).resolve().parents[2]
run=root/'output/experiments/sio_anchor_comparison_20261115/formal_12p6'
protocol=json.loads((run/'protocol.json').read_text(encoding='utf-8'))
results=json.loads((run/'all_summaries.json').read_text(encoding='utf-8'))
assert len(results)==12
assert protocol['N']==12**6
assert protocol['repeats']==3
checks=0
for result in results:
    directory=run/result['case']/f"{result['arm']}_r{result['repeat']}"
    rows=[json.loads(line) for line in (directory/'history.jsonl').read_text(encoding='utf-8').splitlines()]
    assert rows[0]['iteration']==0
    assert all(a['elapsed_online_seconds']<=b['elapsed_online_seconds'] for a,b in zip(rows,rows[1:]))
    for row in rows:
        a=row['online_true_transformed_residual']; b=row['true_transformed_residual']
        assert abs(a-b)<=1e-12*max(abs(a),abs(b),1.)
        assert row['tt_rounds']==row['basis_rounds']+row['sum_rounds']+row['output_rounds']
    if result['status']=='converged_transformed_residual':
        assert rows[-1]['online_true_transformed_residual']<=protocol['tol']
        assert rows[-1]['actual_sketched_relative_residual']<=protocol['tol']
    else:
        assert result['failure'] is not None or result['status'] in ('time_limit','iteration_limit','basis_breakdown','basis_storage_limit')
    assert result['tt_rounds']==sum(result[key] for key in ('basis_rounds','sum_rounds','output_rounds'))
    assert abs(result['total_wall_seconds']-result['online_seconds']-result['offline_audit_seconds'])<.01
    assert result['last_completed_iteration']==rows[-1]['iteration']
    assert result['m7_calls']==result['function_krylov_dimension']==0
    assert result['online_null_monitor'] is False
    assert result['global_dense_allocations'] is False
    assert (directory/'candidate_tt_cores.npz').stat().st_size>0
    checks+=1

for path,expected in protocol['source_sha256'].items():
    p=Path(path)
    if p.name=='analyze.py':
        continue  # Figure processing may be revised after the solver is frozen.
    assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, str(p)

groups=[]
for case in protocol['cases']:
    for arm in protocol['arms']:
        batch=[r for r in results if r['case']==case and r['arm']==arm]
        med=lambda key:statistics.median(r[key] for r in batch)
        metric=lambda key:statistics.median(r['last_metrics'][key] for r in batch)
        groups.append(dict(case=case,arm=arm,count=len(batch),
            residual_converged=sum(r['status']=='converged_transformed_residual' for r in batch),
            median_termination_seconds=med('online_seconds'),
            median_last_drazin_error=metric('drazin_relative_error'),
            median_last_null_error=metric('null_relative_error'),
            median_last_transformed_residual=metric('true_transformed_residual'),
            max_stored_tt_rank=max(r['max_tt_rank'] for r in batch),
            max_intermediate_rank=max(r['max_intermediate_rank'] for r in batch)))
answer=dict(verified_runs=checks,passed=True,groups=groups,
    note='Termination medians include failures; only converged states are successful solve times. Source hashes verified except independently versioned figure analysis.')
(run/'verification.json').write_text(json.dumps(answer,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(answer,ensure_ascii=False,indent=2))
