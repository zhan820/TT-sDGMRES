"""Run one isolated accuracy experiment, preserving original comparison files."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL', PYTHONIOENCODING='utf-8')
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TT_THREADS'):
    os.environ[name] = '1'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    from .run import clean, write
    from experiments.neumann_large_pc_20261029.tt_problem import build
    config = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    variant = config.get('solver_variant', 'v1')
    if variant == 'v2':
        from .accuracy_solver_v2 import solve_accuracy
    elif variant == 'chebyshev':
        from .accuracy_chebyshev import solve_accuracy
    elif variant == 'restarted':
        from .accuracy_restarted import solve_accuracy
    elif variant == 'ls_scan':
        from .accuracy_ls_scan import solve_accuracy
    elif variant == 'preconditioned':
        from .accuracy_preconditioned import solve_accuracy
    elif variant == 'v1':
        from .accuracy_solver import solve_accuracy
    else:
        raise ValueError('Unknown accuracy experiment variant')
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'config.json', config)
    config['_stta_spill_dir'] = str(out / 'stta_cache')
    started = time.perf_counter()
    problem = build(config['n'], config['d'], seed=config['problem_seed'], config=config)
    assembly = time.perf_counter() - started
    with (out / 'history.jsonl').open('w', encoding='utf-8', buffering=1) as stream:
        def hook(row):
            stream.write(json.dumps(clean(row), allow_nan=False) + '\n')
            j = row['iteration']
            if j % 10 == 0 or row.get('actual_error_evaluated'):
                print(f"step={j} t={row['algorithm_seconds']:.2f}s "
                      f"model={row.get('model_relative_residual')} "
                      f"rho={row.get('transformed_relative_residual')} "
                      f"rank={row.get('basis_rank')} ls_rank={row.get('ls_rank')}", flush=True)
        result = solve_accuracy(problem, config, hook)
    result.pop('solution', None)
    result['problem'] = problem['metadata']
    result['summary']['common_problem_setup_seconds'] = assembly
    write(out / 'result.json', result)
    print(json.dumps(clean(result['summary']), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
