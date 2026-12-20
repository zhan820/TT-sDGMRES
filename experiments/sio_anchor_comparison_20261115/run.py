"""Run paired core-only SIO experiments without overwriting previous runs."""
import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path
from engine import ROOT, core, online_problem, solve
from problems import make_problem, operator_audit, audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tag', required=True)
    parser.add_argument('--case', nargs='+', default=['neumann', 'nonsymmetric_mixed'])
    parser.add_argument('--n', type=int, default=12)
    parser.add_argument('--d', type=int, default=6)
    parser.add_argument('--maxit', type=int, default=120)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seconds', type=float, default=180.)
    parser.add_argument('--rank-cap', type=int, default=128)
    parser.add_argument('--basis-mib', type=int, default=512)
    parser.add_argument('--rows', type=int, default=480)
    parser.add_argument('--orth-budget', type=int, default=4)
    parser.add_argument('--round-eps', type=float, default=1e-8)
    parser.add_argument('--tol', type=float, default=1e-8)
    parser.add_argument('--check-every', type=int, default=10)
    parser.add_argument('--audit-every', type=int, default=10)
    parser.add_argument('--seed', type=int, default=20261115)
    parser.add_argument('--problem-seed', type=int, default=102)
    parser.add_argument('--arms', nargs='+', default=['plain_sio', 'anchored_sio'])
    args = parser.parse_args()
    out = ROOT/'output/experiments/sio_anchor_comparison_20261115'/args.tag
    if (out/'protocol.json').exists():
        raise FileExistsError('Use a fresh tag to retain previous runs')
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(n=args.n, d=args.d, N=args.n**args.d, cases=args.case, arms=args.arms,
        maxit=args.maxit, repeats=args.repeats, seconds=args.seconds,
        rank_cap=args.rank_cap, basis_bytes=args.basis_mib*1024**2,
        rows=args.rows, orth_budget=args.orth_budget, round_eps=args.round_eps,
        tol=args.tol, check_every=args.check_every, audit_every=args.audit_every,
        seeds=[args.seed+37*i for i in range(args.repeats)], problem_seed=args.problem_seed,
        restart=None, initial_guess='zero', index=1, python=platform.python_version(),
        SIO_definition='existing sketch-and-select pinv, top-q coefficients; not fixed window',
        sketch='orthogonal TTStack r8; same outer S and independent auxiliary Theta in each pair',
        precision='CPU float64, one BLAS/Torch thread',
        rounding='All calls relative eps; KRP empirical validation, no deterministic fallback',
        baseline='Original one-stage output sum-round. Basis starts Ab, actual LS columns SA^2V.',
        anchored='Latent sum-round, exact A action, extra output round. Basis starts b, actual LS columns SA^3U.',
        theoretical_scope='Exact trial spaces agree; stored rounded bases differ. Relative tolerance does not certify a fixed absolute pollution band.',
        stopping='Both actual post-round sketched and actual transformed relative residual <= tol; no reference/null oracle',
        timing='Online includes sketch setup, basis, reconstruction and actual residual acceptance. All checkpoint diagnostics, oracle/output-error/Arnoldi audits, JSON history writes and physical/latent core snapshot copies excluded from online and included in wall. History clocks mark entry before its diagnostic; summary offline time includes all diagnostics. Final NPZ export excluded.',
        fairness='Same operator/RHS/initial guess/sketch pair/seeds/selection budget/relative round tolerances/rank and resource caps/stopping. Extra anchored round and action counted.',
        resource_limit_type='Soft checkpoints; individual contractions may overrun seconds',
        online_null_monitor=False, global_dense_allocations=False)
    deps = [ROOT/'experiments'/folder/file for folder,file in [
        ('tt_m7_comparison_20261114','engine.py'),
        ('sketch_comparison_20261018','problem_solver.py'),
        ('sketch_comparison_20261018','sketches.py'),
        ('sketch_scaling_20261018','bounded_sketches.py'),
        ('ttstack_paper_sync_20261018','fused_sketch.py'),
        ('sketch_select_orth_20261019','orthogonalization.py'),
        ('rounding_comparison_20261016','random_round.py')]]
    deps += [(Path(__file__).resolve().parents[1] / 'pytorch_version')/name
             for name in ('tt_core.py','runtime_setup.py')]
    sources = list(Path(__file__).parent.glob('*.py'))+deps
    cfg['source_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    snapshot = out/'executed_sources'
    snapshot.mkdir()
    for p in sources:
        shutil.copy2(p, snapshot/(p.parent.name+'__'+p.name))
    (out/'protocol.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    if args.n**args.d > 10000:
        def forbidden(*a, **k):
            raise AssertionError('Full tensor reconstruction forbidden in this experiment')
        core.TTN.dense = forbidden
    summaries = []
    for case in args.case:
        p = make_problem(case, args.n, args.d, args.problem_seed)
        case_out = out/case
        case_out.mkdir()
        (case_out/'operator_audit.json').write_text(
            json.dumps(operator_audit(p), indent=2), encoding='utf-8')
        for repeat in range(1,args.repeats+1):
            arms = args.arms if repeat%2 else list(reversed(args.arms))
            for arm in arms:
                print('START', args.tag, case, repeat, arm, flush=True)
                result = solve(online_problem(p), cfg, arm, repeat,
                    case_out/f'{arm}_r{repeat}', audit_fn=lambda x,p=p:audit(p,x))
                result['case'] = case
                summaries.append(result)
                print('END', case, repeat, arm, result['status'],
                    'iterations', result['attempted_iterations'],
                    'seconds', round(result['online_seconds'],3),
                    'metrics', result['last_metrics'],
                    'failure', result['failure']['error'] if result['failure'] else None, flush=True)
                (out/'all_summaries.json').write_text(json.dumps(summaries, indent=2), encoding='utf-8')
    print('DONE', out, flush=True)


if __name__ == '__main__':
    main()
