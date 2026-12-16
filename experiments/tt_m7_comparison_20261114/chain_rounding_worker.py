"""Worker for the five-dimensional TT rounding study, embedded in the notebook."""
import base64
import gc
import hashlib
import json
from pathlib import Path
import sys
import zlib

from chain_runner import build, precheck, tensor, run_full, tt, torch
from chain_rounders import make_factory
import engine


def audit_combination(problem, basis, y, x):
    """Audit a fixed y on the original grid, entirely outside solve time."""
    dense = tt.to_dense
    b = dense(problem['b'].cores)
    op = problem['A_operator']
    norm = torch.linalg.vector_norm
    before = torch.zeros_like(b)
    assert len(basis) == len(y)
    for v, a in zip(basis, y):
        before.add_(dense(v.cores), alpha=float(a))
    after = dense(x.cores)
    den = norm(op @ b)
    residual = op @ (b - op @ before)
    change = op @ (op @ (after - before))
    return dict(before_round=float(norm(residual) / den),
                round_impact=float(norm(change) / den),
                recomputed_after=float(norm(residual - change) / den))


@torch.inference_mode()
def execute(case, method, device, cfg):
    if device == 'cuda':
        label = torch.cuda.get_device_name()
        assert label == sys.argv[3]
    else:
        label = 'CPU check'
        assert cfg['n'] <= 6 and cfg['maxit'] <= 20
    full = method == 'sdgmres'
    eps = cfg['eps_by_case'][case]
    opts = dict(cfg, round_eps=eps, solution_eps=eps)
    if not full:
        engine.rounder = make_factory(method, engine.core, engine.common.KRPRounder)
    def run(p, spec, small):
        if full:
            return run_full(p, spec, tiny=small)
        p['round_audit'] = audit_combination
        return tensor(p, spec)
    # Warm both the required solver kernels and the independent checking path.
    warm = build(case, 4, 3, device)
    precheck(warm)
    w = run(warm, dict(opts,n=4,d=3,N=64,maxit=5), True)
    assert w['steps'] == 5 and abs(w['dense_check']-w['residual']) < 5e-10
    if not full:
        Path('tt_history').rename('warm_history')
    del warm, w
    gc.collect()
    if device=='cuda':
        torch.cuda.empty_cache()
    p = build(case, cfg['n'], cfg['d'], device)
    audit = precheck(p)
    assert p['metadata']['N']==cfg['N']
    r = run(p, opts, device=='cpu')
    r.update(case=case, method=method, problem=p['metadata'], precheck=audit,
             device_name=label, dtype=str(p['b'].dtype), config=cfg,
             torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
             basis_eps=None if full else eps, solution_eps=None if full else eps)
    if not full:
        checked = [json.loads(s) for s in Path('tt_history/history.jsonl').read_text().splitlines()]
        assert len(checked) == len(r['trace'])
        for h, row in zip(checked, r['trace']):
            assert h['iteration']==row['step']
            if row['step']:
                for key in ('before_round','round_impact','recomputed_after','max_arnoldi_relative_defect'):
                    row[key] = h[key]
                assert abs(row['recomputed_after']-row['residual']) < 5e-10
            else:
                row.update(before_round=1., round_impact=0.)
        r['selection'] = dict(q=4, indices=r['stats'].pop('selected_indices'))
        r['sketch'] = dict(rows=cfg['rows'], block_rank=8, seeds=[20261145,20261173])
    else:
        for row in r['trace']:
            row.update(before_round=row['residual'], round_impact=0.)
    payload = json.dumps(r, allow_nan=False, separators=(',',':')).encode()
    print('ROUND5_RESULT', case, method, hashlib.sha256(payload).hexdigest(),
          base64.b64encode(zlib.compress(payload,9)).decode(), flush=True)


if __name__ == '__main__':
    config = json.loads(Path('config.json').read_text())
    execute(sys.argv[1],sys.argv[2],config['device'],config)
