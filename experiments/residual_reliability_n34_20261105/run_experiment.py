"""Independent residual-reliability study for index-one KR TT-sDGMRES.

No global matrix or vector is assembled during production runs.  The two
source_*.py files are unchanged snapshots of the existing MATLAB source port.
The sketch convergence threshold and TT relative rounding tolerance are both
1e-5; these are distinct parameters, not interchangeable error guarantees.
"""
from __future__ import annotations

import os
import sys
if sys.platform == 'win32':
    os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')
import argparse
import csv
import gc
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import scipy.linalg as la
import torch
import source_tt as tt
from source_algorithms import STTA, Sample
from fused_sketch import apply_operator_chain

torch.set_num_threads(1)
DTYPE = torch.float64
PRESET = dict(n=34, dimensions=[3, 5, 7, 9], seeds=[3, 7, 11, 19, 29],
              representative_seed=3, maxit=200, rows=400, target=1e-5,
              round_eps=1e-5, diagnostic_eps=1e-11, check_every=5,
              diffusion=0.05, convection=0.1, problem_seed=2026,
              stta_rank=50, stta_oversampling=20, rank_cap=None,
              incomplete_orthogonalization=1, preconditioner='none',
              restart=False, whitening=False, max_seconds=7200,
              max_workspace_bytes=4500*1024**2)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def rank(x):
    return max(x.ranks, default=1)


def rounded(x, eps, cfg):
    # Conservative temporary-allocation estimate. This is a resource guard,
    # never a hidden numerical rank cap or a replacement for error tolerance.
    left = 1
    panels = []
    for g in x.cores:
        rows = left*g.shape[1]
        right = g.shape[2]
        panels.append(rows*right)
        left = min(rows, right)
    # Left QR removes redundant formal block ranks before large interior SVDs.
    # Account for input, copy and local LAPACK work using those reduced sizes.
    estimated = 8*(3*sum(g.numel() for g in x.cores)+12*max(panels))
    if estimated > cfg['max_workspace_bytes']:
        raise MemoryError(f'TT-round workspace estimate {estimated} bytes exceeds budget; rank={rank(x)}')
    return tt.round_tt(x, eps)


def product(factors):
    return tt.TTN([torch.as_tensor(v, dtype=DTYPE).reshape(1, -1, 1) for v in factors])


def action(mpo, x):
    return tt.TTN([torch.einsum('aijb,cjd->acibd', h, g).reshape(
        h.shape[0]*g.shape[0], h.shape[1], h.shape[3]*g.shape[2])
        for h, g in zip(mpo, x.cores)])


def make_problem(n, d, cfg):
    """A = nu sum L_mu + beta sum(C_mu D_mu+1 + D_mu C_mu+1).

    C is skew, D real diagonal and the factors act on distinct modes.
    Thus convection is skew, diffusion is positive on constants-perp,
    A1=A^T1=0, ker(A)=span(1), ind(A)=1, and ||A||_2 <= 1 after scaling.
    Only the n-by-n local matrices are dense.
    """
    eye = torch.eye(n, dtype=DTYPE)
    shift = eye.roll(-1, dims=1)
    lap = n*n*(2*eye-shift-shift.T)
    derivative = .5*n*(shift-shift.T)
    profile = torch.diag(torch.sin(2*torch.pi*torch.arange(n, dtype=DTYPE)/n))
    nu, beta = cfg['diffusion'], cfg['convection']
    scale = 4*nu*d*n*n + 2*beta*(d-1)*n
    mpo = []
    for k in range(d):
        h = torch.zeros((4, n, n, 4), dtype=DTYPE)
        h[0, :, :, 0] = eye
        h[3, :, :, 3] = eye
        h[0, :, :, 3] = nu*lap/scale
        h[0, :, :, 1] = beta*derivative/scale
        h[0, :, :, 2] = beta*profile/scale
        h[1, :, :, 3] = profile
        h[2, :, :, 3] = derivative
        if k == 0:
            h = h[:1]
        if k == d-1:
            h = h[:, :, :, -1:]
        mpo.append(h.contiguous())
    q = product([np.ones(n)/math.sqrt(n)]*d)
    rng = np.random.default_rng(cfg['problem_seed'])
    xstar = None
    for term in range(3):
        factors = []
        for k in range(d):
            grid = np.arange(n)+.5
            freqs = np.arange(n)
            modes = np.cos(np.pi*grid[:, None]*freqs[None, :]/n)
            modes[:, 0] /= math.sqrt(n)
            modes[:, 1:] *= math.sqrt(2/n)
            coeff = rng.normal(size=n)/np.sqrt(1+freqs)
            if k == term % d:
                coeff[0] = 0
            f = modes @ coeff
            if k == term % d:
                f -= f.mean()
            factors.append(f/np.linalg.norm(f))
        term_tt = tt.scale_left(product(factors), float(rng.normal()))
        xstar = term_tt if xstar is None else tt.add_tt(xstar, term_tt)
    xstar = rounded(xstar, 1e-14, cfg)
    xstar = tt.scale_left(xstar, 1/tt.norm_tt(xstar))
    b = rounded(tt.add_tt(action(mpo, xstar), tt.scale_left(q, .1)), 1e-14, cfg)
    g = rounded(action(mpo, b), 1e-14, cfg)
    return dict(mpo=mpo, q=q, b=b, g=g, xstar=xstar,
                g_norm=tt.norm_tt(g), scale=scale, shape=(n,)*d)


class RowKR:
    """One fixed Gaussian row-wise KR map; contractions in bounded row chunks."""
    def __init__(self, shape, rows, seed):
        gen = torch.Generator().manual_seed(1000+int(seed))
        self.rows = rows
        self.shape = tuple(shape)
        self.blocks = rows
        self.scale = 1.
        self.max_workspace_bytes = 64*1024**2
        self.metadata = {}
        self.factors = [torch.randn((rows, n), generator=gen, dtype=DTYPE)
                        / rows**(.5/len(shape)) for n in shape]
        # Rank-one TTStack is precisely a row-wise KR map.  These are views
        # of the same fixed Gaussian factors, not a new stochastic sampler.
        self.cores = [s[:,None,:,None] for s in self.factors]

    def apply(self, x):
        answer = []
        for start in range(0, self.rows, 16):
            end = min(self.rows, start+16)
            env = torch.ones((end-start, 1), dtype=DTYPE)
            for s, g in zip(self.factors, x.cores):
                local = torch.einsum('mn,anb->mab', s[start:end], g)
                env = torch.bmm(env[:, None, :], local)[:, 0, :]
            answer.append(env[:, 0])
        return torch.cat(answer).numpy()

    def apply_power(self, mpo, x, exponent):
        return apply_operator_chain(self, mpo, x, exponent).numpy()


class BoundedSTTA(STTA):
    """Exact fixed-map samples with bounded RAM and sequential disk recovery."""
    def __init__(self, shape, rank_, seed, directory):
        super().__init__(shape, rank_, torch.Generator().manual_seed(200000+seed))
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ram_bytes = 0
        self.disk_bytes = 0

    def capture(self, x):
        sample = self.contract(x)
        size = 8*sum(a.numel() for a in sample.omega+sample.psi)
        if self.ram_bytes+size <= 32*1024**2:
            self.samples.append(sample)
            self.ram_bytes += size
        else:
            path = self.directory/f'sample_{len(self.samples):04d}.pt'
            torch.save(dict(omega=sample.omega,psi=sample.psi),path)
            self.disk_bytes += path.stat().st_size
            self.samples.append(path)

    def recover(self, weights):
        total = None
        for weight, entry in zip(weights, self.samples):
            if isinstance(entry, Path):
                payload = torch.load(entry,map_location='cpu',weights_only=True)
                sample = Sample(payload['omega'],payload['psi'])
            else:
                sample = entry
            if total is None:
                total = Sample([float(weight)*a for a in sample.omega],
                               [float(weight)*a for a in sample.psi])
            else:
                for k in range(len(total.omega)):
                    total.omega[k] = total.omega[k]+float(weight)*sample.omega[k]
                for k in range(len(total.psi)):
                    total.psi[k] = total.psi[k]+float(weight)*sample.psi[k]
        return tt.stta_recover([total],[1.],self.y_ranks,self.z_ranks,self.shape)

    def close(self):
        for entry in self.samples:
            if isinstance(entry,Path):
                entry.unlink(missing_ok=True)
        self.samples=[]
        self.directory.rmdir()


def least_squares(matrix, rhs):
    # Pivoted QR/SVD handles the ill conditioning caused by ell=1 without
    # arbitrarily discarding dependent columns in the recorded trajectory.
    weights, _, numerical_rank, sigma = la.lstsq(matrix, rhs,
        cond=np.finfo(float).eps*max(matrix.shape), lapack_driver='gelsd', check_finite=False)
    cond = float(sigma[0]/sigma[-1]) if sigma[-1] > 0 else None
    return weights, int(numerical_rank), cond


def actual_check(problem, x, sketch, rhs_norm, cfg):
    """Evaluate the SAME recovered iterate in the true and sketched norms.

    The two diagnostic A applications are rounded at 1e-11, independently of
    the 1e-5 solver setting.  ||A||<=1 gives a conservative absolute perturbation
    budget, reported relative to ||Ab||, for these diagnostic roundings.
    """
    started = time.perf_counter()
    x = tt.add_tt(x, tt.scale_left(problem['q'], -tt.inner_tt(problem['q'], x)))
    raw_ax = action(problem['mpo'], x)
    ax_norm = tt.norm_tt(raw_ax)
    ax = rounded(raw_ax, cfg['diagnostic_eps'], cfg)
    del raw_ax
    raw_aax = action(problem['mpo'], ax)
    aax_norm = tt.norm_tt(raw_aax)
    aax = rounded(raw_aax, cfg['diagnostic_eps'], cfg)
    del raw_aax
    qk = tt.add_tt(problem['g'], tt.scale_left(aax, -1))
    # Stable QR TT norm avoids subtracting nearly equal squared norms.
    true_rho = tt.norm_tt(qk)/problem['g_norm']
    sketch_rho = float(la.norm(sketch.apply(qk)))/rhs_norm
    error_bound = cfg['diagnostic_eps']*(ax_norm+aax_norm)/problem['g_norm']
    return dict(rho_true=true_rho, rho_sketch_recovered=sketch_rho,
                diagnostic_rounding_bound=error_bound, solution_rank=rank(x),
                diagnostic_seconds=time.perf_counter()-started)


def solve_group(cfg, out, label):
    """Share only the deterministic Arnoldi trajectory across paired seeds.

    KR maps and STTA maps are independent for each seed.  Neither enters the
    ell=1 true-TT inner product or basis rounding, so shared trajectory is
    mathematically identical to independent runs until each seed stops.
    """
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'config.json', dict(cfg, label=label))
    begun = time.perf_counter()
    p = make_problem(cfg['n'], cfg['d'], cfg)
    states = []
    for seed in cfg['seeds']:
        sketch = RowKR(p['shape'], cfg['rows'], seed)
        rhs = sketch.apply(p['g'])
        stream = BoundedSTTA(p['shape'], cfg['stta_rank'], seed,out/f'samples_seed_{seed}')
        states.append(dict(seed=seed, sketch=sketch, rhs=rhs, rhs_norm=float(la.norm(rhs)),
            stream=stream, columns=[], history=[dict(iteration=0, rho_alg=1., rho_true=1.,
                rho_sketch_recovered=1., basis_rank=rank(p['g']), solution_rank=1,
                diagnostic_seconds=0., diagnostic_rounding_bound=0.)],
            first_crossing=None, last_checked=0, status='running', diagnostics=0.,
            recovery_seconds=0., active=True))
    v = tt.scale_left(p['g'], 1/p['g_norm'])
    last_iteration = 0
    status = 'running'

    def checkpoint():
        summaries = []
        for s in states:
            serial = {key: s[key] for key in ('seed', 'history', 'first_crossing', 'status',
                                               'diagnostics', 'recovery_seconds')}
            serial.update(label=label, d=cfg['d'], n=cfg['n'], rows=cfg['rows'],
                          round_eps=cfg['round_eps'], target=cfg['target'])
            write_json(out/f'seed_{s["seed"]}.json', serial)
            summaries.append({k: serial[k] for k in serial if k != 'history'})
        write_json(out/'status.json', dict(label=label, iteration=last_iteration,
            status=status, pid=os.getpid(), elapsed_seconds=time.perf_counter()-begun, seeds=summaries))

    checkpoint()
    try:
        for k in range(1, cfg['maxit']+1):
            if time.perf_counter()-begun > cfg['max_seconds']:
                status = 'time_limit'
                break
            if (out/'STOP').exists():
                status = 'stopped_by_file'
                break
            active = [s for s in states if s['active']]
            if not active:
                status = 'all_true_target_met'
                break
            raw = action(p['mpo'], v)
            h = tt.inner_tt(v, raw)
            remainder = rounded(tt.add_tt(raw, tt.scale_left(v, -h)), cfg['round_eps'], cfg)
            del raw
            hn = tt.norm_tt(remainder)
            for s in active:
                t0 = time.perf_counter()
                s['stream'].capture(v)
                s['recovery_seconds'] += time.perf_counter()-t0
                # Exact separate-core contraction: S*A^2*v, without forming
                # A^2, A^2*v, or imposing a second matvec truncation.
                s['columns'].append(s['sketch'].apply_power(p['mpo'],v,2))
                matrix = np.column_stack(s['columns'])
                weights, ls_rank, condition = least_squares(matrix, s['rhs'])
                rho = float(la.norm(matrix@weights-s['rhs']))/s['rhs_norm']
                row = dict(iteration=k, rho_alg=rho, basis_rank=rank(v), next_basis_rank=rank(remainder),
                           ls_rank=ls_rank, condition=condition, elapsed_seconds=time.perf_counter()-begun)
                first = s['first_crossing'] is None and rho <= cfg['target']
                check = k % cfg['check_every'] == 0 or first or k == cfg['maxit'] or hn < 1e-14
                if check:
                    t0 = time.perf_counter()
                    x = rounded(s['stream'].recover(weights), cfg['round_eps'], cfg)
                    s['recovery_seconds'] += time.perf_counter()-t0
                    metrics = actual_check(p, x, s['sketch'], s['rhs_norm'], cfg)
                    row.update(metrics)
                    row['embedding_ratio'] = metrics['rho_sketch_recovered']/max(metrics['rho_true'], np.finfo(float).tiny)
                    row['recovery_ratio'] = metrics['rho_sketch_recovered']/max(rho, np.finfo(float).tiny)
                    row['false_stop'] = bool(rho <= cfg['target'] and metrics['rho_true'] > cfg['target'])
                    s['diagnostics'] += metrics['diagnostic_seconds']
                    s['last_checked'] = k
                    if first:
                        s['first_crossing'] = dict(row)
                    if metrics['rho_true']+metrics['diagnostic_rounding_bound'] <= cfg['target']:
                        s['status'] = 'true_target_met'
                        s['active'] = False
                    del x
                s['history'].append(row)
            last_iteration = k
            if k % 5 == 0 or any(s['first_crossing'] and s['first_crossing']['iteration'] == k for s in active):
                checkpoint()
                latest = [{key:s['history'][-1].get(key) for key in ('rho_alg','rho_true','rho_sketch_recovered')}
                          | dict(seed=s['seed'],status=s['status']) for s in states]
                print(json.dumps(dict(label=label, iteration=k, rank=rank(remainder),
                    seconds=round(time.perf_counter()-begun,2), results=latest)), flush=True)
            if hn < 1e-14:
                status = 'arnoldi_breakdown'
                break
            v = tt.scale_left(remainder, 1/hn)
            del remainder
    except Exception as error:
        status = 'resource_limit' if isinstance(error, MemoryError) else 'failed'
        (out/'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        print(traceback.format_exc(), flush=True)
    if status == 'running':
        status = 'iteration_limit'
    if all(not s['active'] for s in states):
        status = 'all_true_target_met'
    for s in states:
        if s['active']:
            s['status'] = status
    checkpoint()
    for s in states:
        s['stream'].close()
    return dict(label=label, status=status, iteration=last_iteration,
                elapsed_seconds=time.perf_counter()-begun)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results')
    parser.add_argument('--dimensions', nargs='+', type=int)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--n', type=int, default=34)
    parser.add_argument('--maxit', type=int, default=200)
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    configurations = []
    for d in args.dimensions or PRESET['dimensions']:
        c = dict(PRESET, n=args.n, d=d, maxit=args.maxit, seeds=args.seeds or PRESET['seeds'])
        configurations.append((f'main_d{d}', c))
    if args.controls:
        for label, updates in [('control_rows800', dict(rows=800)),
                                ('control_round1e7', dict(round_eps=1e-7))]:
            configurations.append((label,dict(PRESET, d=5, n=args.n, maxit=args.maxit,
                                              seeds=args.seeds or PRESET['seeds'], **updates)))
    write_json(args.output/'design.json', dict(preset=PRESET, configurations=configurations,
        residuals=dict(rho_alg='norm(W*y-S*g)/norm(S*g)',
                       rho_sketch_recovered='norm(S*(g-A*A*xhat))/norm(S*g)',
                       rho_true='norm(g-A*A*xhat)/norm(g)'),
        common_basis='ell=1 true TT inner products and deterministic TT rounding; no sketch feeds the Arnoldi basis'))
    completed = []
    for label, cfg in configurations:
        print(json.dumps(dict(event='start',label=label,cfg=cfg)),flush=True)
        completed.append(solve_group(cfg,args.output/label,label))
        write_json(args.output/'progress.json',dict(completed=completed,total=len(configurations)))
        gc.collect()


if __name__ == '__main__':
    main()
