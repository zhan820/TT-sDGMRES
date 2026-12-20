"""Anchor reconstruction without online nullspace monitoring.

The online state is a low-rank latent TT Y. A rank-two MPO applies A exactly
in TT arithmetic; the displayed/output TT is round(A Y, absolute epsilon).
It is not used as the next latent state. The comparison recursively rounds
X + A (Y_new-Y_old). This is a mechanism test, not a DGMRES solve.

The left/right zero eigenvectors are constructed only in the test fixture
and used by offline audits. Neither online update accepts these objects.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
import csv
import importlib.util
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'tt_core_utilities', ROOT/'experiments/null_balance_rounding_20261114/prototype.py')
tt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tt)


def round_absolute(x, epsilon, cap):
    """Standard QR/SVD TT round with an absolute error budget and tail audit."""
    z = tt.mixed(x, 0)
    norm_input = float(np.linalg.norm(z[0]))
    per_bond = epsilon / np.sqrt(max(1, len(z)-1))
    discarded = 0.
    for j in range(len(z)-1):
        a, n, b = z[j].shape
        u, s, vh = np.linalg.svd(z[j].reshape(a*n, b), full_matrices=False)
        tails = np.concatenate((np.cumsum(s[::-1]**2)[::-1], [0.]))
        keep = next((r for r in range(1, len(s)+1) if tails[r] <= per_bond**2), len(s))
        keep = min(keep, cap)
        discarded += float(tails[keep])
        z[j] = u[:, :keep].reshape(a, n, keep)
        z[j+1] = np.einsum('ab,bic->aic', s[:keep, None]*vh[:keep], z[j+1])
    bound = float(np.sqrt(discarded))
    return z, dict(input_norm=norm_input, tail_bound=bound,
                   accepted=bool(bound <= epsilon*(1+1e-10)+1e-13))


def kron_sum_mpo(local_ops):
    """[L0,I], [[I,0],[Lj,I]], [I;Ld] for the Kronecker sum."""
    d, n = len(local_ops), local_ops[0].shape[0]
    eye = np.eye(n)
    if d == 1:
        return [local_ops[0][None, :, :, None]]
    first = np.zeros((1, n, n, 2))
    first[0, :, :, 0] = local_ops[0]
    first[0, :, :, 1] = eye
    cores = [first]
    for op in local_ops[1:-1]:
        w = np.zeros((2, n, n, 2))
        w[0, :, :, 0] = eye
        w[1, :, :, 0] = op
        w[1, :, :, 1] = eye
        cores.append(w)
    last = np.zeros((2, n, n, 1))
    last[0, :, :, 0] = eye
    last[1, :, :, 0] = local_ops[-1]
    return cores+[last]


def apply_mpo(mpo, y):
    """Exact core contraction: no truncation or zero-space information."""
    result = []
    for w, g in zip(mpo, y):
        out = np.einsum('aijb,cjd->acibd', w, g)
        result.append(out.reshape(w.shape[0]*g.shape[0], w.shape[1],
                                  w.shape[3]*g.shape[2]))
    return result


def anchored_output(mpo, latent, epsilon, cap):
    represented = apply_mpo(mpo, latent)
    x, info = round_absolute(represented, epsilon, cap)
    info.update(intermediate_rank=max(tt.ranks(represented)),
                intermediate_storage=tt.storage(represented), A_calls=1)
    return x, represented, info


def recursive_output(mpo, previous_x, latent, previous_latent, epsilon, cap):
    delta = tt.add(latent, tt.scale(previous_latent, -1.))
    image = apply_mpo(mpo, delta)
    represented = tt.add(previous_x, image)
    x, info = round_absolute(represented, epsilon, cap)
    info.update(intermediate_rank=max(tt.ranks(represented)),
                intermediate_storage=tt.storage(delta)+tt.storage(image)+tt.storage(represented),
                A_calls=1)
    return x, represented, info


def case(seed, n=4, d=5, steps=120):
    rng = np.random.default_rng(seed)
    mats = [np.eye(n)+.25*np.triu(rng.normal(size=(n,n)), 1) for _ in range(d)]
    invs = [np.linalg.inv(t) for t in mats]
    center = n**d//3
    radius = max(center, n**d-1-center)
    local = [t @ np.diag(np.arange(n)*n**(d-1-j)) @ ti
             for j, (t,ti) in enumerate(zip(mats,invs))]
    local[0] -= center*np.eye(n)
    local = [op/radius for op in local]
    mpo = kron_sum_mpo(local)
    idx = np.unravel_index(center, (n,)*d)
    q = tt.rankone([t[:,j] for t,j in zip(mats,idx)])
    qn = tt.norm(q)
    q = tt.scale(q, 1/qn)
    left = tt.scale(tt.rankone([ti.T[:,j] for ti,j in zip(invs,idx)]), qn)
    zero = tt.scale(tt.rankone([np.ones(n)]*d), 0.)
    direction = tt.random_tt(rng, n, d, 2)
    increments = [tt.add(tt.scale(direction, .025),
                         tt.scale(tt.random_tt(rng, n, d, 2), .001))
                  for _ in range(steps)]
    return dict(mpo=mpo, local_ops=local, q=q, left=left, zero=zero,
                increments=increments, center=center, scale=radius)


def arithmetic_checks():
    fixture = case(312, n=3, d=3, steps=1)
    rng = np.random.default_rng(21)
    x = tt.random_tt(rng, 3, 3, 2)
    matrix = np.zeros((27,27))
    for j, op in enumerate(fixture['local_ops']):
        term = np.ones((1,1))
        for i in range(3):
            term = np.kron(term, op if i==j else np.eye(3))
        matrix += term
    discrepancy = np.linalg.norm(tt.dense(apply_mpo(fixture['mpo'],x))-matrix@tt.dense(x))
    assert discrepancy < 1e-12
    y, info = round_absolute(x, .1, 3)
    actual = tt.norm(tt.add(y, tt.scale(x,-1.)))
    assert actual <= info['tail_bound']+1e-12 and info['accepted']
    q = fixture['q']
    assert tt.norm(apply_mpo(fixture['mpo'],q)) < 1e-12
    assert abs(tt.inner(fixture['left'],q)-1.) < 1e-12
    return dict(dense_check_dimension=27, mpo_action_error=float(discrepancy),
                absolute_round_check=True)


def main():
    checks = arithmetic_checks()
    out = ROOT/'output/experiments/anchored_rounding_20261114'
    out.mkdir(parents=True, exist_ok=True)
    steps, cap, epsilon, latent_epsilon = 120, 16, 1e-3, 1e-3
    rows, runs, latent_runs, fixture_audits = [], [], [], []
    # Unrecorded warmup for both update forms.
    warm = case(99, steps=1)
    trial, _ = round_absolute(warm['increments'][0], latent_epsilon, cap)
    anchored_output(warm['mpo'],trial,epsilon,cap)
    recursive_output(warm['mpo'],warm['zero'],trial,warm['zero'],epsilon,cap)
    for seed in (13,27,41):
        f = case(seed,steps=steps)
        mpo, left, zero = f['mpo'], f['left'], f['zero']
        left_norm = tt.norm(left)
        fixture_audits.append(dict(seed=seed,projector_norm=left_norm,
            right_null_defect=tt.norm(apply_mpo(mpo,f['q'])),
            biorthogonality_defect=abs(tt.inner(left,f['q'])-1.)))
        for repeat in range(1,4):
            # A shared latent trajectory; time its updates separately.
            y = tt.copy(zero)
            path = []
            latent_time = 0.
            latent_peak = 0
            for delta in f['increments']:
                tic = time.perf_counter()
                z = tt.add(y,delta)
                y, info = round_absolute(z,latent_epsilon,cap)
                latent_time += time.perf_counter()-tic
                if not info['accepted']:
                    raise RuntimeError('Latent budget infeasible; do not silently relax')
                latent_peak = max(latent_peak,max(tt.ranks(y)))
                path.append(y)
            latent_runs.append(dict(seed=seed,repeat=repeat,seconds=latent_time,max_rank=latent_peak))
            order = ('anchored','recursive') if repeat%2 else ('recursive','anchored')
            for arm in order:
                previous_x, previous_y = tt.copy(zero), tt.copy(zero)
                previous_coeff = 0.
                total, failures = 0., 0
                start = len(rows)
                for step,y in enumerate(path,1):
                    tic = time.perf_counter()
                    if arm=='anchored':
                        x,z,info = anchored_output(mpo,y,epsilon,cap)
                    else:
                        x,z,info = recursive_output(mpo,previous_x,y,previous_y,epsilon,cap)
                    elapsed = time.perf_counter()-tic
                    total += elapsed
                    # Offline common audit. No audit values enter the updates.
                    exact_image = apply_mpo(mpo,y)
                    actual = tt.norm(tt.add(x,tt.scale(z,-1.)))
                    represented_error = tt.norm(tt.add(x,tt.scale(exact_image,-1.)))
                    coeff = tt.inner(left,x)
                    source_coeff = tt.inner(left,exact_image)
                    good = bool(info['accepted'] and actual<=epsilon*(1+1e-8)+1e-12)
                    if arm=='anchored':
                        good = bool(good and abs(coeff)<=left_norm*epsilon+1e-11)
                    rows.append(dict(seed=seed,repeat=repeat,arm=arm,step=step,
                        seconds=elapsed,total_seconds=total,coefficient=coeff,
                        null_increment=coeff-previous_coeff,abs_null=abs(coeff),
                        exact_image_null=source_coeff,actual_round_error=actual,
                        represented_error=represented_error,absolute_budget=epsilon,
                        tail_bound=info['tail_bound'],accepted=good,
                        theoretical_anchor_null_bound=left_norm*epsilon,
                        output_rank=max(tt.ranks(x)),latent_rank=max(tt.ranks(y)),
                        intermediate_rank=info['intermediate_rank'],
                        output_storage=tt.storage(x),latent_storage=tt.storage(y),
                        temporary_storage_estimate=info['intermediate_storage'],
                        A_calls=info['A_calls']))
                    previous_x,previous_y,previous_coeff=x,y,coeff
                    if not good:
                        failures+=1
                        break
                selected=rows[start:]
                runs.append(dict(seed=seed,repeat=repeat,arm=arm,steps=len(selected),
                    failures=failures,seconds=total,latent_seconds=latent_time,
                    combined_seconds=total+latent_time,
                    max_null=max(r['abs_null'] for r in selected),final_null=abs(coeff),
                    max_round_error=max(r['actual_round_error'] for r in selected),
                    max_represented_error=max(r['represented_error'] for r in selected),
                    output_max_rank=max(r['output_rank'] for r in selected),
                    intermediate_max_rank=max(r['intermediate_rank'] for r in selected),
                    max_latent_storage=max(r['latent_storage'] for r in selected),
                    max_output_storage=max(r['output_storage'] for r in selected),
                    max_temporary_storage_estimate=max(r['temporary_storage_estimate'] for r in selected),
                    positive_null_changes=sum(r['null_increment']>1e-12 for r in selected),
                    negative_null_changes=sum(r['null_increment'] < -1e-12 for r in selected),
                    zero_null_changes=sum(abs(r['null_increment'])<=1e-12 for r in selected)))
    for name,data in [('raw.csv',rows),('runs.csv',runs),('latent_runs.csv',latent_runs)]:
        with (out/name).open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader();writer.writerows(data)
    aggregate=[]
    for seed in (13,27,41):
        entry=dict(seed=seed)
        for arm in ('anchored','recursive'):
            selected=[r for r in runs if r['seed']==seed and r['arm']==arm]
            entry[arm]=dict(median_seconds=float(np.median([r['seconds'] for r in selected])),
                median_combined_seconds=float(np.median([r['combined_seconds'] for r in selected])),
                max_null=max(r['max_null'] for r in selected),final_null=selected[0]['final_null'],
                output_max_rank=max(r['output_max_rank'] for r in selected),
                intermediate_max_rank=max(r['intermediate_max_rank'] for r in selected),
                positive_changes=selected[0]['positive_null_changes'],
                negative_changes=selected[0]['negative_null_changes'],
                max_represented_error=max(r['max_represented_error'] for r in selected))
        aggregate.append(entry)
    report=dict(n=4,d=5,N=1024,steps=steps,seeds=[13,27,41],repeats=3,
        is_dgmres=False,operator_index=1,spectrum=[-341/682,1.],
        operator_tt_rank=2,nonsymmetric=True,mixed_sign_spectrum=True,
        output_absolute_tolerance=epsilon,latent_absolute_tolerance=latent_epsilon,rank_cap=cap,
        online_null_monitor=False,exact_left_null_used_offline_only=True,
        initial_solution_zero=True,number_of_runs=len(runs),number_of_records=len(rows),
        all_runs_completed=all(r['steps']==steps and r['failures']==0 for r in runs),
        no_dense_main_experiment=True,arithmetic_checks=checks,fixture_audits=fixture_audits,
        time_scope='Output time includes MPO application/addition/TT round; latent updates separately timed; fixture creation and common offline audits excluded',
        benchmark_path_storage='Shared paths retained for reproducible comparison only; online method requires current latent TT, comparator also previous latent TT',
        rank_semantics='Exact MPO contraction multiplies latent TT ranks by two before round',
        aggregate=aggregate)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
