"""Reproduce Jordan failures with observation hooks; no algorithm changes.

Small diagnostic vectors are expanded ONLY after solve/failure to measure
conditioning. None of these observations alter rounding or stopping.
"""
import json
import math
import time
from pathlib import Path
from unittest.mock import patch
import run_comparison as bench

np, torch, solver = bench.np, bench.torch, bench.solver


def dense(x):
    value = x.cores[0][0]
    for g in x.cores[1:]:
        value = torch.tensordot(value, g, dims=([-1], [0]))
    return value[..., 0].reshape(-1).numpy()


def failure_frame(exc):
    tb = exc.__traceback__
    while tb.tb_next is not None:
        tb = tb.tb_next
    loc = tb.tb_frame.f_locals
    if not {"cap", "q", "zs", "val_sample", "val_factors", "tensors"}.issubset(loc):
        return dict(location=tb.tb_frame.f_code.co_name)
    q = loc["q"].numpy()
    result = dict(core_zero_based=loc["k"], cap=loc["cap"], natural_cap=loc["natural_cap"],
                  user_max_rank=loc["self"].max_rank, rows=loc["rows"], q_shape=list(q.shape),
                  estimate=loc["estimate"], threshold=loc["threshold"], norm_estimate=loc["nrm_est"],
                  q_orthogonality=float(np.linalg.norm(q.T @ q - np.eye(q.shape[1]))))
    if loc["k"] == loc["d"] - 2:
        # Last remaining physical mode makes the exact local matrix small.
        pieces = [(z.numpy(), x.cores[-1].numpy().reshape(x.cores[-1].shape[0], -1))
                  for z, x in zip(loc["zs"], loc["tensors"])]
        local = sum(z @ g for z, g in pieces)
        lp = np.longdouble
        local_hi = sum(z.astype(lp) @ g.astype(lp) for z, g in pieces)
        qq = q.astype(lp)
        f = loc["val_factors"][loc["k"] + 1].numpy()
        expected_hi = local_hi @ f.astype(lp)
        observed = loc["val_sample"].numpy().astype(lp)
        rhi = expected_hi - qq @ (qq.T @ expected_hi)
        rhi -= qq @ (qq.T @ rhi)
        result.update(local_norm=float(np.linalg.norm(local)),
                      local_summand_norms=[float(np.linalg.norm(z @ g)) for z, g in pieces],
                      local_matrix64_vs_longdouble=float(np.sqrt(np.sum((local.astype(lp) - local_hi)**2))),
                      validation_reassociation_difference=float(np.sqrt(np.sum((observed - expected_hi)**2))) / math.sqrt(f.shape[1]),
                      projected_reassociated_local_sample=float(np.sqrt(np.sum(rhi**2))) / math.sqrt(f.shape[1]),
                      arithmetic_note="Windows longdouble may equal float64: this is a reassociation check, not a higher-precision reference",
                      longdouble_mantissa=int(np.finfo(lp).nmant))
    return result


def run(seeds, mode):
    p = solver.setup_problem(10, 4, 109, "jordan_neumann")
    sketch = bench.make_bounded_sketch("otts_r8", p["shape"], 384, seeds[0])
    orth = bench.Orthogonalizer(solver, mode)
    old_make, old_ls = solver._make_rounder, solver.scipy.linalg.lstsq
    data = dict(sketch_seed=seeds[0], round_seed=seeds[1], mode=mode,
                ls_history=[], reconstruction=[])
    saved = {}

    def observed_ls(matrix, rhs, *args, **kwargs):
        answer = old_ls(matrix, rhs, *args, **kwargs)
        y, _, rank, singular = answer
        saved.update(matrix=matrix.copy(), rhs=rhs.copy(), y=y.copy())
        data["ls_history"].append(dict(k=matrix.shape[1], rank=int(rank),
                                       coefficient_norm=float(np.linalg.norm(y)),
                                       sketch_residual=float(np.linalg.norm(matrix @ y-rhs) / np.linalg.norm(rhs)),
                                       sigma_max=float(singular[0]), sigma_min=float(singular[-1])))
        return answer

    def observed_make(rounding, seed):
        obj = old_make(rounding, seed)
        if seed == seeds[1] + 1000003:
            orig = obj.sum_round
            def observed_sum(tensors, weights, eps):
                info = dict(term=len(data["reconstruction"]) + 1, coefficient=float(weights[1]))
                try:
                    result = orig(tensors, weights, eps)
                    info["status"] = "ok"
                    return result
                except Exception as exc:
                    info.update(status="error", error=repr(exc), local=failure_frame(exc))
                    # Inspection after failure: no additional random samples.
                    values = [dense(x) * a for x, a in zip(tensors, weights)]
                    info["input_sum_norm"] = float(np.linalg.norm(sum(values)))
                    info["input_summand_norms"] = [float(np.linalg.norm(v)) for v in values]
                    raise
                finally:
                    data["reconstruction"].append(info)
            obj.sum_round = observed_sum
        return obj

    try:
        with patch.object(solver, "_next_basis", orth), patch.object(solver, "_make_rounder", observed_make), \
             patch.object(solver.scipy.linalg, "lstsq", observed_ls):
            r = solver.solve(p, sketch, seed=seeds[1], **bench.SETTINGS)
        data["status"] = r["summary"]["status"]
        data["diagnostics"] = solver.diagnose(p, r["solution"])
    except Exception as exc:
        data.update(status="error", error=repr(exc))
    basis = orth.basis[:len(saved["y"])]
    v = np.column_stack([dense(x) for x in basis])
    sv = np.linalg.svd(v, compute_uv=False)
    checkpoints = []
    for k in (20, 40, 60, 92, 160):
        if k > v.shape[1]:
            continue
        sub = v[:, :k]
        singular = np.linalg.svd(sub, compute_uv=False)
        correlations = sub.T @ sub
        np.fill_diagonal(correlations, 0.0)
        checkpoints.append(dict(k=k, sigma_max=float(singular[0]), sigma_min=float(singular[-1]),
                                condition=float(singular[0]/singular[-1]),
                                max_pair_correlation=float(np.max(np.abs(correlations))),
                                ls=data["ls_history"][k-1]))
    gram = v.T @ v
    np.fill_diagonal(gram, 0)
    x_unrounded = v @ saved["y"]
    reference = dense(p["reference"])
    data.update(checkpoints=checkpoints, basis_sigma_max=float(sv[0]), basis_sigma_min=float(sv[-1]),
                basis_condition=float(sv[0] / sv[-1]), max_pair_correlation=float(np.max(np.abs(gram))),
                basis_column_norm_min=float(np.linalg.norm(v,axis=0).min()),
                basis_column_norm_max=float(np.linalg.norm(v,axis=0).max()),
                coefficient_l1=float(np.linalg.norm(saved["y"],1)),
                dense_unrounded_solution_norm=float(np.linalg.norm(x_unrounded)),
                dense_unrounded_forward_error=float(np.linalg.norm(x_unrounded-reference)/np.linalg.norm(reference)))
    return data


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    results = []
    with bench.threadpool_limits(limits=1):
        for mode, seeds in [("ell1", s) for s in bench.PAIRS] + [("selective", bench.PAIRS[-1])]:
            data = run(seeds, mode)
            results.append(data)
            short = {k:v for k,v in data.items() if k not in ("ls_history","reconstruction","checkpoints")}
            short["last_ls"] = data["ls_history"][-1]
            short["failed_reconstruction"] = [s for s in data["reconstruction"] if s["status"] == "error"]
            print(json.dumps(short, ensure_ascii=False), flush=True)
    path = bench.OUT / "jordan_diagnosis.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
