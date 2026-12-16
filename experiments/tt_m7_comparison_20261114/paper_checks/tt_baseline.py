"""Unrestarted, paired TT-DGMRES / TT-sDGMRES test on the Fig. 5.1 model."""
import argparse
import base64
import csv
import hashlib
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
if (HERE/"worker.py").exists() and (HERE/"suite_models.py").exists():
    DEST = HERE / "tt_baseline"
else:
    from local import OUT, create
    DEST = OUT / "tt_baseline"
EPS, TOL, CAP, ROWS = 1e-10, 1e-8, 200, 480
METHODS = ("TT-DGMRES", "TT-sDGMRES")


def verify(w, p, x, eta, small):
    # Independent right-to-left QR and dense audit on the tiny test only.
    torch = w.torch
    def norm(x):
        right = torch.ones((1, 1), dtype=torch.float64, device=x.device)
        for core in reversed(x.cores):
            M = (core @ right).reshape(core.shape[0], -1)
            right = torch.linalg.qr(M.T, mode="r").R.T
        return abs(float(right.item()))
    r = w.core.ttn_axpy(p["b"], p["action"](x), -1., eps=None)
    alt = norm(p["action"](r)) / norm(p["action"](p["b"]))
    if small:
        alt = w.independent(p, x)
    if abs(alt-eta) > max(1e-11, 1e-6*eta) or (alt <= TOL) != (eta <= TOL):
        raise ArithmeticError(("Residual disagreement", alt, eta))
    mean = x.cores[0].mean(1)
    for g in x.cores[1:]:
        mean = mean @ g.mean(1)
    mu = float(mean.item())
    xn = norm(x)
    return dict(verified_eta=alt, x_mean=mu, x_norm=xn,
                relative_constant=abs(mu)*math.sqrt(math.prod(p["shape"]))/xn,
                relative_original_residual=norm(r)/norm(p["b"]))


def paired(w, p, method, seed, maxit, small, wall=300):
    clock = w._stamp
    np, la = w.np, w.la
    direct = method == METHODS[1]
    cfg = dict(arm="w2" if direct else "full", eps_b=EPS)
    assert p["index"] == 1 and p["b"].cores[0].dtype == w.torch.float64
    if p["b"].device.type == "cuda":
        w.torch.cuda.reset_peak_memory_stats()
    start = clock()
    rr = w.new_round(seed, CAP)
    final = w.new_round(seed + 1000003, CAP)
    g = p["action"](p["b"])
    beta = w.stable_norm(g)
    basis = [g.scaled(1./beta)]
    H = np.zeros((maxit+2, maxit+1))
    cols, trace = [], []
    if direct:
        image = w.power_mpo(p["local"], 2, p.get("gate"))
        S = w.make_maps(p, ROWS, seed+31)
        rhs = w.as_np(S.apply(g))
    projections = 0
    times = dict(setup=clock()-start, arnoldi=0., columns=0., lstsq=0., reconstruction=0., verification=0.)
    for j in range(maxit+1):
        tic = clock()
        v, added = w.gram_step(p, basis, H, j, rr, cfg, None, None)
        projections += added
        broken = v is None
        if not broken:
            basis.append(v)
        times["arnoldi"] += clock()-tic
        if j == 0 and not broken:
            continue
        k = min(j+1, maxit) if broken else j
        tic = clock()
        if direct:
            for i in range(len(cols), k):
                cols.append(w.as_np(w.apply_operator_chain(S, image, basis[i], 1)))
            W = np.column_stack(cols)
        else:
            if broken:
                Hj = H[:j+1, :j+1]
                W = (Hj @ Hj)[:, :k]
            else:
                W = H[:k+2, :k+1] @ H[:k+1, :k]
            rhs = np.zeros(W.shape[0])
            rhs[0] = beta
        times["columns"] += clock()-tic
        tic = clock()
        y, _, ls_rank, _ = la.lstsq(W, rhs, lapack_driver="gelsd")
        model = float(la.norm(rhs-W@y)/la.norm(rhs))
        if not math.isfinite(model):
            raise ArithmeticError("Nonfinite model residual")
        times["lstsq"] += clock()-tic
        row = dict(k=k, arnoldi=j+1, model=model, ls_rank=int(ls_rank),
                   newest_rank=max(basis[-1].ranks), seconds=clock()-start)
        trace.append(row)
        if k % 10 == 0 and not small:
            print(method, k, f"model={model:.3e}", "rank", row["newest_rank"],
                  f'{row["seconds"]:.1f}s', flush=True)
        if not (broken or k == maxit or model <= TOL or clock()-start >= wall):
            continue
        tic = clock()
        x = w.reconstruct(None, basis[:k], y, final, EPS)
        times["reconstruction"] += clock()-tic
        tic = clock()
        r = w.core.ttn_axpy(p["b"], p["action"](x), -1., eps=None)
        eta = w.stable_norm(p["action"](r))/beta
        times["verification"] += clock()-tic
        elapsed = clock()-start
        row.update(eta=eta, seconds=elapsed)
        if eta <= TOL:
            status = "converged"
        elif broken:
            status = "breakdown"
        elif elapsed >= wall:
            status = "time_limit"
        elif k == maxit:
            status = "step_limit"
        else:
            continue
        break
    peak_alloc = w.torch.cuda.max_memory_allocated() if p["b"].device.type == "cuda" else 0
    audit = verify(w, p, x, eta, small)
    return dict(method=method, n=p["shape"][0], d=len(p["shape"]), seed=seed,
                status=status, k=k, arnoldi=j+1, seconds=elapsed, eta=eta, model=model,
                projections=projections, basis_count=len(basis),
                basis_MiB=sum(g.numel()*g.element_size() for q in basis for g in q.cores)/2**20,
                peak_rank=max(max(q.ranks) for q in basis), x_rank=max(x.ranks), **audit,
                basis_calls=rr.stats["calls"], x_calls=final.stats["calls"],
                forced_basis=rr.stats["forced_calls"], forced_x=final.stats["forced_calls"],
                fallback_basis=rr.stats["natural_fallbacks"], fallback_x=final.stats["natural_fallbacks"],
                trace=trace, split_seconds=times, problem=p["metadata"],
                gpu_peak_bytes=peak_alloc, eps=EPS, tol=TOL, cap=CAP, rows=ROWS if direct else None, maxit=maxit, wall=wall)


def main():
    global EPS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Formal Colab GPU trial")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dims", nargs="+", type=int, choices=(5, 6, 7), default=[5, 6, 7])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--eps", type=float, default=EPS)
    parser.add_argument("--maxit", type=int, default=300)
    args = parser.parse_args()
    if not (0 < args.eps < 1 and 1 <= args.maxit <= 300 and args.repeats >= 1):
        parser.error("invalid tolerance, correction count, or repetition count")
    EPS = args.eps
    if args.run and args.device != "cuda":
        raise RuntimeError("Formal run requires --device cuda")
    if (HERE/"suite_models.py").exists():
        files = {}
        digest = (HERE/"source.sha256").read_text().strip()
    elif args.device == "cuda":
        from tt_baseline_pack import files as gpu_files
        files = gpu_files()
        digest = files.pop("source.sha256")
        files.pop("tt_baseline.py")
    else:
        files, digest = create()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        for name, source in files.items():
            path = Path(td)/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf8")
        sys.path.insert(0, td)
        import worker as w
        w.torch.set_num_threads(1)
        w.torch.set_num_interop_threads(1)
        w.torch.set_default_dtype(w.torch.float64)
        cpu = platform.processor()
        if os.name == "nt":
            cpu = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command",
                                           "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
        gpu = w.torch.cuda.get_device_name(0) if args.device == "cuda" else ""
        print(cpu, gpu, w.torch.__version__, "threads", w.torch.get_num_threads(), flush=True)
        if args.run and not any(s in gpu for s in ("A100", "L4", "T4")):
            raise RuntimeError("Unapproved accelerator: " + gpu)
        with w.torch.inference_mode():
            p = w.build("poisson", 8, 3, args.device)
            for method in METHODS:
                result = paired(w, p, method, 20262114, 12, True)
                print("SMOKE", method, result["eta"], result["verified_eta"], result["status"], flush=True)
            if not args.run:
                return
            DEST.mkdir(exist_ok=True, parents=True)
            rows = []
            for repeat in range(args.repeats):
                for d in args.dims:
                    p = w.build("poisson", 12, d, args.device)
                    for method in METHODS[::1 if (d+repeat)%2 else -1]:
                        print("START", d, repeat, method, flush=True)
                        result = paired(w, p, method, 20262114+1000*repeat, args.maxit, False)
                        result.update(cpu=cpu, gpu=gpu, cuda=w.torch.version.cuda, torch=str(w.torch.__version__), numpy=w.np.__version__,
                                      threads=w.torch.get_num_threads(), source_hash=digest, script_hash=script_hash)
                        body = w.serialize(result)
                        (DEST/f"d{d}_{method}_{repeat}.json").write_bytes(body)
                        print("RESULT", hashlib.sha256(body).hexdigest(), base64.b64encode(zlib.compress(body,9)).decode(), flush=True)
                        rows.append({k:v for k,v in result.items() if not isinstance(v, (list,dict))})
                        print("DONE", result["status"], result["k"], result["seconds"], result["eta"], flush=True)
                        with (DEST/"summary.csv").open("w", newline="", encoding="utf8") as fp:
                            writer = csv.DictWriter(fp, fieldnames=rows[0])
                            writer.writeheader()
                            writer.writerows(rows)


if __name__ == "__main__":
    main()
