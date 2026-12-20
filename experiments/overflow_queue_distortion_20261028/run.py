"""Empirical subspace distortion of KR and orthogonal TTStack on one queue basis.

The same rounded ell=1 DGMRES directions v_j define Z_k=[Ab,A^2 v_1,...,
A^2 v_k] for every sketch.  The columns of Z are *not* TT-rounded.  This is
an offline diagnostic of the fixed finite-dimensional subspace, not an OSE
proof or an adaptive TTStack performance claim.  No N-by-N object is formed.

The command prints a plan by default; --run starts the numerical experiment.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                     allow_nan=False) + "\n", encoding="utf-8")


def _sha_tt(x):
    digest = hashlib.sha256()
    for c in x.cores:
        digest.update(str(tuple(c.shape)).encode("ascii"))
        digest.update(c.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _bytes_tt(x):
    return sum(c.numel() * c.element_size() for c in x.cores)


def _predicted_mpo_bytes(operator, x):
    return sum(int(h.shape[0] * h.shape[1] * h.shape[3] *
                   c.shape[0] * c.shape[2] * c.element_size())
               for h, c in zip(operator, x.cores))


def _guard(phase, predicted, reserve_mib, workspace_mib):
    import psutil
    limit = min(int(workspace_mib * 1024**2),
                int(psutil.virtual_memory().available - reserve_mib * 1024**2))
    if predicted > limit:
        raise MemoryError("%s needs %.1f MiB; current guarded budget %.1f MiB" %
                          (phase, predicted / 1024**2, limit / 1024**2))


def _checked_action(problem, x, cfg, phase):
    # The input is already live.  Generic MPO action retains output cores and
    # may temporarily hold both einsum output and its contiguous reshape for
    # the current core.  Reserve one complete output, two largest-core copies,
    # and 16 MiB of allocator slack as the *additional* allocation estimate.
    sizes = [int(h.shape[0] * h.shape[1] * h.shape[3] *
                 c.shape[0] * c.shape[2] * c.element_size())
             for h, c in zip(problem["operator_cores"], x.cores)]
    predicted = sum(sizes) + 2 * max(sizes) + 16 * 1024**2
    _guard(phase, predicted, cfg["reserve_mib"], cfg["workspace_mib"])
    return problem["action"](x)


def distortion_from_gram(gram, sketched, min_relative_eigenvalue=1e-10):
    """Return distortion on the numerically resolved span, without inversion.

    `gram` is the exact TT-contracted Z.T@Z and `sketched` is SZ.  Columns are
    scaled to unit norm before eigendecomposition.  Near-dependent directions
    are discarded from the *reported diagnostic*, never silently certified.
    """
    import numpy as np
    gram = np.asarray(gram, dtype=float)
    y = np.asarray(sketched, dtype=float)
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or y.ndim != 2:
        raise ValueError("Expected square exact Gram and two-dimensional SZ")
    if y.shape[1] != gram.shape[0] or not np.isfinite(gram).all() or not np.isfinite(y).all():
        raise ValueError("Inconsistent/nonfinite exact Gram or sketched columns")
    if not np.allclose(gram, gram.T, atol=1e-12, rtol=1e-12):
        raise ValueError("Exact Gram is not symmetric")
    norms = np.sqrt(np.diag(gram))
    if not np.all(norms > 0):
        raise ValueError("Zero or nonpositive exact column norm")
    scaled = (gram / norms[:, None]) / norms[None, :]
    scaled = (scaled + scaled.T) / 2
    ev, vec = np.linalg.eigh(scaled)
    maxev = float(ev[-1])
    if maxev <= 0:
        raise FloatingPointError("Nonpositive exact Gram")
    cutoff = max(float(min_relative_eigenvalue) * maxev,
                 100 * np.finfo(float).eps * maxev)
    if ev[0] < -cutoff:
        raise FloatingPointError("Exact TT Gram has materially negative eigenvalue")
    retained = ev > cutoff
    if not np.any(retained):
        raise FloatingPointError("No numerically resolved exact direction")
    whiten = vec[:, retained] / np.sqrt(ev[retained])[None, :]
    sy = y / norms[None, :]
    h = sy @ whiten
    squared_singular = np.linalg.eigvalsh((h.T @ h + (h.T @ h).T) / 2)
    epsilon = float(np.max(np.abs(squared_singular - 1.0)))
    return dict(epsilon=epsilon, minimum_squared_singular=float(squared_singular[0]),
                maximum_squared_singular=float(squared_singular[-1]),
                exact_minimum_scaled_eigenvalue=float(ev[0]),
                exact_minimum_retained_eigenvalue=float(ev[retained][0]),
                exact_condition_resolved=float(maxev / ev[retained][0]),
                exact_gram_cutoff=cutoff,
                effective_dimension=int(np.count_nonzero(retained)),
                full_dimension=int(len(ev)),
                discarded_directions=int(len(ev) - np.count_nonzero(retained)),
                epsilon_lt_one=bool(epsilon < 1),
                optimal_residual_factor_bound=(float(math.sqrt((1 + epsilon) / (1 - epsilon)))
                                               if epsilon < 1 else None))


def config_from_args(args):
    cfg = dict(n=args.n, d=args.d, max_k=args.max_k,
               checkpoints=sorted(set(args.checkpoints)),
               row_sizes=sorted(set(args.rows)),
               ranks=sorted(set(args.ranks)), seeds=sorted(set(args.seeds)),
               rank_cap=args.rank_cap, round_eps=args.round_eps,
               reference_terms=args.reference_terms, problem_seed=args.problem_seed,
               reserve_mib=args.reserve_mib, workspace_mib=args.workspace_mib,
               sketch_workspace_mib=args.sketch_workspace_mib,
               gram_cutoff=args.gram_cutoff,
               output=str(Path(args.output).resolve()))
    if cfg["n"] < 3 or cfg["d"] < 2 or cfg["max_k"] < 1 or cfg["rank_cap"] < 1:
        raise ValueError("Require n>=3, d>=2, max_k>=1, rank_cap>=1")
    if not cfg["row_sizes"] or min(cfg["row_sizes"]) < cfg["max_k"] + 1 or \
            not cfg["checkpoints"] or \
            cfg["checkpoints"][0] < 1 or cfg["checkpoints"][-1] != cfg["max_k"]:
        raise ValueError("rows>=max_k+1 and checkpoints must end at max_k")
    if any(r < 1 or any(rows % r for rows in cfg["row_sizes"])
           for r in cfg["ranks"]):
        raise ValueError("Each TTStack rank must divide every sketch row count")
    if not cfg["seeds"] or min(cfg["seeds"]) < 0 or cfg["problem_seed"] < 0:
        raise ValueError("Nonnegative sketch and problem seeds required")
    if cfg["reference_terms"] < 1 or cfg["reserve_mib"] < 0 or \
            min(cfg["workspace_mib"], cfg["sketch_workspace_mib"]) <= 0:
        raise ValueError("Positive workspace, nonnegative reserve, positive reference terms required")
    if not (0 <= cfg["round_eps"] < 1 and 0 < cfg["gram_cutoff"] < 1):
        raise ValueError("Invalid round epsilon or Gram cutoff")
    cfg["N"] = cfg["n"] ** cfg["d"]
    cfg["methods"] = ["kr"] + ["otts_R%d" % r for r in cfg["ranks"]]
    return cfg


def run(cfg):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from experiments.neumann_papertruncation_20261024.shared import core, add_tt
    from experiments.overflow_queue_sketch_20261028.problem import build_problem
    from experiments.adaptive_ttstack_20261027.nested_sketch import (
        GaussianKR, NestedOrthogonalTTStack)
    from experiments.adaptive_ttstack_20261027.solver import fused_operator_chain

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=False)
    _json(out / "config.json", cfg)
    started = time.perf_counter()
    with threadpool_limits(limits=1), torch.no_grad():
        p = build_problem(cfg["n"], cfg["d"], seed=cfg["problem_seed"],
                          reference_terms=cfg["reference_terms"])
        operator = p["operator_cores"]
        g = _checked_action(p, p["b"], cfg, "exact_Ab")
        initial = core.round_tt(g, cfg["round_eps"], cfg["rank_cap"])
        v = core.scale_right(initial, 1 / core.norm_tt(initial))
        del initial
        gc.collect()
        _json(out / "problem.json", p["metadata"])
        _json(out / "basis_rule.json", dict(
            rule="ell=1 from paper-aligned TT-sDGMRES; shared across all sketches",
            initial="v1=normalize(round(Ab,round_eps,rank_cap))",
            recurrence="u=Av; h=<v,u>; w=round(u-hv); v_next=w/||w||",
            measured_columns="Z_k=[unrounded Ab, unrounded A**2 v1,...,unrounded A**2 vk]",
            source_model="experiments/overflow_queue_sketch_20261028/problem.py"))

        gram = np.full((cfg["max_k"] + 1, cfg["max_k"] + 1), np.nan)
        basis_hashes, image_bytes, image_norms = [], [], []
        completed_k = 0
        stop_error = None
        stop_status = None
        rows = []
        attempts = []
        with tempfile.TemporaryDirectory(prefix="exact_images_", dir=out) as scratch, \
             tempfile.TemporaryDirectory(prefix="shared_basis_", dir=out) as basis_scratch:
            tmp = Path(scratch)
            basis_dir = Path(basis_scratch)

            def record_image(j, z):
                size = _bytes_tt(z)
                largest_core = max(c.numel() * c.element_size() for c in z.cores)
                largest_rank = max(max(int(c.shape[0]), int(c.shape[2])) for c in z.cores)
                itemsize = z.cores[0].element_size()
                # norm_tt keeps z live and QR-sweeps one core at a time.
                # Allow the active core, Q/reshaped work, R factors and slack.
                norm_extra = (3 * largest_core + 4 * largest_rank**2 * itemsize
                              + 16 * 1024**2)
                _guard("exact_image_norm_and_gram", norm_extra,
                       cfg["reserve_mib"], cfg["workspace_mib"])
                nz = float(core.norm_tt(z))
                if not (math.isfinite(nz) and nz > 0):
                    raise FloatingPointError("Nonfinite or zero exact image norm")
                gram[j, j] = nz * nz
                image_bytes.append(size)
                image_norms.append(nz)
                for i in range(j):
                    prior_bytes = image_bytes[i]
                    # z is already live and included in the current available
                    # memory reading.  Loading one prior image plus two
                    # image-sized contraction temporaries is the additional
                    # budget; keep a further 16 MiB for serializer overhead.
                    additional = prior_bytes + 2 * max(size, prior_bytes) + 16 * 1024**2
                    _guard("exact_image_pair", additional,
                           cfg["reserve_mib"], cfg["workspace_mib"])
                    cores = torch.load(tmp / ("z_%03d.pt" % i),
                                       map_location="cpu", weights_only=True)
                    prior = core.TTN(cores)
                    value = float(core.inner_tt(prior, z))
                    gram[j, i] = gram[i, j] = value
                    del cores, prior
                    gc.collect()
                torch.save(tuple(z.cores), tmp / ("z_%03d.pt" % j))
                return nz

            torch.save(tuple(g.cores), basis_dir / "g.pt")
            record_image(0, g)
            del g
            gc.collect()
            try:
                for k in range(1, cfg["max_k"] + 1):
                    basis_hashes.append(_sha_tt(v))
                    torch.save(tuple(v.cores), basis_dir / ("v_%03d.pt" % k))
                    u = _checked_action(p, v, cfg, "A_times_basis")
                    z = _checked_action(p, u, cfg, "exact_A2_basis")
                    record_image(k, z)
                    del z
                    gc.collect()
                    h = core.inner_tt(v, u)
                    w = core.round_tt(add_tt(u, core.scale_left(v, -h)),
                                      cfg["round_eps"], cfg["rank_cap"])
                    nw = float(core.norm_tt(w))
                    if k < cfg["max_k"]:
                        if nw <= 0 or not math.isfinite(nw):
                            raise FloatingPointError("ell=1 basis breakdown at k=%d" % k)
                        v = core.scale_right(w, 1 / nw)
                    del u, w
                    gc.collect()
                    completed_k = k
                    print(json.dumps(dict(event="basis_column", k=k,
                                          elapsed_seconds=time.perf_counter() - started,
                                          image_mib=image_bytes[-1] / 1024**2)), flush=True)
            except MemoryError as exc:
                stop_error = str(exc)
                stop_status = "guarded_resource_stop"
                print(json.dumps(dict(event="guarded_resource_stop",
                                      completed_k=completed_k, error=stop_error)), flush=True)
            except Exception as exc:
                stop_error = "%s: %s" % (type(exc).__name__, exc)
                stop_status = "numerical_or_runtime_error"
                print(json.dumps(dict(event="basis_error",
                                      completed_k=completed_k, error=stop_error)), flush=True)

            # Stage two starts only after the common exact Gram is frozen.
            # The large unrounded images are no longer needed on disk.
            for image_file in tmp.glob("z_*.pt"):
                image_file.unlink()
            del v
            gc.collect()

            if completed_k >= 1 and stop_status != "numerical_or_runtime_error":
                tasks = [(size, seed, method) for size in cfg["row_sizes"]
                         for seed in cfg["seeds"] for method in cfg["methods"]]
                attempts = [dict(rows=size, seed=seed, method=method,
                                 status="not_started", completed_checkpoints=[])
                            for size, seed, method in tasks]
                for attempt in attempts:
                    size, seed, method = (attempt["rows"], attempt["seed"],
                                          attempt["method"])
                    attempt["status"] = "running"
                    sketch = y = None
                    try:
                        budget = int(cfg["sketch_workspace_mib"] * 1024**2)
                        _guard("sketch_setup", budget, cfg["reserve_mib"],
                               cfg["workspace_mib"])
                        if method == "kr":
                            sketch = GaussianKR(p["shape"], size, seed, budget)
                        else:
                            rank = int(method.split("R")[-1])
                            sketch = NestedOrthogonalTTStack(p["shape"], size,
                                seed, block_rank=rank, max_workspace_bytes=budget)
                        gcores = torch.load(basis_dir / "g.pt", map_location="cpu",
                                            weights_only=True)
                        g_loaded = core.TTN(gcores)
                        y = [np.asarray(sketch.apply(g_loaded).numpy(), dtype=float).copy()]
                        del g_loaded, gcores
                        gc.collect()
                        for k in range(1, completed_k + 1):
                            vcores = torch.load(basis_dir / ("v_%03d.pt" % k),
                                                map_location="cpu", weights_only=True)
                            v_loaded = core.TTN(vcores)
                            _guard("fused_projection", budget,
                                   cfg["reserve_mib"], cfg["workspace_mib"])
                            image = fused_operator_chain(sketch, operator, v_loaded, 2)
                            y.append(np.asarray(image.numpy(), dtype=float).copy())
                            del image, v_loaded, vcores
                            gc.collect()
                            if k in cfg["checkpoints"]:
                                result = distortion_from_gram(gram[:k + 1, :k + 1],
                                    np.stack(y, axis=1), cfg["gram_cutoff"])
                                rows.append(dict(seed=seed, method=method, rows=size,
                                                 R=sketch.block_rank, P=sketch.blocks,
                                                 k=k, **result))
                                attempt["completed_checkpoints"].append(k)
                        attempt["status"] = "complete"
                        print(json.dumps(dict(event="sketch_complete", rows=size,
                            seed=seed, method=method,
                            elapsed_seconds=time.perf_counter()-started)), flush=True)
                    except MemoryError as exc:
                        attempt["status"] = "guarded_resource_stop"
                        attempt["error"] = str(exc)
                        stop_error = str(exc)
                        stop_status = "guarded_resource_stop"
                        print(json.dumps(dict(event="guarded_projection_stop",
                            rows=size, seed=seed, method=method,
                            error=stop_error)), flush=True)
                        break
                    except Exception as exc:
                        attempt["status"] = "numerical_or_runtime_error"
                        attempt["error"] = "%s: %s" % (type(exc).__name__, exc)
                        stop_error = attempt["error"]
                        stop_status = "numerical_or_runtime_error"
                        print(json.dumps(dict(event="sketch_error", rows=size,
                            seed=seed, method=method, error=stop_error)), flush=True)
                        break
                    finally:
                        del sketch, y
                        gc.collect()

        if rows:
            fields = list(rows[0])
            with (out / "distortion.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        summaries = []
        for size in cfg["row_sizes"]:
          for method in cfg["methods"]:
            for k in (j for j in cfg["checkpoints"] if j <= completed_k):
                values = [r["epsilon"] for r in rows if r["method"] == method and r["k"] == k and r["rows"] == size]
                if not values:
                    continue
                summaries.append(dict(method=method, k=k, rows=size,
                    sketch_seeds=len(values), median_epsilon=float(np.median(values)),
                    q25_epsilon=float(np.quantile(values, .25)),
                    q75_epsilon=float(np.quantile(values, .75)),
                    maximum_epsilon=float(max(values)),
                    fraction_epsilon_lt_one=float(sum(x < 1 for x in values) / len(values))))
        _json(out / "summary.json", summaries)
        _json(out / "sketch_status.json", attempts)
        _json(out / "provenance.json", dict(basis_sha256=basis_hashes[:completed_k],
            status=stop_status or "complete",
            completed_k=completed_k, requested_max_k=cfg["max_k"],
            stop_error=stop_error, available_checkpoints=[j for j in cfg["checkpoints"] if j <= completed_k],
            exact_gram=gram[:completed_k+1, :completed_k+1].tolist(), exact_image_bytes=image_bytes[:completed_k+1],
            exact_image_norms=image_norms[:completed_k+1], elapsed_seconds=time.perf_counter()-started,
            all_methods_same_basis=True, no_dense_global_matrix=True,
            total_random_sketches=sum(a["status"] == "complete" for a in attempts),
            attempted_random_sketches=len(attempts),
            requested_random_sketches=len(cfg["row_sizes"])*len(cfg["seeds"])*len(cfg["methods"]),
            caveat="Empirical fixed-subspace distortion; rank-deficient Gram results apply only to retained numerical span; orthogonal TTStack OSE is not proved by source paper; data-dependent selection is not used."))
        if stop_status == "numerical_or_runtime_error":
            raise RuntimeError("Empirical distortion run stopped after partial persistence: " + stop_error)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--d", type=int, default=6)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--rows", nargs="+", type=int, default=[400],
                        help="One or more common sketch dimensions, e.g. 128 256 400")
    parser.add_argument("--ranks", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--rank-cap", type=int, default=64)
    parser.add_argument("--round-eps", type=float, default=1e-12)
    parser.add_argument("--reference-terms", type=int, default=1)
    parser.add_argument("--problem-seed", type=int, default=2026)
    parser.add_argument("--reserve-mib", type=float, default=512)
    parser.add_argument("--workspace-mib", type=float, default=1024)
    parser.add_argument("--sketch-workspace-mib", type=float, default=64)
    parser.add_argument("--gram-cutoff", type=float, default=1e-10)
    parser.add_argument("--output", type=Path, default=ROOT / "output/experiments/overflow_queue_distortion_20261028/run")
    parser.add_argument("--run", action="store_true", help="Actually execute; omitted means plan only")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    if not args.run:
        print(json.dumps(dict(status="plan_only", config=cfg), ensure_ascii=False, indent=2))
        return 0
    print(run(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
