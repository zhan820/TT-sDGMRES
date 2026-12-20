"""Measured pilot selection and nested row growth for an outer Krylov sketch.

All policies are empirical, not an OSE certificate.  R selection uses a small
initial operator-image subspace.  Later growth uses dimension headroom and a
block-energy dispersion diagnostic, never a fabricated true residual.  Exact
historical TT cores are stored only while another growth remains possible.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.neumann_papertruncation_20261024.shared import core, add_tt
from experiments.neumann_papertruncation_20261024 import sparse_fused
from experiments.adaptive_ttstack_20261027.nested_sketch import NestedOrthogonalTTStack, GaussianKR


class OuterController:
    def __init__(self, problem, cfg, directory, check, action, fused):
        self.problem, self.cfg = problem, cfg
        self.directory = Path(directory).resolve()
        self.check, self.action, self.fused = check, action, fused
        self.method = cfg.get("sketch_method", "otts_adaptive")
        if self.method not in {"kr_fixed", "otts_fixed", "kr_adaptive", "otts_adaptive"}:
            raise ValueError("Unknown outer sketch comparison arm")
        self.adaptive = self.method.endswith("adaptive")
        self.seed = int(cfg.get("seed", 0))
        self.max_rows = int(cfg.get("rows", 400))
        self.initial_rows = min(int(cfg.get("initial_rows", 128)), self.max_rows)
        self.workspace = int(cfg.get("sketch_workspace_bytes", 64*1024**2))
        self.sketch = self.g = None
        self.files, self.events, self.trials, self.basis_hashes = [], [], [], []
        self.setup_seconds = self.projection_seconds = self.growth_seconds = 0.0
        self.basis_write_seconds = self.basis_read_seconds = 0.0
        self.basis_bytes_written = self.basis_bytes_read = 0
        self.main_projection_calls = self.backfill_projection_calls = self.pilot_projection_calls = 0
        self.high_dispersion_count = 0
        self.pending_quality_growth = False
        self.quality_checks = []

    def _new(self, rows, rank, seed):
        if self.method.startswith("kr"):
            return GaussianKR(self.problem["b"].shape, rows, seed,
                              max_workspace_bytes=self.workspace)
        return NestedOrthogonalTTStack(self.problem["b"].shape, rows, seed,
                                       block_rank=rank, max_workspace_bytes=self.workspace)

    def _image(self, sketch, v, kind):
        plans = sparse_fused._plan(tuple(v.cores), tuple(self.problem["operator_cores"]),
                                  tuple(sketch.cores), int(sketch.blocks),
                                  int(self.problem["index"])+1, self.workspace)
        self.check("outer_"+kind, max(p["predicted_bytes"] for p in plans))
        at = time.perf_counter()
        value = self.fused(sketch, self.problem["operator_cores"], v,
                           int(self.problem["index"])+1)
        self.projection_seconds += time.perf_counter()-at
        setattr(self, kind+"_projection_calls", getattr(self, kind+"_projection_calls")+1)
        return value

    def _pilot(self, v):
        """Select among block ranks using the same small input directions.

        The exact Gram matrix is formed only for <=4 initial TT vectors;
        no ambient object is expanded.  All pilot actions/rounds/timing count.
        Near-dependent probe combinations are removed before whitening this
        *diagnostic*, which does not whiten the Krylov basis or solver.
        """
        directions = [v]
        cap, eps = int(self.cfg.get("rank_cap", 64)), float(self.cfg.get("round_eps", 1e-12))
        for _ in range(2):
            last = directions[-1]
            u = self.action(last)
            coef = core.inner_tt(last, u)
            w = core.round_tt(add_tt(u, core.scale_left(last, -coef)), eps, cap)
            nw = core.norm_tt(w)
            if nw <= 1e-14 or not math.isfinite(nw):
                break
            directions.append(core.scale_right(w, 1/nw))
        images = [self.g]
        for vj in directions:
            z = vj
            for _ in range(int(self.problem["index"])+1):
                z = self.action(z)
            images.append(z)
        # Normalize the probes before forming a small exact Gram matrix.
        norms = torch.tensor([core.norm_tt(z) for z in images], dtype=torch.float64)
        safe_norms = norms.clamp_min(torch.finfo(torch.float64).tiny)
        gram = torch.empty(len(images), len(images), dtype=torch.float64)
        for i in range(len(images)):
            for j in range(i+1):
                gram[i, j] = gram[j, i] = core.inner_tt(images[i], images[j])/(safe_norms[i]*safe_norms[j])
        ev, vectors = torch.linalg.eigh(gram)
        keep = ev > max(1e-10*float(ev[-1]), 1e-13)
        if not bool(keep.any()):
            raise FloatingPointError("Pilot subspace has no reliable nonzero direction")
        whitening = vectors[:, keep]/torch.sqrt(ev[keep])[None, :]
        trials = []
        for rank in self.cfg.get("rank_candidates", [4, 8, 16]):
            rank = int(rank)
            if self.initial_rows % rank or self.max_rows % rank:
                raise ValueError("Candidate R must divide initial and maximum rows")
            t0 = time.perf_counter()
            sketch = self._new(self.initial_rows, rank, self.seed)
            setup = time.perf_counter()-t0
            timings, projected = [], None
            # One charged warm-up per candidate prevents the first R from
            # being penalized by lazy BLAS/sparse-kernel initialization.
            for repeat in range(1+max(1, int(self.cfg.get("pilot_repeats", 3)))):
                at = time.perf_counter()
                projected = torch.stack([sketch.apply(self.g)] +
                    [self._image(sketch, vj, "pilot") for vj in directions], dim=1)
                duration = time.perf_counter()-at
                if repeat:
                    timings.append(duration)
            q = (projected/safe_norms[None, :])@whitening
            values = torch.linalg.eigvalsh(q.T@q)
            distortion = float(torch.max(torch.abs(values-1)))
            tolerance = float(self.cfg.get("pilot_distortion_tol", 0.75))
            record = dict(R=rank, P=sketch.blocks, rows=sketch.rows,
                          setup_seconds=setup, projection_seconds_median=float(np.median(timings)),
                          projection_seconds_all=timings, pilot_dimension=int(keep.sum()),
                          min_squared_singular=float(values[0]), max_squared_singular=float(values[-1]),
                          distortion=distortion, quality_passed=distortion <= tolerance)
            self.trials.append(record)
            trials.append((record, sketch, projected))
        passed = [t for t in trials if t[0]["quality_passed"]]
        if passed:
            chosen = min(passed, key=lambda t: t[0]["projection_seconds_median"])
        else:
            # Report a failed diagnostic rather than silently claiming an OSE.
            chosen = min(trials, key=lambda t: t[0]["distortion"])
        self.selected_pilot = dict(chosen[0])
        sketch, projected = chosen[1], chosen[2]
        # If every initial candidate failed, expand the best one and actually
        # repeat this small diagnostic.  Hitting the cap without passing is
        # recorded as unresolved, never silently converted into a guarantee.
        while not self.selected_pilot["quality_passed"] and sketch.rows < self.max_rows:
            at = time.perf_counter()
            old_rows, old_blocks = sketch.rows, sketch.blocks
            added = sketch.grow(min(2*old_rows, self.max_rows))
            extra = torch.stack([added.apply(self.g)]+
                                [self._image(added, vj, "pilot") for vj in directions], dim=1)
            projected = torch.cat((math.sqrt(old_blocks/sketch.blocks)*projected,
                                   math.sqrt(added.blocks/sketch.blocks)*extra), dim=0)
            q = (projected/safe_norms[None, :])@whitening
            values = torch.linalg.eigvalsh(q.T@q)
            distortion = float(torch.max(torch.abs(values-1)))
            self.selected_pilot.update(rows=sketch.rows, P=sketch.blocks,
                distortion=distortion, quality_passed=distortion <= tolerance,
                min_squared_singular=float(values[0]), max_squared_singular=float(values[-1]))
            elapsed = time.perf_counter()-at
            self.growth_seconds += elapsed
            self.events.append(dict(iteration=0, old_rows=old_rows, new_rows=sketch.rows,
                R=sketch.block_rank, P=sketch.blocks, historical_columns=0,
                reason="pilot_quality_retry", seconds=elapsed, distortion=distortion))
        return sketch, projected[:, 0]

    def setup(self, g, v):
        at = time.perf_counter()
        self.g = g
        if self.adaptive:
            self.directory.mkdir(parents=True, exist_ok=False)
        if self.method == "otts_adaptive":
            self.sketch, rhs = self._pilot(v)
        else:
            rows = self.initial_rows if self.adaptive else self.max_rows
            self.sketch = self._new(rows, int(self.cfg.get("block_rank", 8)), self.seed)
            rhs = self.sketch.apply(g)
        self.setup_seconds += time.perf_counter()-at
        return rhs

    def _capture(self, v):
        # Hash every arm, so identical Krylov directions can be audited.
        digest = hashlib.sha256()
        for c in v.cores:
            digest.update(c.contiguous().numpy().tobytes())
        self.basis_hashes.append(digest.hexdigest())
        if not self.adaptive or self.sketch.rows >= self.max_rows:
            return
        path = self.directory/f"v_{len(self.files)+1:05d}.pt"
        at = time.perf_counter()
        torch.save(tuple(v.cores), path)
        self.basis_bytes_written += path.stat().st_size
        self.basis_write_seconds += time.perf_counter()-at
        self.files.append(path)

    def _grow(self, rows, columns, rhs, iteration, reason):
        at = time.perf_counter()
        old_rows, old_blocks = self.sketch.rows, self.sketch.blocks
        added = self.sketch.grow(rows)
        alpha = math.sqrt(old_blocks/self.sketch.blocks)
        beta = math.sqrt(added.blocks/self.sketch.blocks)
        if len(self.files) < len(columns):
            raise RuntimeError("Missing exact historical TT cores for sketch expansion")
        for j in range(len(columns)):
            path = self.files[j]
            if path.resolve().parent != self.directory:
                raise RuntimeError("Historical basis path escaped its owned directory")
            read_at = time.perf_counter()
            v = core.TTN(torch.load(path, map_location="cpu", weights_only=True))
            self.basis_bytes_read += path.stat().st_size
            self.basis_read_seconds += time.perf_counter()-read_at
            extra = self._image(added, v, "backfill")
            columns[j] = torch.cat((alpha*columns[j], beta*extra))
        rhs = torch.cat((alpha*rhs, beta*added.apply(self.g)))
        elapsed = time.perf_counter()-at
        self.growth_seconds += elapsed
        self.events.append(dict(iteration=iteration, old_rows=old_rows, new_rows=rows,
                               R=self.sketch.block_rank, P=self.sketch.blocks,
                               historical_columns=len(columns), reason=reason, seconds=elapsed,
                               old_scale=alpha, added_scale=beta))
        return rhs

    def column(self, iteration, v, columns, rhs):
        if self.adaptive:
            required = math.ceil(float(self.cfg.get("oversampling", 2))*iteration)
            capacity = required > self.sketch.rows
            quality = self.pending_quality_growth
            if (capacity or quality) and self.sketch.rows < self.max_rows:
                rank = self.sketch.block_rank
                rows = min(self.max_rows, max(2*self.sketch.rows, math.ceil(required/rank)*rank))
                rhs = self._grow(rows, columns, rhs, iteration,
                                 "dimension_headroom" if capacity else "empirical_block_dispersion_or_pilot")
                self.pending_quality_growth = False
                self.high_dispersion_count = 0
        self._capture(v)
        image = self._image(self.sketch, v, "main")
        if self.adaptive and iteration % int(self.cfg.get("quality_check_every", 16)) == 0:
            energy = self.sketch.blocks*torch.sum(image.reshape(self.sketch.blocks, -1)**2, dim=1)
            mean = float(energy.mean())
            usable = self.sketch.blocks > 1 and mean > torch.finfo(torch.float64).tiny
            rse = float(energy.std(unbiased=True))/(math.sqrt(self.sketch.blocks)*mean) if usable else None
            high = usable and rse > float(self.cfg.get("quality_rse_tol", 0.75))
            self.high_dispersion_count = self.high_dispersion_count+1 if high else 0
            self.pending_quality_growth = self.high_dispersion_count >= int(self.cfg.get("quality_patience", 2))
            self.quality_checks.append(dict(iteration=iteration, rows=self.sketch.rows,
                empirical_relative_standard_error=rse, request_growth=self.pending_quality_growth,
                diagnostic_skipped=not usable,
                interpretation="heuristic single-image block-energy dispersion; not a subspace certificate"))
        return image, rhs

    def cleanup(self):
        for path in self.files:
            if path.resolve().parent != self.directory:
                raise RuntimeError("Refusing basis cleanup outside owned directory")
            if path.exists():
                path.unlink()

    def summary(self):
        return dict(method=self.method, adaptive=self.adaptive,
                    selected_R=self.sketch.block_rank if self.sketch else None,
                    final_P=self.sketch.blocks if self.sketch else None,
                    initial_rows=self.initial_rows if self.adaptive else self.max_rows,
                    final_rows=self.sketch.rows if self.sketch else None,
                    setup_seconds=self.setup_seconds, projection_seconds=self.projection_seconds,
                    growth_seconds=self.growth_seconds, basis_write_seconds=self.basis_write_seconds,
                    basis_read_seconds=self.basis_read_seconds, basis_bytes_written=self.basis_bytes_written,
                    basis_bytes_read=self.basis_bytes_read, main_projection_calls=self.main_projection_calls,
                    backfill_projection_calls=self.backfill_projection_calls,
                    pilot_projection_calls=self.pilot_projection_calls,
                    pilot_trials=self.trials, selected_pilot=getattr(self, "selected_pilot", None),
                    growth_events=self.events, quality_checks=self.quality_checks,
                    basis_sha256=self.basis_hashes, validation="empirical diagnostics only; no claimed OSE guarantee",
                    timing_components_overlap="projection includes pilot/backfill; growth includes backfill/read; do not sum these categories",
                    exact_history_backfill=True)
