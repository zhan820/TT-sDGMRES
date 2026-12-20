"""Two-sided Gaussian TT sketches for the actual solution directions.

Only solution assembly uses STTA. Arnoldi truncation remains ordinary TT-round.
One fixed pair of maps is shared by every captured direction in a run, so its
small contractions can be combined linearly with the changing LS coefficients.
STTA approximation error is not certified by the final TT-round tolerance.
"""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import tempfile
import time

from experiments.five_case_comparison_20261023.backend import core, torch, make_rounder
from experiments.neumann_papertruncation_20261024.shared import STTA, Sample, core as source_core
from source_algorithms import reshape_f
from experiments.neumann_large_pc_20261029.tt_problem import (
    guard, MemoryBudgetExceeded, round_workspace_bytes,
)


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or int(value) != value or value < 1:
        raise ValueError(name + ' must be a positive integer')
    return int(value)


def _bytes(arrays):
    return sum(a.numel() * a.element_size() for a in arrays)


class _Maps(STTA):
    """Source STTA contractions, with an explicitly configurable oversampling."""
    def __init__(self, shape, rank, oversampling, generator):
        self.shape = tuple(shape)
        self.y_ranks = (1, *([rank] * (len(shape)-1)), 1)
        self.z_ranks = (1, *([rank+oversampling] * (len(shape)-1)), 1)
        self.y, self.z, self.samples = [], [], []
        # This is the source map generation order and MATLAB reshape convention.
        for ranks, target in ((self.y_ranks, self.y), (self.z_ranks, self.z)):
            for k, n in enumerate(shape):
                dims = (ranks[k], n, ranks[k+1])
                count = math.prod(dims)
                target.append(reshape_f(torch.randn(count, generator=generator,
                    dtype=torch.float64)/math.sqrt(count), dims))


class StreamingSolution:
    """Capture z_j=M_j(v_j), recover their weighted sum without TT additions.

    The solver must include ``storage_bytes`` in its combined basis budget.
    This class additionally refuses a sample cache exceeding that budget on its
    own. Input directions and maps are not duplicated during weighted recovery.
    """
    def __init__(self, p, cfg, seed):
        started = time.perf_counter()
        self.cfg = cfg
        self.shape = tuple(int(n) for n in p['shape'])
        if len(self.shape) < 2 or min(self.shape) < 1:
            raise ValueError('STTA requires at least two positive mode sizes')
        self.rank_cap = _positive_integer(cfg['rank_cap'], 'rank_cap')
        self.target_rank = min(_positive_integer(cfg.get('stta_rank', 50), 'stta_rank'), self.rank_cap)
        extra=cfg.get('stta_oversampling',20)
        if isinstance(extra,bool) or not isinstance(extra,int) or extra<0:
            raise ValueError('stta_oversampling must be a nonnegative integer')
        self.oversampling = extra
        self.seed = int(seed)
        y = (1, *([self.target_rank] * (len(self.shape)-1)), 1)
        z = (1, *([self.target_rank+self.oversampling] * (len(self.shape)-1)), 1)
        map_cores = [8*r[k]*n*r[k+1] for r in (y, z) for k, n in enumerate(self.shape)]
        self.map_bytes = sum(map_cores)
        self.sample_bytes = 0
        self.total_sample_bytes = 0
        cache_mib = float(cfg.get('stta_cache_mib', 512))
        if not math.isfinite(cache_mib) or cache_mib < 0:
            raise ValueError('stta_cache_mib must be finite and nonnegative')
        self.cache_limit_bytes = int(cache_mib*1024**2)
        self._temporary = None
        self._closed = False
        self._one_sample_bytes = 8*(sum(y[k]*n*z[k+1] for k,n in enumerate(self.shape))
                                    + sum(y[k+1]*z[k+1] for k in range(len(self.shape)-1)))
        self._check_cache(self.map_bytes, 'STTA Gaussian maps')
        guard(cfg, 'STTA Gaussian map allocation', self.map_bytes+3*max(map_cores))
        self.generator = torch.Generator(device='cpu').manual_seed(self.seed)
        self.stream = _Maps(self.shape, self.target_rank, self.oversampling, self.generator)
        self.samples = []
        self.rounder = make_rounder('deterministic', 0, dict(max_tt_rank=self.rank_cap))
        self.stats = dict(method='source_two_sided_Gaussian_TT_STTA_solution_recovery',
            target_rank=self.target_rank, oversampling=self.oversampling, seed=self.seed,
            rank_cap=self.rank_cap, captures=0, recoveries=0, failures=0,
            map_bytes=self.map_bytes, sample_bytes=0, one_sample_bytes=self._one_sample_bytes,
            total_sample_bytes=0, cache_limit_bytes=self.cache_limit_bytes,
            spilled_count=0, disk_bytes=0, disk_bytes_read=0, read_write_seconds=0.,
            peak_storage_bytes=self.map_bytes, peak_requested_workspace_bytes=0,
            setup_seconds=time.perf_counter()-started, capture_seconds=0., recovery_seconds=0.,
            max_output_rank=0, fixed_maps=True, sampled_quantity='actual_z_j=M_j(v_j)',
            stta_error_certified=False, post_recovery_rounding=self.rounder.stats)

    @property
    def storage_bytes(self):
        return self.map_bytes+self.sample_bytes

    def statistics(self):
        return dict(self.stats,stta_enabled=True,resident_bytes=self.storage_bytes)

    def _check_cache(self, amount, phase):
        limit = int(float(self.cfg.get('basis_mib', 4096))*1024**2)
        if amount > limit:
            raise MemoryBudgetExceeded(dict(phase=phase, estimated_additional_bytes=int(amount),
                limit_bytes=limit, reason='stored_basis_budget', storage_kind='STTA_maps_and_samples',
                accounting='resident STTA storage; solver additionally counts basis vectors'))

    def _guard(self, phase, amount):
        self.stats['peak_requested_workspace_bytes'] = max(
            self.stats['peak_requested_workspace_bytes'], int(amount))
        return guard(self.cfg, phase, amount)

    def capture(self, z):
        started = time.perf_counter()
        try:
            if self._closed:
                raise RuntimeError('STTA solution store has been closed')
            if tuple(z.shape) != self.shape or z.device.type != 'cpu':
                raise ValueError('STTA direction must be a matching CPU TT tensor')
            if any(g.dtype != torch.float64 or not bool(torch.isfinite(g).all()) for g in z.cores):
                raise ValueError('STTA direction must contain finite float64 cores')
            keep_ram = self.sample_bytes+self._one_sample_bytes <= self.cache_limit_bytes
            self._check_cache(self.storage_bytes+(self._one_sample_bytes if keep_ram else 0),
                              'STTA stored direction sketches')
            y, zz = self.stream.y_ranks, self.stream.z_ranks
            # Backend TTN.ranks omits boundaries; source TTN.ranks includes them.
            ranks = (int(z.cores[0].shape[0]), *(int(g.shape[2]) for g in z.cores))
            environments = 8*sum(y[k]*ranks[k]+zz[k]*ranks[k] for k in range(1,len(self.shape)))
            largest = 8*max(n*max(ranks[k]*y[k+1], zz[k]*ranks[k+1],
                                  y[k]*ranks[k+1], ranks[k]*ranks[k+1])
                            for k,n in enumerate(self.shape))
            self._guard('STTA capture contractions', self._one_sample_bytes+environments+6*largest)
            sample = self.stream.contract(z)
            if any(not bool(torch.isfinite(v).all()) for v in sample.psi+sample.omega):
                raise FloatingPointError('Nonfinite STTA direction sketch')
            sample_size = _bytes(sample.psi+sample.omega)
            if keep_ram:
                self.samples.append(sample)
                self.sample_bytes += sample_size
            else:
                self.samples.append(self._spill(sample))
            self.total_sample_bytes += sample_size
            self.stats['captures'] += 1
            self.stats['sample_bytes'] = self.sample_bytes
            self.stats['total_sample_bytes'] = self.total_sample_bytes
            self.stats['peak_storage_bytes'] = max(self.stats['peak_storage_bytes'], self.storage_bytes)
        except Exception:
            self.stats['failures'] += 1
            raise
        finally:
            self.stats['capture_seconds'] += time.perf_counter()-started

    def _spill(self, sample):
        started = time.perf_counter()
        try:
            if self._temporary is None:
                parent = self.cfg.get('_stta_spill_dir')
                if parent is not None:
                    parent = Path(parent).resolve()
                    parent.mkdir(parents=True, exist_ok=True)
                self._temporary = tempfile.TemporaryDirectory(prefix='tt-stta-', dir=parent)
                self._owned_directory = Path(self._temporary.name).resolve()
                self._owned_parent = self._owned_directory.parent
            required = int(self._one_sample_bytes*1.1)+64*1024**2
            free = shutil.disk_usage(self._owned_directory).free
            if free < required:
                raise OSError(f'STTA sample cache needs {required} free bytes; available {free}')
            path = self._owned_directory/f'sample_{len(self.samples):06d}.pt'
            torch.save(dict(omega=sample.omega, psi=sample.psi), path)
            self.stats['spilled_count'] += 1
            self.stats['disk_bytes'] += path.stat().st_size
            return path
        finally:
            self.stats['read_write_seconds'] += time.perf_counter()-started

    def _sample(self, index):
        entry = self.samples[index]
        if isinstance(entry, Sample):
            return entry
        started = time.perf_counter()
        try:
            payload = torch.load(entry, map_location='cpu', weights_only=True)
            self.stats['disk_bytes_read'] += entry.stat().st_size
            return Sample(omega=payload['omega'], psi=payload['psi'])
        finally:
            self.stats['read_write_seconds'] += time.perf_counter()-started

    def recover(self, weights, eps):
        started = time.perf_counter()
        try:
            if self._closed:
                raise RuntimeError('STTA solution store has been closed')
            weights = [float(v) for v in weights]
            if not weights or len(weights) > len(self.samples) or not all(math.isfinite(v) for v in weights):
                raise ValueError('Finite coefficients and a captured sketch per coefficient are required')
            if not math.isfinite(float(eps)) or eps < 0:
                raise ValueError('Final TT-round tolerance must be finite and nonnegative')
            # Source association: multiply each sample, then add in index order.
            # Only an accumulator and one component temporary are added to RSS.
            self._guard('STTA weighted sketch accumulation', 3*self._one_sample_bytes)
            first = self._sample(0)
            total = Sample([weights[0]*v for v in first.omega], [weights[0]*v for v in first.psi])
            del first
            for index, weight in enumerate(weights[1:], start=1):
                sample = self._sample(index)
                for k in range(len(total.omega)):
                    total.omega[k] = total.omega[k]+weight*sample.omega[k]
                for k in range(len(total.psi)):
                    total.psi[k] = total.psi[k]+weight*sample.psi[k]
                del sample
            yr,zr = self.stream.y_ranks,self.stream.z_ranks
            output_shapes = [(yr[k],n,yr[k+1]) for k,n in enumerate(self.shape)]
            output_bytes = 8*sum(math.prod(s) for s in output_shapes)
            local_work = 8*max(4*yr[k]*n*max(yr[k+1],zr[k+1])
                              +8*max(yr[k+1],zr[k+1])**2 for k,n in enumerate(self.shape))
            self._guard('STTA small pseudoinverse recovery', self._one_sample_bytes+2*output_bytes+local_work)
            recovered = source_core.stta_recover([total], [1.], yr, zr, self.shape)
            del total
            value = core.TTN(list(recovered.cores))
            del recovered
            self._guard('STTA final deterministic rank-cap round', round_workspace_bytes(value, rank_cap=self.rank_cap))
            result = self.rounder.round(value, eps)
            self.stats['recoveries'] += 1
            self.stats['max_output_rank'] = max(self.stats['max_output_rank'], max(result.ranks))
            return result
        except Exception:
            self.stats['failures'] += 1
            raise
        finally:
            self.stats['recovery_seconds'] += time.perf_counter()-started

    def close(self):
        """Remove only this instance's generated temporary cache directory."""
        if self._closed:
            return
        if self._temporary is not None:
            directory = Path(self._temporary.name).resolve()
            if directory != self._owned_directory or directory.parent != self._owned_parent or not directory.name.startswith('tt-stta-'):
                raise RuntimeError('Refusing cleanup outside the owned STTA cache directory')
            self._temporary.cleanup()
        self.samples.clear()
        self.sample_bytes = 0
        self.stream.y.clear()
        self.stream.z.clear()
        self.map_bytes = 0
        self._closed = True
        self.stats['closed'] = True
