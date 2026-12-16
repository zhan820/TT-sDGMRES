"""Positive exponential-sum inverse on the Neumann range, in TT format.

The singular constant mode is explicitly excluded.  Every exponential is a
Kronecker product of one-dimensional Neumann heat operators, applied by
orthonormal DCT-II transforms along TT physical indices.  No dense local
matrix exponential and no global vector or matrix are formed.

Ordered sums can use the source's fixed-rank STTA or deterministic TT-round.
The former is not a certified tolerance-controlled approximation.  The resulting implementation
is an adaptation of exponential-sum right preconditioning to singular
Neumann systems, rather than the original Dirichlet experiment verbatim.
"""
from __future__ import annotations

import math
import time

from scipy.fft import dct, idct

from experiments.neumann_papertruncation_20261024.shared import core, torch, np, add_tt, STTA, Sample


def source_sinc_quadrature(lambda_min, lambda_max, q=8):
    """Original sinc coefficients, scaled using only the positive spectrum.

    eta=pi/sqrt(q), beta=exp(k*eta), alpha=eta*beta are the source
    coefficients.  tau=2/(beta_max*lambda_min) for q=8, and 4/(...) for
    q=12, prevents truncating the slowest nonzero Neumann heat mode too early.
    """
    lower, upper, q = float(lambda_min), float(lambda_max), int(q)
    if not (0 < lower <= upper) or q not in (8, 12):
        raise ValueError("Source-scaled design supports positive spectrum and q=8 or 12")
    h = math.pi/math.sqrt(q)
    beta = np.exp(np.arange(q, -q-1, -1, dtype=np.float64)*h)
    tail_factor = 2. if q == 8 else 4.
    scale = tail_factor/(float(beta[0])*lower)
    nodes, weights = scale*beta, scale*h*beta
    sample = np.geomspace(lower, upper, 8193)
    approximate = (np.exp(-sample[:, None]*nodes[None, :])*weights).sum(axis=1)
    defect = float(np.max(np.abs(sample*approximate-1.)))
    return nodes, weights, dict(formula="source sinc coefficients t=tau*exp(k*eta),w=tau*eta*exp(k*eta)",
        q=q, terms=2*q+1, eta=h, tau=scale, tail_factor=tail_factor,
        tau_rule="tail_factor/(exp(q*eta)*lambda_min_positive)",
        lambda_min=lower, lambda_max=upper, scalar_grid_points=len(sample),
        scalar_grid_max_defect=defect,
        certificate="numerical scalar grid check; no uniform spectral error certificate")


def logarithmic_quadrature(lambda_min, lambda_max, tolerance=1e-3):
    """Discretize 1/lambda = integral exp(-lambda*t) dt using t=exp(z).

    The positive weights are h*exp(j*h).  Tail cutoffs use the known spectral
    interval, not the RHS or reference solution.  A dense scalar log-grid is
    an additional numerical design check, not a proof over every real lambda.
    """
    lower, upper, tolerance = map(float, (lambda_min, lambda_max, tolerance))
    if not (0 < lower <= upper and 0 < tolerance < .1):
        raise ValueError("Require 0<lambda_min<=lambda_max and 0<tolerance<0.1")
    h = min(1., math.pi**2/math.log(16./tolerance))
    sample = np.geomspace(lower, upper, 8193)
    for attempt in range(12):
        first = math.floor(math.log(tolerance/(8*upper))/h)
        last = math.ceil(math.log(math.log(8./tolerance)/lower)/h)
        indices = np.arange(first, last+1, dtype=np.float64)
        nodes = np.exp(h*indices)
        weights = h*nodes
        approximate = (np.exp(-sample[:, None]*nodes[None, :])*weights).sum(axis=1)
        defect = float(np.max(np.abs(sample*approximate-1.)))
        if defect <= tolerance:
            return nodes, weights, dict(
                formula="1/lambda=int_0^infinity exp(-lambda*t)dt; t=exp(z)",
                lambda_min=lower, lambda_max=upper, requested_spectral_defect=tolerance,
                scalar_grid_max_defect=defect, scalar_grid_points=len(sample),
                terms=len(nodes), h=h, first_index=first, last_index=last,
                lower_tail_relative_bound=upper*float(nodes[0]),
                upper_tail_relative_bound=math.exp(-lower*float(nodes[-1])),
                certificate="sampled spectral check plus analytic continuous integral tail bounds; no discretization certificate")
        h *= .8
    raise RuntimeError("Could not find a scalar exponential-sum design")


def _nbytes(x):
    return sum(c.numel()*c.element_size() for c in x.cores)


class NeumannExponentialSum:
    """Approximate A^D by sum_j w_j exp(-t_j*A)(I-q*q^T).

    ``problem`` is read only for shape, diffusion, and the two exact spectral
    bounds.  In particular, no reference solution or RHS is read.  Application
    costs and setup costs are recorded separately in ``statistics()``.
    """

    def __init__(self, problem, *, nodes=None, weights=None, q=8,
                 summation="source_stta", seed=2,
                 spectral_tolerance=1e-3, round_tolerance=1e-12, guard=None):
        begun = time.perf_counter()
        self.shape = tuple(problem["shape"])
        if len(set(self.shape)) != 1 or len(self.shape) < 2:
            raise ValueError("This Neumann benchmark requires equal local modes and d>=2")
        metadata = problem["metadata"]
        if metadata.get("family") != "neumann" or not metadata.get("symmetric"):
            raise ValueError("Require the symmetric path-Neumann benchmark")
        self.guard = guard
        if summation not in ("source_stta", "deterministic"):
            raise ValueError("summation must be source_stta or deterministic")
        self.summation = summation
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed))
        self.round_tolerance = float(round_tolerance)
        if not 0 < self.round_tolerance < .1:
            raise ValueError("Positive compression tolerance below 0.1 required")
        if (nodes is None) != (weights is None):
            raise ValueError("Supply both exponential nodes and weights")
        if nodes is None:
            if q is None:
                nodes, weights, info = logarithmic_quadrature(
                    metadata["smallest_positive_eigenvalue"],
                    metadata["operator_spectral_norm"], spectral_tolerance)
            else:
                nodes, weights, info = source_sinc_quadrature(
                    metadata["smallest_positive_eigenvalue"],
                    metadata["operator_spectral_norm"], q)
        else:
            nodes, weights = np.asarray(nodes, dtype=np.float64), np.asarray(weights, dtype=np.float64)
            info = dict(formula="externally supplied positive exponential sum", terms=len(nodes))
        self.nodes, self.weights = np.array(nodes, copy=True), np.array(weights, copy=True)
        if (self.nodes.ndim != 1 or self.nodes.shape != self.weights.shape
                or not len(self.nodes) or not np.isfinite(self.nodes).all()
                or not np.isfinite(self.weights).all() or np.any(self.nodes <= 0)
                or np.any(self.weights <= 0)):
            raise ValueError("Finite positive one-dimensional nodes and matching weights required")
        n, dimension = self.shape[0], len(self.shape)
        diffusion = float(metadata["parameters"]["diffusion"])
        local_eigenvalues = diffusion/dimension*np.sin(np.pi*np.arange(n)/(2*n))**2
        self._check("exponential_filter_setup", len(self.nodes)*n*8)
        self.filters = [torch.from_numpy(np.exp(-node*local_eigenvalues).copy())
                        for node in self.nodes]
        self.zero_mode = core.TTN([torch.nn.functional.one_hot(
            torch.tensor(0), num_classes=n).to(torch.float64).reshape(1, n, 1)
            for n in self.shape])
        self.quadrature = info
        self.setup_seconds = time.perf_counter()-begun
        self.calls = self.round_calls = 0
        self.apply_seconds = self.transform_seconds = self.round_seconds = 0.
        self.peak_input_rank = self.peak_output_rank = self.peak_sum_rank = 1
        self.last = None

    def _check(self, phase, amount):
        if self.guard:
            self.guard(phase, int(amount))

    def _round(self, x, tolerance):
        self._check("exponential_sum_round", 5*_nbytes(x))
        begun = time.perf_counter()
        y = core.round_tt(x, tolerance)
        self.round_seconds += time.perf_counter()-begun
        self.round_calls += 1
        return y

    @staticmethod
    def _zero_value(x):
        value = x.cores[0][:, 0, :]
        for g in x.cores[1:]:
            value = value @ g[:, 0, :]
        return float(value[0, 0])

    def _project_frequency(self, x):
        coefficient = self._zero_value(x)
        return x if coefficient == 0 else add_tt(x, core.scale_left(self.zero_mode, -coefficient))

    def __call__(self, x, tol=None):
        if x.shape != self.shape or x.device.type != "cpu":
            raise ValueError("Preconditioner requires matching CPU TT shape")
        begun = time.perf_counter()
        tolerance = self.round_tolerance if tol is None else float(tol)
        if not 0 < tolerance < .1:
            raise ValueError("Compression tolerance must lie in (0,0.1)")
        self._check("exponential_DCT_buffers", 4*_nbytes(x))
        transformed_at = time.perf_counter()
        frequency = core.TTN([torch.from_numpy(dct(c.detach().numpy(), type=2, axis=1,
            norm="ortho", workers=1).copy()) for c in x.cores])
        self.transform_seconds += time.perf_counter()-transformed_at
        frequency = self._project_frequency(frequency)
        # The constant mode is removed before the quadrature.  It is removed
        # again after rounding so its large formal inverse coefficient cannot
        # contaminate the final candidate through accumulated roundoff.
        projected_norm = core.norm_tt(frequency)
        if projected_norm == 0:
            result = core.zero_tt(self.shape)
        elif self.summation == "source_stta":
            target = 2*max(x.ranks)+len(self.shape)
            yr, zr = (1, *([target]*(x.d-1)), 1), (1, *([target+20]*(x.d-1)), 1)
            map_bytes = 8*sum((yr[k]*yr[k+1]+zr[k]*zr[k+1])*n
                              for k, n in enumerate(self.shape))
            sample_bytes = 8*(sum(yr[k]*n*zr[k+1] for k, n in enumerate(self.shape))
                              +sum(yr[k+1]*zr[k+1] for k in range(x.d-1)))
            self._check("exponential_source_STTA", map_bytes+4*sample_bytes+4*_nbytes(frequency))
            stream = STTA(self.shape, target, self.generator)
            total = None
            for weight, diagonal in zip(self.weights, self.filters):
                term = core.TTN([c*diagonal[None, :, None] for c in frequency.cores])
                sample = stream.contract(term)
                if total is None:
                    total = Sample([float(weight)*v for v in sample.omega],
                                   [float(weight)*v for v in sample.psi])
                else:
                    for k in range(x.d):
                        total.psi[k] = total.psi[k]+float(weight)*sample.psi[k]
                    for k in range(x.d-1):
                        total.omega[k] = total.omega[k]+float(weight)*sample.omega[k]
            recovered = core.stta_recover([total], [1.], stream.y_ranks, stream.z_ranks, self.shape)
            self.peak_sum_rank = max(self.peak_sum_rank, max(recovered.ranks))
            recovered = self._project_frequency(self._round(recovered, tolerance))
            transformed_at = time.perf_counter()
            result = core.TTN([torch.from_numpy(idct(c.detach().numpy(), type=2, axis=1,
                norm="ortho", workers=1).copy()) for c in recovered.cores])
            self.transform_seconds += time.perf_counter()-transformed_at
        else:
            total = None
            local_tolerance = tolerance/(4*len(self.nodes))
            for weight, diagonal in zip(self.weights, self.filters):
                term = core.TTN([c*diagonal[None, :, None] for c in frequency.cores])
                term.cores[0] = float(weight)*term.cores[0]
                if total is None:
                    total = self._round(term, local_tolerance)
                else:
                    estimate = 8*sum(
                        (a.shape[0]+b.shape[0]) * a.shape[1] * (a.shape[2]+b.shape[2])
                        for a, b in zip(total.cores, term.cores))
                    self._check("exponential_sum_add", 5*estimate)
                    total = add_tt(total, term)
                    self.peak_sum_rank = max(self.peak_sum_rank, max(total.ranks))
                    total = self._round(total, local_tolerance)
            total = self._project_frequency(self._round(total, tolerance/4))
            transformed_at = time.perf_counter()
            result = core.TTN([torch.from_numpy(idct(c.detach().numpy(), type=2, axis=1,
                norm="ortho", workers=1).copy()) for c in total.cores])
            self.transform_seconds += time.perf_counter()-transformed_at
        elapsed = time.perf_counter()-begun
        self.calls += 1
        self.apply_seconds += elapsed
        self.peak_input_rank = max(self.peak_input_rank, max(x.ranks))
        self.peak_output_rank = max(self.peak_output_rank, max(result.ranks))
        self.last = dict(seconds=elapsed, input_rank=max(x.ranks), output_rank=max(result.ranks),
                         compression_tolerance=tolerance)
        return result

    def statistics(self):
        return dict(kind="positive exponential-sum right preconditioner on range(A)",
            zero_mode="B*q=0; frequency zero coefficient explicitly projected",
            evaluation="orthonormal local DCT-II, diagonal heat factors, inverse DCT-II",
            summation=self.summation,
            compression="source STTA rank=2*input_rank+d, oversampling20 then ordinary TT-round" if self.summation=="source_stta" else "ordered deterministic TT sums and ordinary TT-round; no hard rank cap",
            compression_tolerance_is_STTA_error_certificate=False if self.summation=="source_stta" else None,
            setup_seconds=self.setup_seconds, apply_seconds=self.apply_seconds,
            calls=self.calls, round_calls=self.round_calls,
            round_seconds=self.round_seconds, transform_seconds=self.transform_seconds,
            peak_input_rank=self.peak_input_rank, peak_output_rank=self.peak_output_rank,
            peak_sum_rank=self.peak_sum_rank, filter_bytes=sum(v.numel()*v.element_size() for v in self.filters),
            nodes=self.nodes.tolist(), weights=self.weights.tolist(), quadrature=self.quadrature,
            reference_used=False, dense_global_objects=False)
