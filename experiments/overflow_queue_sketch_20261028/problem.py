"""The classical cascaded overflow queue as a rank-three MPO.

Each of d queues holds 0,...,n-1 customers.  An external arrival to queue i
enters the first nonfull queue j >= i, if one exists.  Services occur at unit
or configured rates.  Q is the *row* generator and A = -Q, so A*ones = 0.

The routing and six-queue default rates follow Kressner--Macedo (2014), Sec.
4.1.  Their capacity is 10; this experiment uses capacity 11 for n=12.
No global matrix or global vector is assembled by build_problem.
"""
from __future__ import annotations

import math
from typing import Sequence

from experiments.neumann_papertruncation_20261024.shared import core, torch


def _rates(d: int, arrival_start: float, arrival_end: float,
           service_rate: float, arrival_rates, service_rates, overflow_probabilities,
           overflow_probability: float):
    if arrival_rates is None:
        arrivals = [float(arrival_start) + (float(arrival_end)-float(arrival_start))*i/(d-1)
                    for i in range(d)]
    else:
        arrivals = [float(v) for v in arrival_rates]
    services = ([float(service_rate)]*d if service_rates is None
                else [float(v) for v in service_rates])
    redirects = ([float(overflow_probability)]*d if overflow_probabilities is None
                 else [float(v) for v in overflow_probabilities])
    if len(arrivals) != d or len(services) != d or len(redirects) != d:
        raise ValueError("Each queue needs one arrival, service, and redirect rate")
    if any(not math.isfinite(v) or v <= 0 for v in arrivals+services):
        raise ValueError("Arrival and service rates must be finite and positive")
    if any(not math.isfinite(v) or v < 0 or v > 1 for v in redirects):
        raise ValueError("Overflow redirect probabilities must lie in [0,1]")
    return arrivals, services, redirects


def local_matrices(n: int):
    """Row-generator birth, death and full-state indicator matrices."""
    up = torch.zeros((n, n), dtype=torch.float64)
    down = torch.zeros((n, n), dtype=torch.float64)
    for k in range(n-1):
        up[k, k+1] = 1.
        up[k, k] = -1.
    for k in range(1, n):
        down[k, k-1] = 1.
        down[k, k] = -1.
    full = torch.zeros((n, n), dtype=torch.float64)
    full[n-1, n-1] = 1.
    return torch.eye(n, dtype=torch.float64), up, down, full


def operator_cores(n: int, arrivals: Sequence[float], services: Sequence[float],
                   redirects: Sequence[float]):
    """Return A=-Q in (left-bond,out,in,right-bond) convention, ranks <=3.

    Expansion of the three-state automaton gives
      Q = sum_i H_i + sum_{i<j} lambda_i prod_{m=i}^{j-1}(theta_m F_m) B_j,
    with H_i=lambda_i B_i + mu_i D_i.  A full queue contributes no
    B_i-transition; it sends the arrival onward along the F-channel.
    """
    d = len(arrivals)
    if d < 2 or len(services) != d or len(redirects) != d or n < 3:
        raise ValueError("Need d>=2, n>=3, and one rate per queue")
    eye, birth, death, full = local_matrices(n)
    cores = []
    for i in range(d):
        h = float(arrivals[i])*birth + float(services[i])*death
        t = float(redirects[i])*full
        if i == 0:
            g = torch.zeros((1, n, n, 3), dtype=torch.float64)
            g[0, :, :, 0] = eye
            g[0, :, :, 1] = float(arrivals[i])*t
            g[0, :, :, 2] = h
        elif i == d-1:
            g = torch.zeros((3, n, n, 1), dtype=torch.float64)
            g[0, :, :, 0] = h
            g[1, :, :, 0] = birth
            g[2, :, :, 0] = eye
        else:
            g = torch.zeros((3, n, n, 3), dtype=torch.float64)
            g[0, :, :, 0] = eye
            g[0, :, :, 1] = float(arrivals[i])*t
            g[0, :, :, 2] = h
            g[1, :, :, 1] = t
            g[1, :, :, 2] = birth
            g[2, :, :, 2] = eye
        cores.append(g.contiguous())
    # A = -Q.  Multiply only the first MPO core, preserving all TT ranks.
    cores[0] = -cores[0]
    return tuple(cores)


def apply_mpo(operator, x):
    """Exact MPO--TT product; no rounding or global dense allocation."""
    if len(operator) != x.d or tuple(int(g.shape[2]) for g in operator) != x.shape:
        raise ValueError("Operator and TT vector physical dimensions disagree")
    result = []
    for h, g in zip(operator, x.cores):
        z = torch.einsum("aijb,cjd->acibd", h, g)
        result.append(z.reshape(h.shape[0]*g.shape[0], h.shape[1],
                                h.shape[3]*g.shape[2]))
    return core.TTN(result)


def make_manufactured_target(shape, action, seed=2026, terms=3):
    """Return a known range-space Drazin target, for constructing b only."""
    if terms < 1 or seed < 0:
        raise ValueError("A nonnegative seed and positive terms are required")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    ranks = (1,)+tuple(int(terms) for _ in range(len(shape)-1))+(1,)
    y = core.gaussian_tt(tuple(shape), ranks, gen)
    yn = core.norm_tt(y)
    if not math.isfinite(yn) or yn <= 0:
        raise FloatingPointError("Manufacturing direction has zero or nonfinite norm")
    y = core.scale_left(y, 1./yn)
    target = action(y)
    target_norm = core.norm_tt(target)
    if not math.isfinite(target_norm) or target_norm <= 0:
        raise FloatingPointError("Manufactured range-space direction vanished")
    return core.scale_left(target, 1./target_norm)


def build_problem(n=12, d=6, seed=2026, reference_terms=3,
                  null_component=.1, arrival_start=1.2, arrival_end=.7,
                  service_rate=1., overflow_probability=1., arrival_rates=None,
                  service_rates=None, overflow_probabilities=None):
    """Build the inconsistent index-one Drazin problem using only TT/MPO cores.

    The return value deliberately excludes the manufactured target and q.
    Workers receive only b and A; no known solution is available to stopping.
    """
    for label, value in (("n", n), ("d", d), ("seed", seed),
                         ("reference_terms", reference_terms)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{label} must be an integer")
    if n < 3 or d < 2 or seed < 0 or reference_terms < 1:
        raise ValueError("Require n>=3, d>=2, seed>=0, reference_terms>=1")
    contamination = float(null_component)
    if not math.isfinite(contamination) or contamination == 0:
        raise ValueError("Require a finite, nonzero null_component")
    arrivals, services, redirects = _rates(
        d, arrival_start, arrival_end, service_rate, arrival_rates,
        service_rates, overflow_probabilities, overflow_probability)
    shape = (int(n),)*int(d)
    operator = operator_cores(n, arrivals, services, redirects)

    def action(x):
        return apply_mpo(operator, x)

    target = make_manufactured_target(shape, action, seed, reference_terms)
    q = core.TTN([torch.full((1,n,1), 1/math.sqrt(n), dtype=torch.float64)
                  for _ in range(d)])
    b = core.add_tt(action(target), core.scale_left(q, contamination))

    # Each source arrival changes at most one queue.  Maximal total exit rate
    # is sum(lambda_i+mu_i), attained at any state with every local count
    # strictly between 0 and n-1.  Since |a_jj| <= ||A||_2, this is a
    # rigorous spectral-norm lower bound, not an estimate of its exact value.
    norm_lower = float(sum(arrivals)+sum(services))
    metadata = dict(
        family="overflow_queue", case="classical_cascaded_overflow",
        shape=list(shape), N=n**d, n=n, d=d, capacity=n-1, index=1,
        symmetric=False, generator_convention="Q row generator; A=-Q and A*1=0",
        cascade="arrival at a full queue tries later queues until first nonfull; otherwise leaves",
        parameters=dict(n=n, d=d, seed=seed, reference_terms=reference_terms,
                        null_component=contamination, arrival_rates=arrivals,
                        service_rates=services, overflow_probabilities=redirects),
        problem_seed=seed, operator="negative of classical cascade-overflow row generator",
        operator_ranks=[int(g.shape[3]) for g in operator[:-1]],
        operator_norm_lower_bound=norm_lower,
        operator_norm_lower_bound_definition="max_j |A_jj| = sum_i(lambda_i+mu_i) <= ||A||_2",
        rhs="b=A*x_star+null_component*q; x_star=A*y/||A*y||, q=1/sqrt(N)*1",
        reference="x_star is manufactured only during staging and is omitted from the result",
        reference_use="RHS construction only; no solver or monitor access",
        primary_metric="||A(b-Ax)||_2/||Ab||_2",
        backward_error_upper_bound_definition="||A(b-Ax)||_2/(L_A^2||x||_2+||Ab||_2), L_A<=||A||_2",
        zero_initial_guess=True, transformed_rhs_nonzero=True,
        model_reference="Kressner and Macedo (2014), Low-rank tensor methods for communicating Markov processes, Section 4.1",
        model_reference_url="https://www.epfl.ch/labs/mathicse/wp-content/uploads/2018/10/17.2014_DK-FM.pdf",
        source_capacity=10, capacity_change_note="n=12 uses capacity 11; source paper used 10",
        global_matrix_formed=False, global_vector_formed=False, dense_global_objects=False)
    return dict(shape=shape, b=b, action=action, operator_cores=operator,
                index=1, metadata=metadata)
