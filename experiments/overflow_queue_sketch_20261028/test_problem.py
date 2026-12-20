"""Independent tiny-state checks of cascade routing and the TT operator."""
from __future__ import annotations

from itertools import product
import math

import numpy as np
from experiments.neumann_papertruncation_20261024.shared import core
import torch
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

from experiments.overflow_queue_sketch_20261028.problem import (
    apply_mpo, build_problem, make_manufactured_target)


def _dense_vector(tt):
    value = tt.cores[0][0]
    for next_core in tt.cores[1:]:
        value = torch.einsum("...a,aib->...ib", value, next_core)
    return value[..., 0].reshape(-1).numpy()


def _basis_vector(index, n, d):
    occupancy = np.unravel_index(index, (n,)*d)
    cores = []
    for k in occupancy:
        values = torch.zeros((1,n,1), dtype=torch.float64)
        values[0,int(k),0] = 1.
        cores.append(values)
    return core.TTN(cores)


def _direct_generator(n, arrivals, services, redirects):
    """Enumerate independent state events; this does not inspect MPO cores."""
    shape = (n,)*len(arrivals)
    size = n**len(arrivals)
    q = np.zeros((size,size), dtype=np.float64)
    for state in product(range(n), repeat=len(arrivals)):
        row = np.ravel_multi_index(state, shape)
        for i, rate in enumerate(arrivals):
            surviving_rate = rate
            destination = None
            for j in range(i, len(arrivals)):
                if state[j] < n-1:
                    destination = j
                    break
                surviving_rate *= redirects[j]
            if destination is not None:
                nxt = list(state)
                nxt[destination] += 1
                col = np.ravel_multi_index(nxt, shape)
                q[row,col] += surviving_rate
                q[row,row] -= surviving_rate
        for i, rate in enumerate(services):
            if state[i] > 0:
                nxt = list(state)
                nxt[i] -= 1
                col = np.ravel_multi_index(nxt, shape)
                q[row,col] += rate
                q[row,row] -= rate
    return q


def test_classical_overflow_small():
    n,d = 3,3
    p = build_problem(n=n,d=d,seed=17,reference_terms=2)
    acores = p["operator_cores"]
    assert tuple(g.shape for g in acores) == ((1,n,n,3),(3,n,n,3),(3,n,n,1))
    rates = p["metadata"]["parameters"]
    q = _direct_generator(n,rates["arrival_rates"],rates["service_rates"],
                          rates["overflow_probabilities"])
    # First two queues are full; arrival 1 reaches queue 3.
    s = (2,2,0)
    t = (2,2,1)
    assert abs(q[np.ravel_multi_index(s,(n,)*d),np.ravel_multi_index(t,(n,)*d)]
               -rates["arrival_rates"][0]-rates["arrival_rates"][1]-rates["arrival_rates"][2]) < 1e-12
    assert np.allclose(q.sum(axis=1),0,atol=1e-14)
    assert np.min(q-np.diag(np.diag(q)))>=0
    count,_ = connected_components(csr_matrix((q-np.diag(np.diag(q)))>0),directed=True,
                                    connection="strong")
    assert count==1
    assert np.linalg.matrix_rank(q)==n**d-1
    a = -q
    for j in range(n**d):
        got = _dense_vector(apply_mpo(acores,_basis_vector(j,n,d)))
        np.testing.assert_allclose(got,a[:,j],atol=1e-12,rtol=0)
    np.testing.assert_allclose(_dense_vector(p["action"](_basis_vector(0,n,d))),a[:,0],atol=1e-12)
    ones = core.TTN([torch.ones((1,n,1),dtype=torch.float64) for _ in range(d)])
    assert core.norm_tt(p["action"](ones))<1e-13
    assert math.isclose(p["metadata"]["operator_norm_lower_bound"],
                        np.max(np.abs(np.diag(a))),rel_tol=0,abs_tol=1e-12)
    target = make_manufactured_target((n,)*d,p["action"],seed=17,terms=2)
    b = _dense_vector(p["b"])
    x = _dense_vector(target)
    np.testing.assert_allclose(b-a@x,.1*np.ones(n**d)/math.sqrt(n**d),atol=1e-12,rtol=0)
    m=q.T.copy()
    m[-1,:]=1.
    rhs=np.zeros(n**d)
    rhs[-1]=1.
    pi=np.linalg.solve(m,rhs)
    nullprojector=np.outer(np.ones(n**d),pi)
    drazin=np.linalg.solve(a+nullprojector,b-nullprojector@b)
    np.testing.assert_allclose(drazin,x,atol=2e-12,rtol=1e-11)


def test_partial_redirect_small():
    p = build_problem(n=3,d=3,seed=18,reference_terms=1,
                      overflow_probabilities=[.5,.8,1.])
    rates=p["metadata"]["parameters"]
    q=_direct_generator(3,rates["arrival_rates"],rates["service_rates"],
                        rates["overflow_probabilities"])
    for j in range(3**3):
        np.testing.assert_allclose(_dense_vector(p["action"](_basis_vector(j,3,3))),
                                   -q[:,j],atol=1e-12,rtol=0)
