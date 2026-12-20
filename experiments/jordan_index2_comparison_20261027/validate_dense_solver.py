"""Small, independent numerical checks for the arbitrary-index dense baseline."""
from pathlib import Path
import importlib.util
import json
import tempfile

import numpy as np
import scipy.linalg as la

path = Path(__file__).with_name("dense_solver.py")
spec = importlib.util.spec_from_file_location("tested_dense_solver", path)
solver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solver)


def action_power(A, x, a):
    for _ in range(a):
        x = A @ x
    return x


def constructed_problem(a):
    n = 6
    B = np.zeros((n, n))
    for i in range(a-1):
        B[i, i+1] = .15
    B[a:, a:] = np.diag(np.linspace(.25, .85, n-a))
    L = np.diag([1., 2., 2., 1.])-np.diag(np.ones(3), 1)-np.diag(np.ones(3), -1)
    A = np.kron(B, np.eye(4))+np.kron(np.eye(n), L/4)
    rng = np.random.default_rng(2026+a)
    X = rng.normal(size=(n, 4))
    X -= X.mean(axis=1, keepdims=True)
    x = X.reshape(-1)
    x /= la.norm(x)
    q = np.zeros((n, 4))
    q[a-1, :] = .5
    b = A@x+.1*q.reshape(-1)
    return A, b, x


def run(mode, a, directory):
    A, b, exact = constructed_problem(a)
    norm_A = la.norm(A, 2)
    beta = la.norm(action_power(A, b, a))
    checkpoints = []

    def monitor(x, row):
        eta = la.norm(action_power(A, b-A@x, a))/(norm_A**(a+1)*la.norm(x)+beta)
        checkpoints.append(dict(k=row["correction_dimension"], eta=float(eta)))
        return eta < 1e-12

    config = dict(maxit=28, stop_tol=1e-13, max_seconds=30,
                  memory_reserve_mib=0, max_basis_bytes=b.nbytes if mode == "disk" else 1000000,
                  checkpoints=list(range(1, 29)), dense_basis_storage=mode,
                  dense_basis_directory=str(directory))
    x, history, summary = solver.solve(dict(b=b, action=lambda v:A@v, index=a), config,
                                       monitor=monitor)
    error = la.norm(x-exact)
    assert summary["status"] == "actual_accuracy_target", summary
    assert error < 2e-8, (a, mode, error)
    assert summary["setup_A_actions"] == a
    assert summary["A_vector_applications"] == summary["completed_arnoldi_steps"]+a
    if mode == "disk":
        assert summary["disk_basis_reads"] > 0
        assert not Path(summary["disk_basis_directory"]).exists()
        assert summary["peak_resident_basis_bytes"] == b.nbytes
    return x, checkpoints, summary, error


def main():
    results = []
    with tempfile.TemporaryDirectory(prefix="dense_dgmres_validation_") as directory:
        for a in (1, 2, 3):
            ram = run("ram", a, directory)
            disk = run("disk", a, directory)
            assert np.array_equal(ram[0], disk[0])
            assert ram[1] == disk[1]
            results.append(dict(index=a, final_error=ram[3],
                                arnoldi_steps=ram[2]["completed_arnoldi_steps"],
                                correction_dimension=ram[2]["returned_correction_dimension"],
                                disk_ram_bitwise_identical=True))

        # An invariant one-dimensional range must solve before the a-step warmup.
        for a in (1, 2, 3):
            A = np.zeros((a+1, a+1))
            for i in range(a-1):
                A[i,i+1] = 1.
            A[-1,-1] = 2.
            xstar = np.eye(a+1)[-1]
            b = A@xstar + .1*np.eye(a+1)[a-1]
            x, _, summary = solver.solve(dict(b=b,action=lambda v:A@v,index=a),
                dict(maxit=5, stop_tol=1e-13, memory_reserve_mib=0,
                     checkpoints=[1], max_seconds=30))
            assert la.norm(x-xstar) < 1e-14
            assert summary["completed_arnoldi_steps"] == 1
            assert summary["returned_correction_dimension"] == 1

        # Independently check the H-chain against exact powers on an Arnoldi basis.
        rng = np.random.default_rng(66)
        A = rng.normal(size=(16,16)) / 4
        V = np.zeros((16, 12))
        H = np.zeros((12,11))
        V[:,0] = rng.normal(size=16)
        V[:,0] /= la.norm(V[:,0])
        for j in range(11):
            w = A@V[:,j]
            for _ in range(2):
                h = V[:,:j+1].T@w
                H[:j+1,j] += h
                w -= V[:,:j+1]@h
            H[j+1,j] = la.norm(w)
            V[:,j+1] = w/H[j+1,j]
        for a in (1,2,3):
            k = 5
            residual = la.norm(action_power(A,V[:,:k],a+1)
                -V[:,:k+a+1]@solver.hessenberg_product(H,k,a))
            assert residual < 1e-12, (a,residual)
    print(json.dumps(dict(status="PASS", cases=results,
                          early_breakdown="PASS", hessenberg_power_identity="PASS"), indent=2))


if __name__ == "__main__":
    main()
