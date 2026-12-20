# TT-sDGMRES for one linear system

[Download the solver ZIP](https://github.com/zhan820/TT-sDGMRES/raw/main/solver/tt_sdgmres.zip) · [Main iteration](_solver.py) · [TT example](example.py) · [Tests](../tests/test_tt_sdgmres.py)

Use this package to approximate the Drazin-inverse solution $x_D=A^D b$ of a real linear system. It starts at zero. The default matrix index is **1**. Pass `index=0` for a nonsingular matrix or specify the known higher index. The solver does not estimate the index.

## Install and run

Use Python 3.9 or newer with NumPy and a suitable CPU or CUDA build of PyTorch. To install only this package from GitHub, run

```sh
python -m pip install https://github.com/zhan820/TT-sDGMRES/raw/main/solver/tt_sdgmres.zip
python -m tt_sdgmres.example
```

Alternatively, extract the ZIP and run `python -m pip install .` in the folder containing `pyproject.toml`. All examples and tests use small inputs. Importing the package starts no experiments.

```python
from tt_sdgmres import tt_sdgmres
from tt_sdgmres.example import neumann

A, b = neumann()   # 3 × 3 × 3 grid with Neumann boundary conditions
x, info = tt_sdgmres(A, b, tol=1e-8)
print(info["status"], info["iterations"], info["residual"])
print([tuple(c.shape) for c in x])
```

For a small dense check you can also pass a square matrix and a flat vector.

```python
import numpy as np
from tt_sdgmres import tt_sdgmres

A = np.diag([2., 3., 0.])
b = np.array([2., 6., 1.])
x, info = tt_sdgmres(A, b, tol=1e-8)
np.testing.assert_allclose(x, [1., 2., 0.], atol=1e-10)
```

The third entry of $b$ lies in the nullspace. The transformed residual can vanish even though $b-Ax$ is nonzero.

## Supply your own TT cores

Pass two tuples or lists of real NumPy arrays or PyTorch tensors. The first and last boundary ranks must be 1, and neighboring ranks must agree. Each matrix mode must be square.

| Input | Shape at site i |
| --- | --- |
| Matrix core `A[i]` | `(left_operator_rank, n_i, n_i, right_operator_rank)`, output mode first |
| Vector core `b[i]` | `(left_vector_rank, n_i, right_vector_rank)` |
| Solution core `x[i]` | `(left_solution_rank, n_i, right_solution_rank)` |

The returned tuple follows the backend of `b`. All calculations use float64. For CUDA, put all cores on the same CUDA device, for example `A, b = neumann(device="cuda")`. Small least-squares problems run on the CPU. Dense input uses a single mode and returns a flat vector. Supply TT cores for large problems.

## Choose settings

| Keyword | Default | Meaning |
| --- | --- | --- |
| `index` | `1` | Known Drazin index $a$ |
| `tol` | `1e-8` | Target for both relative residuals |
| `maxiter` | `300` | Maximum correction steps in one unrestarted solve |
| `sketch` | `"btts"` | Block Tensor-Train Sketch or `"krp"` for row-wise Gaussian Khatri–Rao sampling |
| `rows` | `480` | Rows in each of the two independent fixed sketches |
| `block_rank` | `None` | BTTS block size. Defaults to the largest divisor of `rows` at most 8 and at most the ambient dimension |
| `candidate_size` | `16` | Directions sampled for orthogonalization. Set to 0 for all candidates, or use at least 2 |
| `select` | `4` | Maximum number of directions retained from those candidates |
| `rank_cap` | `200` | Maximum internal rank of each rounded update and reconstruction |
| `round_tol` | `None` | Relative rounding tolerance. Defaults to `min(tol, 1e-8)` |
| `check_every` | `10` | True residual check interval. Use 1 for every step |
| `seed` | `0` | Seed for private sampling streams |

For example, use `tt_sdgmres(A, b, index=2, sketch="krp", check_every=1)` for an index-two system. Choose enough rows to resolve the working subspace. Small row counts can produce misleading sketch residuals.

## Interpret the result

Always check `info["converged"]`. Possible statuses are `converged`, `iteration_limit` and `basis_breakdown`. The last two return the last checked iterate. `info["history"]` lists the actual checks, including the initial value and the returned iterate.

- `info["residual"]` is $\|A^a(b-Ax)\|_2/\|A^a b\|_2$ for the reconstructed solution. Its evaluation uses untruncated products and a TT QR norm. If the computed denominator is zero, the solver returns zero at step 0 and records residual zero by convention.
- `info["sketch_residual"]` is the relative residual in the small least-squares problem before reconstruction. Both residuals must meet `tol`. The transformed residual cannot detect error components in the generalized nullspace.
- `info["iterations"]` counts correction steps. `info["selected"]` lists zero-based basis indices retained at each attempted extension.
- `info["basis_rounding"]` and `info["solution_rounding"]` report separate histories. `basis_expansions` counts sample extensions and `forced_splits` counts rank-capped splits that failed the rounding test.

The direct sketch contracts $S A^{a+1}v_j$ through the operator cores. No full vector or matrix is assembled for TT input. Intermediate bond sizes can grow with powers of the operator rank. Near cancellation in a redundant TT representation can make a theoretically zero transformed right-hand side appear nonzero in floating-point arithmetic.

## Relation to the paper

This package extracts the fixed-sketch, direct-construction method from the [paper implementation](https://github.com/zhan820/TT-sDGMRES/blob/main/solver/sources/suite_solver.py#L119). It uses independent main and selection sketches, sampled incomplete orthogonalization, and separate history-based randomized rounders for basis generation and reconstruction. It runs one solver per call.

The portable implementation accepts arbitrary square MPO cores, uses PyTorch's CPU SVD least-squares driver for both small problems, and retains the full local column space when numerical cancellation defeats validation at a natural rank limit. For the exact measurement setup and archived timings use the [experiment guide](https://github.com/zhan820/TT-sDGMRES/tree/main/solver).

From the extracted directory run `python -m unittest discover -s tests -v` for the CPU checks. Distributed under the [MIT license](../LICENSE).
