"""Independent, matrix-free diagnostics for the Jordan--Neumann experiment."""
from __future__ import annotations

import math
from experiments.five_case_comparison_20261023.backend import np
from experiments.five_case_comparison_20261023.metrics import dense_vector


class Evaluator:
    """Expand diagnostic vectors only; no global matrix or solver reference."""
    def __init__(self, problem):
        self.shape = tuple(problem["shape"])
        self.index = int(problem["index"])
        params = problem["metadata"]["parameters"]
        n, d = self.shape[0], len(self.shape)
        self.head = np.zeros((n, n))
        self.head[np.arange(self.index-1), np.arange(1, self.index)] = params["jordan_strength"]
        if n > self.index:
            self.head[self.index:, self.index:] = np.diag(np.linspace(params["tail_min"], params["tail_max"], n-self.index))
        self.scale = 1./(4*(d-1))
        # Spatial eigenvalues contain both 0 and cos(pi/(2n))**2. Convexity
        # of the spectral norm makes the maximum occur at one endpoint.
        endpoint = math.cos(math.pi/(2*n))**2
        self.norm_A = max(np.linalg.norm(self.head, 2), np.linalg.norm(self.head+endpoint*np.eye(n), 2))
        self.b = dense_vector(problem["b"]).numpy().copy()
        c = self.b
        for _ in range(self.index):
            c = self.action(c)
        self.norm_c = float(np.linalg.norm(c.reshape(-1)))
        self.metadata = dict(
            metric="eta_D = norm(A^a(b-Ax))/(norm(A,2)^(a+1)*norm(x)+norm(A^a b))",
            relative_residual="rho_D = norm(A^a(b-Ax))/norm(A^a b)",
            norm_A=float(self.norm_A), transformed_rhs_norm=self.norm_c,
            diagnostic_vectors_expanded=True, global_matrix_formed=False,
            reference_solution_used=False,
            note="eta_D follows the previous experiments' scaling; it is not a Drazin forward error")

    def action(self, x):
        result = (self.head @ x.reshape(self.shape[0], -1)).reshape(self.shape)
        for axis in range(1, len(self.shape)):
            lower, upper = [slice(None)]*len(self.shape), [slice(None)]*len(self.shape)
            lower[axis], upper[axis] = slice(None, -1), slice(1, None)
            lower, upper = tuple(lower), tuple(upper)
            difference = (x[lower]-x[upper])*self.scale
            result[lower] += difference
            result[upper] -= difference
        return result

    def __call__(self, candidate, row=None):
        x = dense_vector(candidate).numpy()
        norm_x = float(np.linalg.norm(x.reshape(-1)))
        spatial_axes = tuple(range(1, len(self.shape)))
        coefficients = x.sum(axis=spatial_axes)/math.sqrt(math.prod(self.shape[1:]))
        leakage = float(np.linalg.norm(coefficients[:self.index]))
        residual = self.b-self.action(x)
        for _ in range(self.index):
            residual = self.action(residual)
        norm_r = float(np.linalg.norm(residual.reshape(-1)))
        return dict(backward_error=norm_r/(self.norm_A**(self.index+1)*norm_x+self.norm_c),
                    transformed_relative_residual=norm_r/self.norm_c,
                    transformed_residual_norm=norm_r, solution_norm=norm_x,
                    generalized_nullspace_component=leakage,
                    relative_generalized_nullspace_component=leakage/max(norm_x, np.finfo(float).tiny))
