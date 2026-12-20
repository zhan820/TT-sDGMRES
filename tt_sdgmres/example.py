"""Small three-mode Neumann problem. Run with python -m tt_sdgmres.example."""

import torch

from tt_sdgmres import tt_sdgmres


def neumann(n=3, device="cpu"):
    """L ⊗ I ⊗ I + I ⊗ L ⊗ I + I ⊗ I ⊗ L, with b = e1 ⊗ e1 ⊗ e1."""
    eye = torch.eye(n, dtype=torch.float64, device=device)
    difference = eye[1:] - eye[:-1]
    L = difference.T @ difference
    # MPO cores are (left rank, output mode, input mode, right rank).
    first = torch.stack((L, eye), dim=-1).unsqueeze(0)
    middle = eye.new_zeros(2, n, n, 2)
    middle[0, :, :, 0] = eye
    middle[1, :, :, 0] = L
    middle[1, :, :, 1] = eye
    last = torch.stack((eye, L), dim=0).unsqueeze(-1)
    A = (first, middle, last)
    b = (eye[0].reshape(1, n, 1),) * 3
    return A, b


if __name__ == "__main__":
    A, b = neumann()
    x, info = tt_sdgmres(A, b, tol=1e-8)
    print("Status:", info["status"])
    print("Correction steps:", info["iterations"])
    print("Relative transformed residual:", info["residual"])
    print("TT core shapes:", [tuple(core.shape) for core in x])
    if not info["converged"]:
        raise SystemExit("The requested tolerance was not reached.")
