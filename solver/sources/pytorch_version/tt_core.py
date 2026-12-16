"""PyTorch float64 tensor-train algebra for the existing TT-DGMRES experiment.

The compatible public API is ``TTN`` and the ``ttn_*`` functions below.  All
stored cores, contractions, QR factorizations, and SVDs use PyTorch.  ``dense``
and ``ttn_from_dense`` are explicit conversion utilities; no other operation
expands a TT into its full physical tensor.

New array/list inputs use CPU by default.  Call ``configure_tt(device='cuda')``
before constructing problems to select an available accelerator.  Existing
tensor inputs retain their device unless ``device=`` is specified.  Operations
require matching devices and preserve their operands' device.  ``TTN.to``
returns an independent copy.  Only real float64 is supported, preserving the
original experiment's precision.  Scalar diagnostics return Python floats;
adaptive rank selection is intended for numerical solvers, not differentiable
training.  In particular, this module makes no end-to-end autograd guarantee.
"""

from __future__ import annotations

import math
import operator

try:
    from . import runtime_setup as _runtime_setup
except ImportError:
    import runtime_setup as _runtime_setup

import torch


_TT_DEVICE = torch.device("cpu")
_TT_DTYPE = torch.float64
TT_COMBINE_VERSION = 4  # Full-QR restoration; reject cached dimension-only code.
TT_FAST_KERNEL_VERSION = 1  # Explicit returned norms; no persistent gauge tags.

__all__ = [
    "TTN", "TT_COMBINE_VERSION", "TT_FAST_KERNEL_VERSION", "configure_tt", "get_tt_device", "get_tt_dtype", "as_tt_tensor",
    "ttn_inner", "ttn_add", "ttn_add_scaled", "ttn_linear_combination", "ttn_from_dense",
    "ttn_apply_mode_matrix", "ttn_apply_A", "ttn_apply_A_with_norm", "ttn_zero_mean_projection",
    "ttn_norm", "ttn_round", "ttn_round_with_norm", "ttn_axpy", "ttn_combine", "ttn_combine_reference",
]


def get_tt_device():
    """Return the device configured for newly converted array/list inputs."""
    return _TT_DEVICE


def get_tt_dtype():
    """Return this experiment's double-precision core dtype."""
    return _TT_DTYPE


def _validate_tt_dtype(dtype):
    dtype = _TT_DTYPE if dtype is None else dtype
    if dtype != torch.float64:
        raise TypeError("当前 TT 实验只支持实数 torch.float64，以保持原数值精度。")
    return dtype


def configure_tt(device="cpu", dtype=torch.float64):
    """Select defaults for future inputs; existing TT objects are unchanged.

    An unavailable device raises PyTorch's normal allocation error immediately.
    This does not change PyTorch's process-wide default dtype or default device.
    """
    global _TT_DEVICE, _TT_DTYPE
    dtype = _validate_tt_dtype(dtype)
    device = torch.device(device)
    probe = torch.empty(0, dtype=dtype, device=device)
    _TT_DEVICE, _TT_DTYPE = probe.device, dtype
    return {"device": str(_TT_DEVICE), "dtype": str(_TT_DTYPE)}


def as_tt_tensor(value, *, device=None, dtype=None, copy=False):
    """Convert a real core/matrix to float64 without any NumPy computation.

    Tensor inputs retain their current device by default; non-tensor inputs use
    the configured device.  ``copy=True`` guarantees separate tensor storage.
    """
    dtype = _validate_tt_dtype(dtype)
    if isinstance(value, torch.Tensor):
        if value.is_complex():
            raise TypeError("当前 TT 核运算仅支持实数 float64。")
        tensor = value.to(device=value.device if device is None else device,
                          dtype=dtype)
    else:
        target = _TT_DEVICE if device is None else torch.device(device)
        # Inspect the inferred type before conversion so complex input is not
        # silently reduced to its real part.  This performs no NumPy algebra.
        tensor = torch.as_tensor(value, device=target)
        if tensor.is_complex():
            raise TypeError("当前 TT 核运算仅支持实数 float64。")
        # Convert from the original input, not an inferred float32 temporary:
        # Python float lists otherwise lose digits before becoming float64.
        tensor = torch.as_tensor(value, dtype=dtype, device=target)
    return tensor.clone() if copy else tensor


def _validate_cores(cores):
    if not cores:
        raise ValueError("TT 至少需要一个核。")
    previous_rank = 1
    device = cores[0].device
    for core in cores:
        if (core.ndim != 3 or min(core.shape) < 1
                or core.shape[0] != previous_rank):
            raise ValueError("TT 核尺寸或相邻连接秩不一致。")
        if core.device != device or core.dtype != torch.float64:
            raise ValueError("同一个 TT 的所有核心必须使用相同设备和 float64。")
        previous_rank = core.shape[2]
    if previous_rank != 1:
        raise ValueError("最后一个 TT 核的右边界秩必须为 1。")


class TTN:
    """TT cores of shape ``(r_left, n_mode, r_right)`` with boundary ranks 1.

    Compatible with ``TTN([numpy_core, ...])`` from the original problem
    generator.  Construction accepts existing tensor storage; use ``copy`` or
    ``to`` when an independent tensor copy is required.  Arithmetic methods
    never modify their input cores.
    """

    def __init__(self, cores, *, device=None, dtype=None):
        cores = list(cores)
        if device is None:
            tensor_devices = {g.device for g in cores if isinstance(g, torch.Tensor)}
            if len(tensor_devices) > 1:
                raise ValueError("TT 核设备不一致；请显式指定目标 device。")
            device = next(iter(tensor_devices), _TT_DEVICE)
        self.cores = [as_tt_tensor(g, device=device, dtype=dtype) for g in cores]
        _validate_cores(self.cores)

    @property
    def d(self):
        return len(self.cores)

    @property
    def shape(self):
        return tuple(int(g.shape[1]) for g in self.cores)

    @property
    def ranks(self):
        """Internal TT ranks, excluding the two fixed boundary ranks."""
        return tuple(int(g.shape[2]) for g in self.cores[:-1])

    @property
    def storage(self):
        """Number of stored core elements, matching the original metric."""
        return int(sum(g.numel() for g in self.cores))

    @property
    def device(self):
        return self.cores[0].device

    @property
    def dtype(self):
        return self.cores[0].dtype

    def copy(self):
        return TTN([g.clone() for g in self.cores])

    def to(self, device=None, dtype=None):
        """Return independent cores on ``device`` (float64 only)."""
        target = self.device if device is None else device
        return TTN([as_tt_tensor(g, device=target, dtype=dtype, copy=True)
                    for g in self.cores])

    def scaled(self, alpha):
        ans = self.copy()
        ans.cores[0] = ans.cores[0] * float(alpha)
        return ans

    def norm(self):
        return ttn_norm(self)

    def dense(self):
        """Explicitly reconstruct a full torch.Tensor for small references."""
        arr = self.cores[0][0, :, :]
        for core in self.cores[1:]:
            arr = torch.tensordot(arr, core, dims=([-1], [0]))
        return arr.squeeze(-1).clone()


def _check_pair(a, b, operation):
    if a.shape != b.shape:
        raise ValueError(f"TT {operation}要求两个张量形状一致。")
    if a.device != b.device or a.dtype != b.dtype:
        raise ValueError(f"TT {operation}要求相同设备和 dtype；可先调用 .to()。")


def ttn_inner(a: TTN, b: TTN) -> float:
    """Contract only paired cores and a rank-by-rank environment."""
    _check_pair(a, b, "内积")
    env = a.cores[0].new_ones((1, 1))
    for ga, gb in zip(a.cores, b.cores):
        # Explicit pairwise order avoids an optional einsum-path dependency.
        work = torch.einsum("ab,aic->bic", env, ga)
        env = torch.einsum("bic,bid->cd", work, gb)
    return float(env[0, 0].item())


def ttn_add(a: TTN, b: TTN) -> TTN:
    """Exact TT sum by boundary concatenation and middle block diagonals."""
    _check_pair(a, b, "加法")
    if a.d == 1:
        return TTN([a.cores[0] + b.cores[0]])
    cores = [torch.cat((a.cores[0], b.cores[0]), dim=2)]
    for ga, gb in zip(a.cores[1:-1], b.cores[1:-1]):
        ra0, n, ra1 = ga.shape
        rb0, _, rb1 = gb.shape
        core = ga.new_zeros((ra0 + rb0, n, ra1 + rb1))
        core[:ra0, :, :ra1] = ga
        core[ra0:, :, ra1:] = gb
        cores.append(core)
    cores.append(torch.cat((a.cores[-1], b.cores[-1]), dim=0))
    return TTN(cores)


def ttn_add_scaled(a: TTN, b: TTN, alpha) -> TTN:
    """Exact ``a + alpha*b`` without a separately copied/scaled TT operand.

    The coefficient multiplies only the first block core, exactly as in
    ``ttn_add(a, b.scaled(alpha))``.  Remaining blocks are copied directly into
    the sum's fresh storage.  Inputs remain independent of the result.  Even
    ``alpha=0`` retains the same block-addition structure; callers that already
    skip an exact-zero coefficient may keep that policy explicitly.
    """
    _check_pair(a, b, "scaled addition")
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise FloatingPointError("TT scaled-addition coefficients must be finite.")
    if a.d == 1:
        return TTN([a.cores[0] + b.cores[0] * alpha])
    cores = [torch.cat((a.cores[0], b.cores[0] * alpha), dim=2)]
    for ga, gb in zip(a.cores[1:-1], b.cores[1:-1]):
        ra0, n, ra1 = ga.shape
        rb0, _, rb1 = gb.shape
        core = ga.new_zeros((ra0 + rb0, n, ra1 + rb1))
        core[:ra0, :, :ra1] = ga
        core[ra0:, :, ra1:] = gb
        cores.append(core)
    cores.append(torch.cat((a.cores[-1], b.cores[-1]), dim=0))
    return TTN(cores)


def ttn_linear_combination(vectors, coefficients):
    """Form the original uncompressed linear combination through TT sums."""
    vectors, coefficients = list(vectors), list(coefficients)
    if not vectors or len(vectors) != len(coefficients):
        raise ValueError("线性组合需要非空且数量一致的向量与系数。")
    for vector in vectors[1:]:
        _check_pair(vectors[0], vector, "线性组合")
    ans = vectors[0].scaled(coefficients[0])
    for vector, coefficient in zip(vectors[1:], coefficients[1:]):
        if float(coefficient) != 0.0:
            ans = ttn_add(ans, vector.scaled(coefficient))
    return ans


def _validate_eps(eps):
    eps = float(eps)
    if not math.isfinite(eps) or not 0.0 <= eps < 1.0:
        raise ValueError("TT 舍入容差须满足 0 <= eps < 1。")
    return eps


def _stable_norm(tensor):
    """Scale before sum-of-squares to avoid avoidable over/underflow."""
    magnitudes = tensor.abs().reshape(-1)
    scale = magnitudes.amax()
    if not bool(torch.isfinite(scale).item()):
        return float(scale.item())
    if bool((scale == 0).item()):
        return 0.0
    return float((scale * torch.linalg.vector_norm(magnitudes / scale)).item())


def _ttn_tail_rank(singular_values, threshold):
    """Smallest positive rank within the discarded-tail Frobenius budget.

    Positive budgets are compared in log space: logcumsumexp avoids overflow
    from squaring large singular values and underflow for tiny positive tails.
    A zero budget discards exact zeros only, as in the original core round.
    """
    count = singular_values.numel()
    if count == 0:
        raise ValueError("局部 SVD 未返回奇异值。")
    threshold = float(threshold)
    if threshold < 0 or math.isnan(threshold):
        raise ValueError("局部截断阈值必须非负。")
    if threshold == 0.0:
        nonzero = torch.nonzero(singular_values != 0, as_tuple=False)
        return max(1, int(nonzero[-1, 0].item()) + 1) if nonzero.numel() else 1
    log_squared = 2.0 * torch.log(singular_values.flip(0))
    log_tail = 0.5 * torch.logcumsumexp(log_squared, dim=0).flip(0)
    admissible = torch.nonzero(log_tail[1:] <= math.log(threshold), as_tuple=False)
    return int(admissible[0, 0].item()) + 1 if admissible.numel() else count


def _choose_rank(s, threshold):
    """Original TT-SVD convention: zero tolerance retains all SVD columns."""
    return s.numel() if float(threshold) <= 0.0 else _ttn_tail_rank(s, threshold)


def ttn_from_dense(array, eps=1e-12, *, device=None, dtype=None) -> TTN:
    """Explicit dense-to-TT conversion by left-to-right PyTorch TT-SVD."""
    eps = _validate_eps(eps)
    array = as_tt_tensor(array, device=device, dtype=dtype, copy=True)
    if array.ndim < 1 or min(array.shape) < 1:
        raise ValueError("TTN 至少需要一个非空 mode。")
    if not bool(torch.isfinite(array).all().item()):
        raise FloatingPointError("TT-SVD 的输入必须有限。")
    shape, d = tuple(array.shape), array.ndim
    if d == 1:
        return TTN([array.reshape(1, shape[0], 1)])
    total_norm = _stable_norm(array)
    if not math.isfinite(total_norm):
        raise FloatingPointError("TT-SVD 输入的范数超出 float64 可表示范围。")
    if total_norm == 0.0:
        return _ttn_zero(shape, device=array.device)
    threshold = eps * total_norm / math.sqrt(d - 1)
    cores, rprev, work = [], 1, array
    for k in range(d - 1):
        matrix = work.reshape(rprev * shape[k], -1)
        U, singular_values, Vh = torch.linalg.svd(matrix, full_matrices=False)
        rnew = _choose_rank(singular_values, threshold)
        cores.append(U[:, :rnew].reshape(rprev, shape[k], rnew).clone())
        work = singular_values[:rnew, None] * Vh[:rnew, :]
        rprev = rnew
    cores.append(work.reshape(rprev, shape[-1], 1))
    return TTN(cores)


def ttn_apply_mode_matrix(x: TTN, matrix, mode: int) -> TTN:
    mode = operator.index(mode)
    if not -x.d <= mode < x.d:
        raise IndexError("矩阵作用的 mode 超出 TT 的维数。")
    matrix = as_tt_tensor(matrix, device=x.device)
    if matrix.ndim != 2 or matrix.shape[1] != x.shape[mode] or matrix.shape[0] < 1:
        raise ValueError("mode 矩阵的列数必须等于对应物理维大小。")
    ans = x.copy()
    ans.cores[mode] = torch.einsum("ij,ajb->aib", matrix, x.cores[mode])
    return ans


def _ttn_apply_A_unrounded(x: TTN, problem: dict) -> TTN:
    """Build fresh rank-two Kronecker-sum product cores, without rounding."""
    if x.d != int(problem["d"]):
        raise ValueError("TT 核数量与问题维数不一致。")
    matrix = as_tt_tensor(problem["L_scaled"], device=x.device)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or any(n != matrix.shape[1] for n in x.shape)):
        raise ValueError("L_scaled 必须是匹配所有物理维大小的方阵。")
    cores = []
    for mode, core in enumerate(x.cores):
        acted = torch.einsum("ij,ajb->aib", matrix, core)
        if x.d == 1:
            result_core = acted
        elif mode == 0:
            result_core = torch.cat((acted, core), dim=2)
        elif mode == x.d - 1:
            result_core = torch.cat((core, acted), dim=0)
        else:
            top = torch.cat((core, torch.zeros_like(core)), dim=2)
            bottom = torch.cat((acted, core), dim=2)
            result_core = torch.cat((top, bottom), dim=0)
        cores.append(result_core)
    return TTN(cores)


def ttn_apply_A(x: TTN, problem: dict, round_eps=None) -> TTN:
    """Apply the original Kronecker-sum Laplacian using rank-two operator cores."""
    result = _ttn_apply_A_unrounded(x, problem)
    return result if round_eps is None else ttn_round(result, round_eps)


def ttn_apply_A_with_norm(x: TTN, problem: dict, round_eps):
    """Return ``(round(A*x), norm)`` without a second QR just for its norm.

    ``round_eps`` is required and cannot be ``None``: unrounded operator
    products need not be canonical.  Fresh product cores are transferred to
    the owned-workspace round, avoiding another full-core clone.  The norm is
    measured at the returned tensor's right-orthogonal center and is not a
    persistent property or a claim about any later-mutated TT.
    """
    if round_eps is None:
        raise ValueError("ttn_apply_A_with_norm requires an explicit rounding tolerance.")
    round_eps = _validate_eps(round_eps)
    result = _ttn_apply_A_unrounded(x, problem)
    return _ttn_round_owned(result.cores, result.shape, round_eps, device=result.device)


def ttn_zero_mean_projection(x: TTN, q0: TTN):
    """Remove the component along the supplied unit constant tensor q0."""
    coefficient = ttn_inner(q0, x)
    return ttn_add(x, q0.scaled(-coefficient)), abs(coefficient)


def _ttn_copy_cores64(x):
    """Validate and clone local float64 cores for QR/SVD workspaces."""
    _validate_cores(x.cores)
    return [core.clone() for core in x.cores]


def _ttn_zero(shape, *, device=None, dtype=None):
    """Rank-one zero tensor on the configured or explicitly supplied device."""
    dtype = _validate_tt_dtype(dtype)
    device = _TT_DEVICE if device is None else device
    return TTN([torch.zeros((1, int(n), 1), dtype=dtype, device=device) for n in shape])


def _ttn_left_qr(cores):
    """Left orthogonalize cloned cores, transferring R only to the next core."""
    for k in range(len(cores) - 1):
        left_rank, mode_size, right_rank = cores[k].shape
        matrix = cores[k].reshape(left_rank * mode_size, right_rank)
        Q, R = torch.linalg.qr(matrix, mode="reduced")
        cores[k] = Q.reshape(left_rank, mode_size, Q.shape[1])
        cores[k + 1] = torch.tensordot(R, cores[k + 1], dims=([1], [0]))
    return cores


def ttn_norm(x):
    """Core-only norm via left QR; nonfinite input or failed QR gives NaN."""
    cores = _ttn_copy_cores64(x)
    if any(not bool(torch.isfinite(core).all().item()) for core in cores):
        return float("nan")
    try:
        cores = _ttn_left_qr(cores)
    except torch.linalg.LinAlgError:
        return float("nan")
    return _stable_norm(cores[-1])


def _ttn_round_owned(cores, shape, eps, *, device):
    """Consume exclusively owned workspace cores and return ``(TT, norm)``.

    This private helper replaces entries of ``cores`` and may transfer their
    storage into its result.  The caller must not pass input cores, borrowed
    views, or storage it still needs.  Public ``ttn_round`` clones inputs first;
    newly constructed block sums/operator products may opt in to this helper.
    Both orthogonalization sweeps and all original truncation thresholds stay
    unchanged.  No persistent, potentially stale canonical-form flag is used.
    """
    eps = _validate_eps(eps)
    _validate_cores(cores)
    shape = tuple(shape)
    device = torch.device(device)
    if shape != tuple(int(core.shape[1]) for core in cores) or cores[0].device != device:
        raise ValueError("Owned TT rounding shape/device must match the workspace cores.")
    if any(not bool(torch.isfinite(core).all().item()) for core in cores):
        raise FloatingPointError("TT 舍入的输入核必须有限。")
    cores = _ttn_left_qr(cores)
    return _ttn_truncate_left_canonical_owned(cores, shape, eps, device=device)


def _ttn_truncate_left_canonical_owned(cores, shape, eps, *, device):
    """Right-SVD half sweep on owned, fully left-orthogonalized finite cores.

    The caller must have completed a genuine left orthogonalization and input
    finite checks, not merely checked matrix dimensions.  This private entry
    lets a structured sum supply its own complete QR work without repeating
    it.  Shape validation is not a numerical orthogonality certificate.  The
    round threshold and right sweep match the standard full round exactly.
    """
    eps = _validate_eps(eps)
    _validate_cores(cores)
    shape = tuple(shape)
    device = torch.device(device)
    if shape != tuple(int(core.shape[1]) for core in cores) or cores[0].device != device:
        raise ValueError("Owned TT truncation shape/device must match its canonical cores.")
    if len(cores) == 1:
        return TTN(cores), _stable_norm(cores[0])
    total_norm = _stable_norm(cores[-1])
    if not math.isfinite(total_norm):
        raise FloatingPointError("TT 核包含非有限量或正交化发生溢出。")
    if total_norm == 0.0:
        return _ttn_zero(shape, device=device), 0.0
    threshold = eps * total_norm / math.sqrt(len(cores) - 1)
    for k in range(len(cores) - 1, 0, -1):
        left_rank, mode_size, right_rank = cores[k].shape
        matrix = cores[k].reshape(left_rank, mode_size * right_rank)
        U, singular_values, Vh = torch.linalg.svd(matrix, full_matrices=False)
        new_rank = _ttn_tail_rank(singular_values, threshold)
        cores[k] = Vh[:new_rank, :].reshape(new_rank, mode_size, right_rank).clone()
        transfer = U[:, :new_rank] * singular_values[:new_rank][None, :]
        cores[k - 1] = torch.tensordot(cores[k - 1], transfer, dims=([2], [0]))
    return TTN(cores), _stable_norm(cores[0])


def ttn_round_with_norm(x, eps=1e-12):
    """Return ``(rounded_TT, norm)`` from the original complete QR/SVD round.

    After the right SVD sweep, cores 1 through d-1 are right-orthogonal, so the
    norm is the stable Frobenius norm of core 0.  No additional QR is required.
    This norm belongs to the returned TT at this instant; addition, projection,
    operator application, or arbitrary core edits can destroy that gauge.
    First-core scaling preserves the gauge but changes the norm.  The result
    and its cores are independent of the input, exactly as with ``ttn_round``.
    Floating-point norms need not be bitwise equal to a fresh QR-based norm.
    """
    eps = _validate_eps(eps)
    cores = _ttn_copy_cores64(x)
    return _ttn_round_owned(cores, x.shape, eps, device=x.device)


def ttn_round(x, eps=1e-12):
    """Left QR / right truncated SVD using only local TT-core unfoldings.

    Each SVD gets the absolute tail budget ``eps*||x||/sqrt(d-1)``.  Orthogonal
    discarded components give the original relative Frobenius-error bound in
    exact arithmetic, with floating-point error in addition.  The input is
    unchanged.  A zero tolerance only removes exact zero singular values and
    redundant matrix dimensions; it is not a fixed machine-precision cutoff.
    Use ``ttn_round_with_norm`` when its immediate norm is also needed.
    """
    return ttn_round_with_norm(x, eps)[0]


def ttn_axpy(y, x, alpha, eps=None):
    """Exact block-core y + alpha*x, followed by at most one requested round."""
    _check_pair(y, x, "axpy")
    alpha = float(alpha)
    if not math.isfinite(alpha):
        raise FloatingPointError("TT axpy 的系数必须有限。")
    result = y.copy() if alpha == 0.0 else ttn_add_scaled(y, x, alpha)
    return result if eps is None else ttn_round(result, eps)


def ttn_combine_reference(vectors, coeffs, eps=None):
    """Original combination path, retained for accuracy/performance comparisons.

    Every intermediate sum uses a complete zero-tolerance QR/SVD round.  The
    optional final round is unchanged from the original implementation.
    """
    vectors, coeffs = list(vectors), list(coeffs)
    if not vectors or len(vectors) != len(coeffs):
        raise ValueError("线性组合需要非空且数量一致的向量与系数。")
    for vector in vectors[1:]:
        _check_pair(vectors[0], vector, "线性组合")
    result = None
    for vector, coefficient in zip(vectors, coeffs):
        coefficient = float(coefficient)
        if not math.isfinite(coefficient):
            raise FloatingPointError("TT 线性组合的系数必须有限。")
        if coefficient == 0.0:
            continue
        term = vector.scaled(coefficient)
        result = term if result is None else ttn_round(ttn_add(result, term), 0.0)
    if result is None:
        result = _ttn_zero(vectors[0].shape, device=vectors[0].device)
    return result if eps is None else ttn_round(result, eps)


def _ttn_compact_qr(x):
    """Compact redundant matrix dimensions by two QR sweeps without truncation.

    This operates on local cores only.  Unlike zero-tolerance SVD rounding it
    does not inspect singular values or remove exact local numerical zeros.
    Both sweeps preserve the represented tensor in exact arithmetic.  Floating
    point cores and ranks need not match the reference QR/SVD representation.
    """
    cores = _ttn_copy_cores64(x)
    if any(not bool(torch.isfinite(core).all().item()) for core in cores):
        raise FloatingPointError("TT QR 压紧的输入核必须有限。")
    if len(cores) == 1:
        return TTN(cores)
    cores = _ttn_left_qr(cores)
    total_norm = _stable_norm(cores[-1])
    if not math.isfinite(total_norm):
        raise FloatingPointError("TT 核包含非有限量或正交化发生溢出。")
    if total_norm == 0.0:
        return _ttn_zero(x.shape, device=x.device)

    for k in range(len(cores) - 1, 0, -1):
        left_rank, mode_size, right_rank = cores[k].shape
        matrix = cores[k].reshape(left_rank, mode_size * right_rank)
        # matrix.T = Q R, hence matrix = R.T Q.T.  Q.T becomes the
        # right-orthogonal core; R.T is absorbed only into its left neighbour.
        Q, R = torch.linalg.qr(matrix.mT, mode="reduced")
        new_rank = Q.shape[1]
        cores[k] = Q.mT.reshape(new_rank, mode_size, right_rank).clone()
        cores[k - 1] = torch.tensordot(cores[k - 1], R.mT, dims=([2], [0]))
    return TTN(cores)


def ttn_combine(vectors, coeffs, eps=None, *, strategy="qr"):
    """Combine in core space using complete two-sided QR after every addition.

    ``strategy='qr'`` restores the earlier full-QR path.  It does not skip QR
    when local dimensions already fit, and the last addition is compacted even
    when a final ``ttn_round`` follows.  ``strategy='full_qr'`` is a compatible
    alias for the same path; ``strategy='reference'`` uses zero-tolerance SVD
    rounding at each addition.  No nonzero intermediate tolerance is introduced.

    ``eps=None`` omits only the final round; ``eps=0`` requests a final
    zero-tolerance SVD round; positive ``eps`` keeps the final relative budget.
    All strategies preserve the mathematical linear combination but may differ
    in floating-point values, internal ranks and canonical form.  No strategy
    expands a full physical tensor or modifies its inputs.
    """
    if strategy == "reference":
        return ttn_combine_reference(vectors, coeffs, eps)
    if strategy not in ("qr", "full_qr"):
        raise ValueError("TT 线性组合 strategy 只能是 'qr'、'full_qr' 或 'reference'。")
    vectors, coeffs = list(vectors), list(coeffs)
    if not vectors or len(vectors) != len(coeffs):
        raise ValueError("线性组合需要非空且数量一致的向量与系数。")
    for vector in vectors[1:]:
        _check_pair(vectors[0], vector, "线性组合")
    result = None
    for vector, coefficient in zip(vectors, coeffs):
        coefficient = float(coefficient)
        if not math.isfinite(coefficient):
            raise FloatingPointError("TT 线性组合的系数必须有限。")
        if coefficient == 0.0:
            continue
        term = vector.scaled(coefficient)
        result = term if result is None else _ttn_compact_qr(ttn_add(result, term))
    if result is None:
        result = _ttn_zero(vectors[0].shape, device=vectors[0].device)
    return result if eps is None else ttn_round(result, eps)
