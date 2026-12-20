"""三种方法共享的默认设置；各 cases/*.py 可以分别覆盖这些参数。"""

METHODS = ("tt_dgmres", "sketched_standard", "accelerated")
ABLATION_METHODS = ("ell1_standard", "ell1_adaptive")
SUPPORTED_METHODS = METHODS + ABLATION_METHODS
METHOD_LABELS = {
    "tt_dgmres": "TT-DGMRES",
    "sketched_standard": "TT-sDGMRES + standard TT-round",
    "accelerated": "Accelerated TT-sDGMRES + adaptive round",
    "ell1_standard": "TT-sDGMRES, ell=1 + standard TT-round",
    "ell1_adaptive": "TT-sDGMRES, ell=1 + adaptive round",
}

DEFAULT_SOLVER = {
    "max_iterations": 60,             # 草图法累计步数；普通法论文m修正维数，至多m+a次Arnoldi
    "cycle_length": 40,               # 加速版本每个周期最多保留的方向数
    "tolerance": 1e-8,                # 小最小二乘残差的相对停止阈值
    "basis_round_tolerance": 1e-10,    # 每次基向量截断容差
    "image_round_tolerance": None,    # 普通版算子像/图像QR容差；None沿用基截断容差
    "update_round_tolerance": 1e-10,   # 每次解更新截断容差
    "sketch_rows": 128,               # 外层 TTStack 草图行数
    "auxiliary_rows": 128,            # 独立基条件监测草图行数
    "sketch_block_rank": 8,
    "sketch_workspace_bytes": 64 * 1024**2,
    "seed": 20261023,
    "white_threshold": 1e4,
    "restart_threshold": 1e6,
    "max_restarts": 4,
    "rescue_after_restarts": 2,
    "rescue_directions": 4,
    "initial_block": 8,               # 改良自适应截断的初始采样列数
    "increment": 8,
    "validation_samples": 16,
    "safety_factor": 0.5,
    "max_tt_rank": 1000,              # 三方法每次向量截断的硬上限；达上限则保留并记录容差缺口
    "adaptive_max_rank": None,        # 可选更小的随机截断上限，与max_tt_rank取较小值
    "max_basis_bytes": 512 * 1024**2,
    "power_cache_bytes": 256 * 1024**2,
    "reuse_operator_power": True,      # 仅加速版本使用；预算不足时退回精确链式收缩
    "power_cache_expected_uses": None, # None用max_iterations估计L；这是预期上限而非保证
    "power_cache_probe_repeats": 3,     # 首个实际基方向的两路径计时，中位数代入式(3.16)
    "breakdown_relative_tolerance": 64 * 2.220446049250313e-16,
    "diagnostic_power_budget_bytes": 256 * 1024**2,
    "diagnostic_backend": "auto",      # 仅离线评估；小规模展开向量、矩阵保持MPO
    "diagnostic_dense_max_entries": 4_000_000,
    "diagnostic_dense_budget_bytes": 512 * 1024**2,
    "max_seconds": 300.0,             # 求解器软时间预算，不含离线诊断
}
