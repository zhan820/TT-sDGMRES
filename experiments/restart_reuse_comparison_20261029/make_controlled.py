from pathlib import Path

folder=Path(__file__).resolve().parent
text=(folder/'original_solver_snapshot.py').read_text(encoding='utf-8')
def replace(old,new):
    global text
    if old not in text: raise RuntimeError('Missing source anchor: '+old[:90])
    text=text.replace(old,new)

start=text.index('"""'); end=text.index('"""',start+3)+3
text='''"""Isolated four-arm restart/operator-reuse comparison.

Adapted from the frozen five-case solver snapshot beside this file. All arms
use ell=1 and the same deterministic TT-round and sequential solution update.
Only restart/monitoring and exact Kronecker-sum power reuse are switched.
Whitening and direction selection are disabled. Diagnostic observations never
affect stopping; their reconstruction and evaluation costs are excluded and
reported. All actual updates, setup/probes, and restart work are included.
"""'''+text[end:]
replace('from .backend import (','from experiments.five_case_comparison_20261023.backend import (')
replace('from .stability_controls import IncrementalSketchQR, choose_operator_cache','from experiments.five_case_comparison_20261023.stability_controls import IncrementalSketchQR, choose_operator_cache\nfrom experiments.adaptive_ttstack_20261027.solver import fused_operator_chain as apply_operator_chain')
replace('METHODS = ("tt_dgmres", "sketched_standard", "accelerated")\nSUPPORTED_METHODS = METHODS + ("ell1_standard", "ell1_adaptive")','METHODS = ("plain", "reuse_only", "restart_only", "restart_reuse")\nSUPPORTED_METHODS = METHODS')
replace('    if method == "tt_dgmres":\n        from .hessenberg_baseline import solve_baseline\n        return solve_baseline(problem, config, observer)\n','')
replace('    white_threshold = float(config.get("white_threshold", 1e4))','    white_threshold = math.inf  # Whitening is disabled in every arm.')
replace('    rescue_after = int(config.get("rescue_after_restarts", 2))','    rescue_after = maxit + 1  # Direction selection is disabled in every arm.')
replace('    if restart_threshold < white_threshold:\n        raise ValueError("restart_threshold must not be below white_threshold")\n','')
replace('    accelerated = method == "accelerated"\n    plain_ell1 = method in ("ell1_standard", "ell1_adaptive")\n    local_orthogonalization = accelerated or plain_ell1','    accelerated = method in ("restart_only", "restart_reuse")\n    reuse_enabled = method in ("reuse_only", "restart_reuse")\n    plain_ell1 = not accelerated\n    local_orthogonalization = True')
replace('    round_kind = "adaptive" if method in ("accelerated", "ell1_adaptive") else "deterministic"','    round_kind = "deterministic"')
replace('    power_cache_status = "disabled_for_plain_ell1" if plain_ell1 else "disabled_for_baseline"','    power_cache_status = "not_requested"')
replace('        if purpose != "restart":','        if True:  # All actual/diagnostic updates use identical ordered TT-round.')
replace('        if accelerated and bool(config.get("reuse_operator_power", True)):','        if reuse_enabled:')
replace('                power_candidate = mpo_power(A, a + 1, int(config.get("power_cache_bytes", 256 * 1024**2)))','                power_candidate = exact_kronsum_power(A, a + 1, int(config.get("power_cache_bytes", 256 * 1024**2)))')
replace('        elif accelerated:\n            power_cache_status = "direct_chain_disabled_by_config"','        else:\n            power_cache_status = "not_requested"')
replace('                power_cache_status = "exact_cached_MPO"','                power_cache_status = "exact_cached_kronsum_MPO"')
replace('        while iteration < maxit:','        emit(solution, dict(iteration=0, algorithm_seconds=0.0, cycle=0, cycle_iteration=0,\n                            ls_relative_residual=1.0, completed_restarts=0, events=[], initial=True))\n\n        while iteration < maxit:')
replace('                    candidate = reconstruct(xbase, basis, y, iteration)','                    due = final or restart_requested or iteration % int(config.get("monitor_every", 8)) == 0 or iteration == 1\n                    candidate = reconstruct(xbase, basis, y, iteration) if due else None')
replace('                           update_rounding=last_reconstruction_audit)','                           update_rounding=last_reconstruction_audit if candidate is not None else {},\n                           diagnostic_checkpoint=candidate is not None)')
replace('assembly="fused_adaptive_sum_round"','assembly="sequential_TT_round"')
replace('                   attempted_iterations=iteration, returned_iteration=returned_iteration,','                   attempted_iterations=iteration, returned_iteration=returned_iteration,')
replace('summary = dict(method=method, status=status, error=error, iterations=len(history),','summary = dict(method=method, status=status, error=error, iterations=iteration,')
# Replace inherited profile with explicit independent arm controls.
mark=text.index('    if plain_ell1:\n        summary.update(')
text=text[:mark]+'''    summary.update(
        algorithm_profile="controlled_restart_operator_reuse",
        orthogonalization_window=1, rounding_kind="deterministic",
        condition_monitoring=accelerated, restarting_enabled=accelerated,
        whitening_enabled=False, direction_rescue_enabled=False,
        operator_reuse_requested=reuse_enabled,
        operator_reuse_enabled=power_cache is not None,
        effective_cycle_length=cycle_length if accelerated else maxit,
        monitor_every=int(config.get("monitor_every", 8)),
        timing_policy="all setup/cache probes, monitored QR, restarts, final updates charged; diagnostic-only checkpoint reconstruction and observer excluded")
    return dict(summary=summary, history=history, solution=solution)
'''

# Exact upper-automaton validation and power construction. No global matrix.
point=text.index('\ndef _field(')
helper='''
def exact_kronsum_power(operator, exponent, budget=256*1024**2):
    """Exact cumulative-degree MPO for a validated upper rank-two sum.

    Source states have first core [I,M], middle [[I,M],[0,I]], last
    [M,I]^T. The output sums all degree-p multinomial terms with bond p+1.
    Unsupported MPO layouts are rejected rather than approximated.
    """
    p = int(exponent)
    if p != exponent or p < 1 or len(operator) < 2:
        raise ValueError("Require integer exponent >=1 and order >=2")
    locals_ = []
    for mu, h in enumerate(operator):
        n = h.shape[1]
        wanted = (1 if mu == 0 else 2, n, n, 1 if mu == len(operator)-1 else 2)
        if tuple(h.shape) != wanted or h.dtype != torch.float64 or h.device.type != "cpu":
            raise ValueError("Unsupported canonical Kronecker-sum MPO")
        eye = torch.eye(n, dtype=h.dtype)
        expected = torch.zeros_like(h)
        if mu == 0:
            matrix = h[0, :, :, 1]
            expected[0, :, :, 0], expected[0, :, :, 1] = eye, matrix
        elif mu == len(operator)-1:
            matrix = h[0, :, :, 0]
            expected[0, :, :, 0], expected[1, :, :, 0] = matrix, eye
        else:
            matrix = h[0, :, :, 1]
            expected[0, :, :, 0], expected[1, :, :, 1] = eye, eye
            expected[0, :, :, 1] = matrix
        if not torch.equal(h, expected) or not bool(torch.isfinite(h).all()):
            raise ValueError("Unsupported canonical Kronecker-sum blocks")
        locals_.append(matrix)
    count = sum((1 if mu == 0 else p+1)*m.shape[0]*m.shape[1]*
                (1 if mu == len(locals_)-1 else p+1)*8
                for mu, m in enumerate(locals_))
    if count > budget:
        raise MemoryError("Exact Kronecker-sum power exceeds its core budget")
    result = []
    for mu, m in enumerate(locals_):
        powers = [torch.eye(m.shape[0], dtype=m.dtype)]
        for k in range(1, p+1):
            powers.append((powers[-1] @ m)/k)
        h = torch.zeros(p+1, m.shape[0], m.shape[1], p+1, dtype=m.dtype)
        for alpha in range(p+1):
            for beta in range(alpha, p+1):
                h[alpha, :, :, beta] = powers[beta-alpha]
        if mu == 0:
            h = h[0:1].clone()
            h *= math.factorial(p)
        if mu == len(locals_)-1:
            h = h[:, :, :, p:p+1].clone()
        if not bool(torch.isfinite(h).all()):
            raise FloatingPointError("Nonfinite Kronecker-sum power core")
        result.append(h.contiguous())
    return tuple(result)

'''
text=text[:point]+helper+text[point:]
(folder/'controlled_solver.py').write_text(text,encoding='utf-8')
print('Written controlled_solver.py',len(text))
