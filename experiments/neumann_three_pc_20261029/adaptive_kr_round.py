"""Adaptive KRP TT rounding for the additional Neumann comparison curve.

The right contractions and fused weighted Sum+Round follow Al Daas et al.,
arXiv:2511.03598, Sections 3.1--3.4 and Appendix D.  In particular the sampled
matrix is Z_k H(X_{k+1:d}), not Z_k alone.  The range construction is randomized;
an explicit final right-to-left SVD sweep implements Remark 3.2 / the TT-GMRES
experiment on page 21.  No formal block TT sum or full unfolding is constructed.

We reuse the existing implementation's Gaussian sampling, sample-only rank
revelation and double orthogonalization.  Documented numerical adaptations are:
fresh validation factors at every test (also across modes), a minimum number of
validation samples, a split error budget for the two compression stages, and an
explicit user rank cap.  Finite sample residual estimates are empirical, never
certified probability bounds.  At a user cap an unmet tolerance is returned and
reported.  An exhausted natural rank gets one recorded, untruncated local-range
QR repair and a fresh test at the original threshold; failure still raises.
At the final bond only, if that repair formed the complete bounded suffix B,
the factorization residual ||B-QR|| may validate the retained QR factors at the
same threshold when the independently fused KRP sum is limited by cancellation
roundoff.  R is then used directly as the last core.  This is a finite-precision
boundary repair, not a certified error bound for the exact input tensor sum.
"""
from __future__ import annotations

import math
import time

from experiments.rounding_comparison_20261016.random_round import (
    KRPRounder, RandomRoundFailure, torch,
)


def _positive_integer(value, name):
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if isinstance(value, bool) or result != value or result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


class PaperAdaptiveKRPRounder(KRPRounder):
    """CPU float64 adapter with ``round`` / ``single`` / ``sum_round`` APIs.

    ``round(x, eps)`` uses ceil(0.1 * min(shape(Z_k))) initial columns.
    ``sum_round(xs, weights, eps)`` uses the largest summand bond rank.
    Both use ceil(0.05 * min(shape(Z_k))) enrichment columns by default.
    ``stats`` accumulates inexpensive counters; ``last_info`` describes the
    most recent call, including every cap-forced local acceptance.
    """

    def __init__(self, core, seed, max_rank=300, initial_fraction=.1,
                 increment_fraction=.05, validation_samples=16,
                 safety_factor=.5, final_round=True, final_round_fraction=.5,
                 max_workspace_bytes=64 * 1024**2):
        cap = None if max_rank is None else _positive_integer(max_rank, "max_rank")
        validation_samples = _positive_integer(validation_samples, "validation_samples")
        self.initial_fraction = float(initial_fraction)
        self.increment_fraction = float(increment_fraction)
        if not 0 < self.initial_fraction < 1 or not 0 < self.increment_fraction < 1:
            raise ValueError("initial_fraction and increment_fraction must lie in (0, 1)")
        self.final_round = bool(final_round)
        self.final_round_fraction = float(final_round_fraction) if self.final_round else 0.
        if self.final_round and not 0 < self.final_round_fraction < 1:
            raise ValueError("final_round_fraction must lie in (0, 1)")
        self.max_workspace_bytes = _positive_integer(max_workspace_bytes, "max_workspace_bytes")
        super().__init__(core, seed, initial_block=1, increment=1,
                         validation_samples=validation_samples, max_rank=cap,
                         safety_factor=safety_factor)
        self.stats.update(
            method="paper_adaptive_KRP_RandOrth_with_final_SVD",
            paper="arXiv:2511.03598", rank_cap=cap,
            single_initial_fraction=self.initial_fraction,
            sum_initial_policy="maximum_summand_bond_rank",
            increment_fraction=self.increment_fraction,
            validation_samples_minimum=validation_samples,
            final_deterministic_rounding=self.final_round,
            final_round_fraction=self.final_round_fraction,
            rank_cap_hits=0, rank_cap_hit_calls=0,
            forced_rank_cap_acceptances=0, forced_rank_cap_acceptance_calls=0,
            tolerance_unmet_calls=0,
            cap_policy="accept_user_cap_and_report_error",
            natural_cap_policy="one_complete_local_range_QR_repair_then_strict_validation",
            natural_rank_repair_attempts=0, natural_rank_repair_successes=0,
            natural_rank_repair_failures=0, natural_rank_repair_seconds=0.,
            final_bond_explicit_QR_acceptances=0,
            max_natural_rank_repair_matrix_entries=0,
            final_round_calls=0, final_round_seconds=0.,
            final_round_rank_reductions=0,
            max_partial_contraction_workspace_bytes=0,
            max_workspace_bytes=self.max_workspace_bytes,
            certified_probability_bound=False,
        )

    def round(self, x, eps):
        self.stats["single_calls"] += 1
        return self._execute([x], [1.], eps, sum_mode=False)

    def single(self, x, eps):
        return self.round(x, eps)

    def sum_round(self, tensors, weights, eps):
        self.stats["sum_calls"] += 1
        return self._execute(list(tensors), list(weights), eps, sum_mode=True)

    def _execute(self, tensors, weights, eps, sum_mode):
        started = time.perf_counter()
        self.stats["calls"] += 1
        self.last_info = dict(
            status="in_progress", rank_cap=self.max_rank, local_errors=[],
            rank_cap_hit=False, forced_rank_cap_acceptance=False,
            tolerance_met=None, empirical_tolerance_met=None,
            error_estimate_kind="fresh_independent_KRP_empirical_plus_SVD_tail",
            certified_probability_bound=False,
            initial_policy="maximum_summand_bond_rank" if sum_mode else "single_fraction",
            natural_rank_repairs=[],
        )
        try:
            eps = float(eps)
            if not math.isfinite(eps) or eps <= 0:
                raise ValueError("eps must be finite and strictly positive")
            self.last_info["requested_tolerance"] = eps
            output = self._compress(tensors, weights, eps, sum_mode)
            info = self.last_info
            hits = sum(item["rank_cap_hit"] for item in info["local_errors"])
            forced = sum(item["forced_rank_cap_acceptance"] for item in info["local_errors"])
            info.update(status="completed", ranks=list(output.ranks),
                        rank_cap_hit=bool(hits), forced_rank_cap_acceptance=bool(forced))
            self.stats["rank_cap_hits"] += hits
            self.stats["rank_cap_hit_calls"] += int(bool(hits))
            self.stats["forced_rank_cap_acceptances"] += forced
            self.stats["forced_rank_cap_acceptance_calls"] += int(bool(forced))
            self.stats["tolerance_unmet_calls"] += int(info["empirical_tolerance_met"] is False)
            self.stats["max_output_rank"] = max(self.stats["max_output_rank"], max(output.ranks, default=1))
            return output
        except Exception as exc:
            self.stats["failures"] += 1
            self.last_info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.stats["seconds"] += time.perf_counter() - started

    def _tails(self, tensors, factors, start, width):
        """Algorithm 3.1, with a bounded physical-index KRP workspace.

        All summands receive the SAME factors.  Only columns are chunked, so
        this is exactly the original right contraction, without a full KRP.
        """
        result = []
        for x in tensors:
            w = x.cores[-1].new_ones((1, width))
            tails = {}
            for k in range(x.d - 1, start - 1, -1):
                g = x.cores[k]
                bytes_per_column = g.shape[1] * g.shape[2] * g.element_size()
                chunk = min(width, self.max_workspace_bytes // bytes_per_column)
                if chunk < 1:
                    raise MemoryError("One KRP contraction column exceeds max_workspace_bytes")
                contracted = g.new_empty((g.shape[0], width))
                for begin in range(0, width, chunk):
                    end = min(width, begin + chunk)
                    krp = (factors[k][:, begin:end].unsqueeze(1)
                           * w[:, begin:end].unsqueeze(0)).reshape(-1, end - begin)
                    self.stats["max_partial_contraction_workspace_bytes"] = max(
                        self.stats["max_partial_contraction_workspace_bytes"],
                        krp.numel() * krp.element_size())
                    contracted[:, begin:end] = g.reshape(g.shape[0], -1) @ krp
                w = contracted
                tails[k] = w
            result.append(tails)
        return result

    def _exact_result_info(self, norm, reason):
        self.last_info.update(
            input_norm_estimate=norm, local_threshold=0., local_residual_estimates=[],
            estimated_absolute_error=0., estimated_relative_error=0.,
            randomized_error_estimate=0., final_round_absolute_error=0.,
            empirical_tolerance_met=True, tolerance_met=True,
            exact_result_reason=reason, final_round_performed=False,
        )

    def _complete_local_range(self, zs, tensors, k, natural_cap):
        """Repair a numerically inaccurate *full* natural range, without truncation.

        B = [Z_1 ... Z_s] [H_1; ...; H_s] has at most ``natural_cap``
        rows, local Z columns, or suffix coordinates.  Use the smallest of
        those complete representations.  The repaired matrix has at most
        ``natural_cap`` columns; no formal TT sum or global tensor is formed.
        A full local Z range also covers B even when its right environment is
        not orthogonal.  QR does not use a numerical-rank cutoff here.
        """
        rows = zs[0].shape[0]
        if rows == natural_cap:
            return torch.eye(rows, dtype=zs[0].dtype, device=zs[0].device), "identity_full_row_space", {}
        if sum(z.shape[1] for z in zs) == natural_cap:
            matrix = torch.cat(zs, dim=1)
            kind = "untruncated_local_Z_QR"
        else:
            # This branch occurs only when the physical suffix has fewer
            # coordinates than both rows and local Z columns.  Each exact
            # suffix unfolding therefore has at most natural_cap columns.
            if math.prod(tensors[0].shape[k + 1:]) != natural_cap:
                raise RandomRoundFailure("Inconsistent natural rank bound during local range repair")
            matrix = None
            for z, x in zip(zs, tensors):
                suffix = x.cores[-1].reshape(x.cores[-1].shape[0], -1)
                for j in range(x.d - 2, k, -1):
                    g = x.cores[j]
                    suffix = (g.reshape(-1, g.shape[2]) @ suffix).reshape(g.shape[0], -1)
                contribution = z @ suffix
                if matrix is None:
                    matrix = contribution
                else:
                    matrix.add_(contribution)
            kind = "untruncated_bounded_suffix_B_QR"
        if not bool(torch.isfinite(matrix).all()):
            raise RandomRoundFailure("Nonfinite complete local range during natural rank repair")
        self.stats["max_natural_rank_repair_matrix_entries"] = max(
            self.stats["max_natural_rank_repair_matrix_entries"], matrix.numel())
        q, r = torch.linalg.qr(matrix, mode="reduced")
        if q.shape[1] != natural_cap or not bool(torch.isfinite(q).all()):
            raise RandomRoundFailure("Invalid complete local range during natural rank repair")
        details = {}
        if kind == "untruncated_bounded_suffix_B_QR" and k == tensors[0].d - 2:
            # These are the actual factors to be returned on this narrowly
            # scoped path.  Do not re-form R via sum_i (Q.T Z_i) H_i, whose
            # floating-point association differs for strongly cancelling sums.
            error = float(torch.linalg.vector_norm(matrix - q @ r))
            details = dict(final_core=r, explicit_qr_factorization_error=error,
                           explicit_B_norm=float(torch.linalg.vector_norm(matrix)))
        return q, kind, details

    def _compress(self, tensors, weights, eps, sum_mode):
        if not tensors or len(tensors) != len(weights):
            raise ValueError("tensors and weights must have matching nonzero length")
        template = tensors[0]
        if template.device.type != "cpu" or template.dtype != torch.float64:
            raise ValueError("PaperAdaptiveKRPRounder requires CPU float64")
        merged = {}
        for x, alpha in zip(tensors, weights):
            if x.shape != template.shape or x.dtype != template.dtype or x.device != template.device:
                raise ValueError("All summands must have matching shapes, dtype and device")
            if not math.isfinite(float(alpha)):
                raise FloatingPointError("TT sum coefficients must be finite")
            if any(not bool(torch.isfinite(g).all()) for g in x.cores):
                raise FloatingPointError("TT rounding input cores must be finite")
            key = tuple((g.data_ptr(), tuple(g.shape), tuple(g.stride())) for g in x.cores)
            if key in merged:
                merged[key][1] += float(alpha)
            else:
                merged[key] = [x, float(alpha)]
        if any(not math.isfinite(entry[1]) for entry in merged.values()):
            raise FloatingPointError("Merged TT sum coefficients must be finite")
        active = [entry for entry in merged.values() if entry[1] != 0.]
        if not active:
            self._exact_result_info(0., "exact_coefficient_cancellation")
            return self._zero(template)
        tensors, weights = [entry[0] for entry in active], [entry[1] for entry in active]
        self.stats["summands"] += len(tensors)
        self.stats["max_summands"] = max(self.stats["max_summands"], len(tensors))
        d = template.d
        if d == 1:
            g = sum((a * x.cores[0] for x, a in zip(tensors, weights)),
                    torch.zeros_like(template.cores[0]))
            if not bool(torch.isfinite(g).all()):
                raise FloatingPointError("Nonfinite one-mode weighted sum")
            self._exact_result_info(float(torch.linalg.vector_norm(g)), "one_mode_no_truncation")
            return self.core.TTN([g])

        largest_rank = max(max(x.ranks) for x in tensors)
        initial_width = largest_rank if sum_mode else math.ceil(self.initial_fraction * largest_rank)
        if self.max_rank is not None:
            initial_width = min(initial_width, self.max_rank)
        width = max(initial_width, self.validation_samples)
        initial_tails = self._tails(tensors, self._factors(template.shape, 1, width), 1, width)
        zs0 = [a * x.cores[0].reshape(template.shape[0], -1) for x, a in zip(tensors, weights)]
        norm_sample = self._combine_sketch(zs0, initial_tails, 1)
        nrm = float(torch.linalg.vector_norm(norm_sample)) / math.sqrt(width)
        if not math.isfinite(nrm):
            raise RandomRoundFailure("Nonfinite input KRP norm estimate")
        if nrm == 0.:
            # A distinct representation of an exact zero can evade coefficient
            # merging.  This repeated zero-probe result is explicitly empirical.
            fresh = self._tails(tensors, self._factors(template.shape, 1, width), 1, width)
            nrm = float(torch.linalg.vector_norm(self._combine_sketch(zs0, fresh, 1))) / math.sqrt(width)
            if not math.isfinite(nrm) or nrm == 0.:
                if not math.isfinite(nrm):
                    raise RandomRoundFailure("Nonfinite repeated input KRP norm estimate")
                self._exact_result_info(0., "two_zero_sample_norm_estimates")
                self.last_info.update(tolerance_met=None, exact_result_reason=None,
                                      zero_reason="two_zero_sample_norm_estimates")
                return self._zero(template)
        threshold = self.safety_factor * (1. - self.final_round_fraction) * eps * nrm / math.sqrt(d - 1)
        final_threshold = self.final_round_fraction * eps * nrm / math.sqrt(d - 1)
        self.last_info.update(input_norm_estimate=nrm, norm_sample_columns=width,
                              local_threshold=threshold, final_round_local_threshold=final_threshold,
                              error_budget_policy="triangle_sum_of_randomized_and_final_SVD_errors")
        lefts = [template.cores[0].new_tensor([[a]]) for a in weights]
        output, estimates = [], []
        final_core_from_qr = None
        all_tests_met = True
        for k in range(d - 1):
            left_rank = lefts[0].shape[0]
            zs = [(left @ x.cores[k].reshape(x.cores[k].shape[0], -1))
                  .reshape(left_rank * template.shape[k], x.cores[k].shape[2])
                  for x, left in zip(tensors, lefts)]
            rows = zs[0].shape[0]
            core_rank = min(rows, sum(z.shape[1] for z in zs))
            natural_cap = min(core_rank, math.prod(template.shape[k + 1:]))
            cap = natural_cap if self.max_rank is None else min(natural_cap, self.max_rank)
            user_limited = cap < natural_cap
            initial_requested = max(x.ranks[k] for x in tensors) if sum_mode else math.ceil(self.initial_fraction * core_rank)
            initial = min(initial_requested, cap)
            increment = max(1, math.ceil(self.increment_fraction * core_rank))
            sample = self._combine_sketch(zs, initial_tails, k + 1)
            q = self._sample_basis(sample[:, :initial], cap)
            validation_width = max(self.validation_samples, min(increment, cap))
            no_progress, forced, repair, repair_details = 0, False, None, {}
            validation_method = "fresh_independent_KRP_empirical"
            while True:
                self.stats["validation_tests"] += 1
                factors = self._factors(template.shape, k + 1, validation_width)
                tails = self._tails(tensors, factors, k + 1, validation_width)
                sample = self._combine_sketch(zs, tails, k + 1)
                self.stats["max_sample_entries"] = max(self.stats["max_sample_entries"], sample.numel())
                residual = self._orthogonal_residual(sample, q)
                estimate = float(torch.linalg.vector_norm(residual)) / math.sqrt(validation_width)
                krp_estimate = estimate
                if not math.isfinite(estimate):
                    raise RandomRoundFailure(f"Nonfinite residual estimate at bond {k + 1}")
                met = estimate <= threshold
                if met:
                    if repair is not None:
                        repair.update(status="passed", residual_after=estimate,
                                      original_threshold=threshold)
                        self.stats["natural_rank_repair_successes"] += 1
                    break
                self.stats["failed_validation_tests"] += 1
                if q.shape[1] >= cap:
                    if user_limited:
                        forced, all_tests_met = True, False
                        break
                    if repair is None:
                        # A full natural rank can still have an inaccurate
                        # sampled range after QR/enrichment in finite precision.
                        # Repair only this exceptional case, then draw entirely
                        # new validation factors without changing the threshold.
                        repair = dict(bond=k + 1, natural_cap=int(natural_cap),
                                      residual_before=estimate, original_threshold=threshold,
                                      status="in_progress")
                        self.last_info["natural_rank_repairs"].append(repair)
                        self.stats["natural_rank_repair_attempts"] += 1
                        repair_started = time.perf_counter()
                        try:
                            q, kind, repair_details = self._complete_local_range(zs, tensors, k, natural_cap)
                            repair["kind"] = kind
                            if "explicit_qr_factorization_error" in repair_details:
                                repair.update({key: value for key, value in repair_details.items()
                                               if key != "final_core"})
                        except Exception as exc:
                            repair.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                            self.stats["natural_rank_repair_failures"] += 1
                            raise
                        finally:
                            self.stats["natural_rank_repair_seconds"] += time.perf_counter() - repair_started
                        continue
                    explicit_error = repair_details.get("explicit_qr_factorization_error")
                    if (k == d - 2 and explicit_error is not None
                            and math.isfinite(explicit_error) and explicit_error <= threshold):
                        # The complete final B was factored without truncation.
                        # Preserve the failed independent KRP observation and
                        # validate the actual factors, at the UNCHANGED budget.
                        # Earlier user-cap failures still keep all_tests_met=False.
                        final_core_from_qr = repair_details["final_core"]
                        repair.update(status="passed_explicit_final_QR", residual_after=estimate,
                                      krp_validation_met=False,
                                      explicit_qr_validation_met=True,
                                      last_core_from_qr=True)
                        self.stats["natural_rank_repair_successes"] += 1
                        self.stats["final_bond_explicit_QR_acceptances"] += 1
                        self.last_info["error_estimate_kind"] = "mixed_KRP_and_explicit_final_QR_float64_plus_SVD_tail"
                        self.last_info["finite_precision_boundary_repair"] = True
                        validation_method = "explicit_final_B_QR_factorization_float64"
                        estimate, met = explicit_error, True
                        break
                    repair.update(status="failed", residual_after=estimate)
                    self.stats["natural_rank_repair_failures"] += 1
                    raise RandomRoundFailure(
                        f"Natural KRP rank exhausted after local range repair at bond {k + 1}: rank={cap}, "
                        f"estimated error={estimate:.4e}, threshold={threshold:.4e}")
                available = min(increment, cap - q.shape[1])
                qnew = self._sample_basis(residual, available)
                qnew = self._sample_basis(self._orthogonal_residual(qnew, q), available)
                if qnew.shape[1] == 0:
                    no_progress += 1
                    if no_progress >= 3:
                        raise RandomRoundFailure(f"KRP basis expansion stagnated at bond {k + 1}")
                    continue
                no_progress = 0
                q = torch.cat((q, qnew), dim=1)
                self.stats["basis_expansions"] += 1
            estimates.append(estimate)
            self.last_info["local_errors"].append(dict(
                bond=k + 1, core_rank=int(core_rank), natural_cap=int(natural_cap),
                effective_cap=int(cap), initial_block_requested=int(initial_requested),
                initial_block=int(initial), increment_block=int(increment),
                validation_columns=int(validation_width), retained_rank=int(q.shape[1]),
                residual_error_estimate=estimate, local_tolerance=threshold,
                krp_residual_error_estimate=krp_estimate,
                krp_tolerance_met=bool(krp_estimate <= threshold),
                validation_method=validation_method,
                empirical_tolerance_met=bool(met), rank_cap_hit=bool(user_limited and q.shape[1] >= cap),
                forced_rank_cap_acceptance=forced,
                natural_rank_repaired=repair is not None,
            ))
            if q.shape[1] == 0:
                # A zero sampled range with an accepted independent test permits
                # zero output, but does not turn the empirical test into a proof.
                result = self._zero(template)
                self._finish_estimates(estimates, 0., nrm, eps, all_tests_met)
                self.last_info["final_round_performed"] = False
                return result
            output.append(q.reshape(left_rank, template.shape[k], q.shape[1]).contiguous())
            if final_core_from_qr is None:
                lefts = [q.T @ z for z in zs]
        if final_core_from_qr is not None:
            last = final_core_from_qr
        else:
            last = lefts[0] @ tensors[0].cores[-1].reshape(tensors[0].cores[-1].shape[0], -1)
            for left, x in zip(lefts[1:], tensors[1:]):
                last.add_(left @ x.cores[-1].reshape(x.cores[-1].shape[0], -1))
        output.append(last.reshape(last.shape[0], template.shape[-1], 1).contiguous())
        self.last_info["pre_final_ranks"] = [int(g.shape[2]) for g in output[:-1]]
        final_error = self._final_compress(output, final_threshold) if self.final_round else 0.
        self.last_info["final_round_performed"] = self.final_round
        if any(not bool(torch.isfinite(g).all()) for g in output):
            raise RandomRoundFailure("Nonfinite adaptive TT output")
        self._finish_estimates(estimates, final_error, nrm, eps, all_tests_met)
        return self.core.TTN(output)

    def _finish_estimates(self, estimates, final_error, norm, eps, local_tests_met):
        random_error = math.hypot(*estimates)
        estimated_error = random_error + final_error
        self.last_info.update(
            local_residual_estimates=estimates, randomized_error_estimate=random_error,
            final_round_absolute_error=final_error,
            estimated_absolute_error=estimated_error,
            estimated_relative_error=estimated_error / norm,
            empirical_tolerance_met=bool(local_tests_met and estimated_error <= eps * norm),
            tolerance_met=None,
        )

    def _final_compress(self, cores, threshold):
        """Remark 3.2: right SVD sweep on the already left-orthonormal result."""
        started = time.perf_counter()
        self.stats["final_round_calls"] += 1
        errors, entries = [], []
        try:
            for k in range(len(cores) - 1, 0, -1):
                left, mode, right = cores[k].shape
                u, singular, vh = torch.linalg.svd(cores[k].reshape(left, mode * right), full_matrices=False)
                keep = self.core._ttn_tail_rank(singular, threshold)
                if self.max_rank is not None:
                    keep = min(keep, self.max_rank)
                error = float(torch.linalg.vector_norm(singular[keep:]))
                errors.append(error)
                entries.append(dict(bond=k, retained_rank=int(keep),
                                    discarded_svd_tail_norm=error, local_tolerance=threshold))
                self.stats["final_round_rank_reductions"] += max(0, left - keep)
                cores[k] = vh[:keep].reshape(keep, mode, right).contiguous()
                transfer = u[:, :keep] * singular[:keep][None, :]
                cores[k - 1] = torch.tensordot(cores[k - 1], transfer, dims=([2], [0]))
            self.last_info["final_round_local_errors"] = entries
            return math.hypot(*errors)
        finally:
            self.stats["final_round_seconds"] += time.perf_counter() - started


AdaptiveKRPRounder = PaperAdaptiveKRPRounder
