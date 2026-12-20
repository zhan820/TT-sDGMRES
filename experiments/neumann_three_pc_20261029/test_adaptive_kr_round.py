"""Dense oracles for paper KRP contractions, fused sums, budgets and cap honesty."""
import math

import pytest

from experiments.five_case_comparison_20261023.backend import core, np, torch
from .adaptive_kr_round import PaperAdaptiveKRPRounder, RandomRoundFailure


def tensor(shape=(4, 5, 3), seed=13):
    return core.ttn_from_dense(np.random.default_rng(seed).normal(size=shape), eps=0.)


def dense_suffix(x, start):
    out = x.cores[start]
    for g in x.cores[start + 1:]:
        out = torch.tensordot(out, g, dims=([-1], [0]))
    return out[..., 0].reshape(x.cores[start].shape[0], -1)


def explicit_krp(factors, start, d):
    omega = factors[start]
    for k in range(start + 1, d):
        omega = (omega[:, None, :] * factors[k][None, :, :]).reshape(-1, omega.shape[1])
    return omega


def test_partial_contractions_match_dense_suffix_and_bound_workspace():
    x = tensor((3, 4, 5, 2))
    rounder = PaperAdaptiveKRPRounder(core, 18, max_workspace_bytes=640)
    factors = rounder._factors(x.shape, 1, 19)
    tails = rounder._tails([x], factors, 1, 19)[0]
    for k in range(1, x.d):
        expected = dense_suffix(x, k) @ explicit_krp(factors, k, x.d)
        torch.testing.assert_close(tails[k], expected, rtol=3e-13, atol=3e-13)
    assert 0 < rounder.stats['max_partial_contraction_workspace_bytes'] <= 640


def test_fused_sum_matches_dense_and_never_builds_a_formal_sum(monkeypatch):
    x, y = tensor(seed=17), tensor(seed=19)
    expected = x.dense() - .31 * y.dense()
    originals = [[g.clone() for g in z.cores] for z in (x, y)]
    def forbidden(*args, **kwargs):
        raise AssertionError('No formal TT sum, dense expansion or input canonicalization allowed')
    rounder = PaperAdaptiveKRPRounder(core, 33, max_rank=300)
    with monkeypatch.context() as context:
        for name in ('ttn_linear_combination', 'ttn_round', 'ttn_norm', '_ttn_left_qr'):
            context.setattr(core, name, forbidden)
        context.setattr(core.TTN, 'dense', forbidden)
        result = rounder.sum_round([x, y], [1., -.31], 1e-10)
    torch.testing.assert_close(result.dense(), expected, atol=2e-11, rtol=2e-11)
    for z, saved in zip((x, y), originals):
        for actual, original in zip(z.cores, saved):
            assert torch.equal(actual, original)
    assert rounder.stats['sum_calls'] == 1
    assert rounder.stats['final_round_calls'] == 1
    assert rounder.last_info['empirical_tolerance_met']
    assert rounder.last_info['tolerance_met'] is None
    assert not rounder.last_info['certified_probability_bound']
    for k, row in enumerate(rounder.last_info['local_errors']):
        assert row['initial_block_requested'] == max(x.ranks[k], y.ranks[k])
        assert row['increment_block'] == math.ceil(.05 * row['core_rank'])


def test_single_fraction_and_reproducible_independent_validation():
    x = tensor((5, 5, 5, 3))
    first = PaperAdaptiveKRPRounder(core, 99)
    second = PaperAdaptiveKRPRounder(core, 99)
    a = first.single(x, 1e-9)
    b = second.round(x, 1e-9)
    torch.testing.assert_close(a.dense(), x.dense(), rtol=2e-10, atol=2e-10)
    for left, right in zip(a.cores, b.cores):
        assert torch.equal(left, right)
    assert first.stats['basis_expansions'] > 0
    assert first.stats['validation_tests'] > x.d - 1
    assert first.stats['single_calls'] == 1
    for row in first.last_info['local_errors']:
        assert row['initial_block_requested'] == math.ceil(.1 * row['core_rank'])
        assert row['validation_columns'] >= 16


def test_local_error_includes_the_unorthogonalized_right_environment():
    # Z is the identity, so compressing Z alone cannot see the tiny second
    # physical direction.  The true B = Z H_right has numerical rank one.
    x = core.TTN([torch.eye(2, dtype=torch.float64).reshape(1, 2, 2),
                  torch.diag(torch.tensor([1., 1e-11], dtype=torch.float64)).reshape(2, 2, 1)])
    rounder = PaperAdaptiveKRPRounder(core, 47, final_round=False)
    y = rounder.round(x, 1e-7)
    assert y.ranks == (1,)
    assert float(torch.linalg.vector_norm(x.dense() - y.dense())) < 1e-7
    assert rounder.last_info['empirical_tolerance_met']


def test_cap_300_is_reported_as_unmet_instead_of_success():
    # An exact rank-301 input makes the production cap itself testable without
    # a large multi-mode simulation; every rank-300 approximation loses energy.
    n = 301
    x = core.TTN([torch.eye(n, dtype=torch.float64).reshape(1, n, n),
                  torch.eye(n, dtype=torch.float64).reshape(n, n, 1)])
    rounder = PaperAdaptiveKRPRounder(core, 7, max_rank=300)
    result = rounder.sum_round([x], [1.], 1e-10)
    assert result.ranks == (300,)
    error = float(torch.linalg.vector_norm(x.dense() - result.dense()))
    assert error == pytest.approx(1., abs=2e-11)
    info = rounder.last_info
    assert info['rank_cap_hit'] and info['forced_rank_cap_acceptance']
    assert not info['empirical_tolerance_met']
    assert info['tolerance_met'] is None
    assert info['local_errors'][0]['initial_block_requested'] == 301
    assert info['local_errors'][0]['initial_block'] == 300
    assert rounder.stats['forced_rank_cap_acceptances'] == 1
    assert rounder.stats['tolerance_unmet_calls'] == 1
    assert rounder.stats['failures'] == 0
    assert rounder.stats['natural_rank_repair_attempts'] == 0


def test_final_svd_reduces_excess_rank_and_records_real_tail_error():
    values = np.array([1., .2, 1e-4, 5e-5, 2e-5, 1e-5])
    x = core.ttn_from_dense(np.diag(values), eps=0.)
    rounder = PaperAdaptiveKRPRounder(core, 8)
    result = rounder.sum_round([x], [1.], 1e-2)
    assert rounder.last_info['pre_final_ranks'] == [6]
    assert result.ranks == (2,)
    actual_error = float(torch.linalg.vector_norm(x.dense() - result.dense()))
    assert actual_error == pytest.approx(float(np.linalg.norm(values[2:])), rel=1e-9)
    assert rounder.last_info['final_round_absolute_error'] == pytest.approx(actual_error, rel=1e-9)
    assert rounder.last_info['estimated_absolute_error'] <= .01 * rounder.last_info['input_norm_estimate']
    assert rounder.stats['final_round_rank_reductions'] == 4


@pytest.mark.parametrize('seed', [1, 4, 11])
def test_dense_error_for_compressible_multimode_tensor(seed):
    rng = np.random.default_rng(11)
    # Rank-three signal plus weak full-rank perturbation exercises actual
    # truncation rather than merely reconstructing a full-rank tiny tensor.
    signal = sum(np.einsum('i,j,k,l->ijkl', *[rng.normal(size=5) for _ in range(4)])
                 for _ in range(3))
    array = signal + 1e-7 * rng.normal(size=signal.shape)
    x = core.ttn_from_dense(array, eps=0.)
    rounder = PaperAdaptiveKRPRounder(core, seed, max_rank=300)
    y = rounder.round(x, 1e-5)
    relative_error = np.linalg.norm(y.dense().numpy() - array) / np.linalg.norm(array)
    assert relative_error < 1e-5
    assert max(y.ranks) < max(x.ranks)
    assert rounder.last_info['empirical_tolerance_met']


def test_cancellation_one_mode_and_zero_weight_cases():
    x = tensor()
    rounder = PaperAdaptiveKRPRounder(core, 5)
    zero = rounder.sum_round([x, x], [1., -1.], 1e-10)
    assert not torch.count_nonzero(zero.dense())
    assert rounder.last_info['tolerance_met'] is True
    z = core.TTN([torch.arange(6, dtype=torch.float64).reshape(1, 6, 1)])
    result = rounder.sum_round([z, z], [2., -.5], 1e-10)
    torch.testing.assert_close(result.dense(), 1.5 * z.dense())
    assert rounder.stats['final_round_calls'] == 0
    assert rounder.last_info['exact_result_reason'] == 'one_mode_no_truncation'


def test_natural_rank_failure_is_not_a_user_cap_acceptance():
    class BrokenEstimate(PaperAdaptiveKRPRounder):
        @staticmethod
        def _orthogonal_residual(sample, q):
            return sample  # Deliberate validator fault must remain visible.
    x = tensor((3, 3))
    rounder = BrokenEstimate(core, 3, max_rank=300)
    with pytest.raises(RandomRoundFailure, match='Natural KRP rank exhausted'):
        rounder.sum_round([x], [1.], 1e-10)
    assert rounder.last_info['status'] == 'failed'
    assert rounder.stats['failures'] == 1
    assert rounder.stats['forced_rank_cap_acceptances'] == 0
    assert rounder.stats['natural_rank_repair_attempts'] == 1
    assert rounder.stats['natural_rank_repair_failures'] == 1
    assert rounder.last_info['natural_rank_repairs'][0]['status'] == 'failed'


@pytest.mark.parametrize('rows,bond,suffix,kind', [
    (7, 2, 5, 'untruncated_local_Z_QR'),
    (8, 6, 4, 'untruncated_bounded_suffix_B_QR'),
    (3, 5, 6, 'identity_full_row_space'),
])
def test_natural_rank_repair_revalidates_original_tolerance(rows, bond, suffix, kind):
    class InaccurateInitialRange(PaperAdaptiveKRPRounder):
        # Reproduce a full-width sampled basis with an inaccurate range.  The
        # local QR repair must recover accuracy, not just accept the old sample.
        def _sample_basis(self, sample, available):
            q = super()._sample_basis(sample, available)
            if not getattr(self, 'initial_range_perturbed', False):
                self.initial_range_perturbed = True
                if q.shape[0] == q.shape[1]:
                    q = q * 1.01
                else:
                    direction = torch.eye(q.shape[0], dtype=q.dtype)[:, :1]
                    direction = direction - q @ (q.T @ direction)
                    q = q.clone()
                    q[:, :1] += 1e-5 * direction / torch.linalg.vector_norm(direction)
                    q, _ = torch.linalg.qr(q, mode='reduced')
            return q

    generator = torch.Generator().manual_seed(39)
    x = core.TTN([torch.randn((1, rows, bond), dtype=torch.float64, generator=generator),
                  torch.randn((bond, suffix, 1), dtype=torch.float64, generator=generator)])
    rounder = InaccurateInitialRange(core, 19, max_rank=300)
    result = rounder.sum_round([x], [1.], 1e-10)
    torch.testing.assert_close(result.dense(), x.dense(), atol=2e-11, rtol=2e-11)
    info = rounder.last_info
    repair = info['natural_rank_repairs'][0]
    assert repair['kind'] == kind
    assert repair['residual_before'] > repair['original_threshold']
    assert repair['residual_after'] <= repair['original_threshold']
    assert repair['original_threshold'] == info['local_threshold']
    assert repair['status'] == 'passed'
    assert rounder.stats['validation_tests'] == 2
    assert rounder.stats['natural_rank_repair_attempts'] == 1
    assert rounder.stats['natural_rank_repair_successes'] == 1
    assert rounder.stats['natural_rank_repair_failures'] == 0
    assert not info['forced_rank_cap_acceptance']
    assert info['empirical_tolerance_met']


def test_complete_suffix_range_matches_dense_after_multiple_suffix_modes():
    generator = torch.Generator().manual_seed(94)
    x = core.TTN([torch.randn((1, 12, 8), dtype=torch.float64, generator=generator),
                  torch.randn((8, 2, 7), dtype=torch.float64, generator=generator),
                  torch.randn((7, 3, 1), dtype=torch.float64, generator=generator)])
    rounder = PaperAdaptiveKRPRounder(core, 1)
    q, kind, details = rounder._complete_local_range([x.cores[0].reshape(12, 8)], [x], 0, 6)
    unfolding = x.dense().reshape(12, 6)
    assert kind == 'untruncated_bounded_suffix_B_QR'
    assert details == {}  # The explicit-factor exception is final-bond only.
    assert float(torch.linalg.vector_norm(unfolding - q @ (q.T @ unfolding))) < 1e-11


@pytest.mark.parametrize('final_round', [False, True])
def test_final_bond_cancelling_sum_uses_actual_qr_factors_at_original_threshold(final_round):
    # No estimator is mocked: differently associated float64 products of
    # heavily cancelling summands produce KRP noise outside the complete B
    # range.  The bounded B itself still admits an accurate untruncated QR.
    generator = torch.Generator().manual_seed(39)
    left = torch.randn((1, 8, 6), dtype=torch.float64, generator=generator)
    right = torch.randn((6, 4, 1), dtype=torch.float64, generator=generator)
    perturbation = torch.randn(left.shape, dtype=torch.float64, generator=generator)
    x = core.TTN([left, right])
    y = core.TTN([left + 1e-7 * perturbation, right])
    weight = 1e5
    # Match the explicit local matrix's summation order.  This is a float64
    # reference, not a claim of 1e-12 accuracy for an exact high-precision sum.
    expected = (weight * left.reshape(8, 6)) @ right.reshape(6, 4)
    expected.add_((-weight * y.cores[0].reshape(8, 6)) @ right.reshape(6, 4))
    rounder = PaperAdaptiveKRPRounder(core, 19, final_round=final_round)
    result = rounder.sum_round([x, y], [weight, -weight], 1e-12)
    info = rounder.last_info
    repair = info['natural_rank_repairs'][0]
    assert repair['status'] == 'passed_explicit_final_QR'
    assert repair['residual_after'] > repair['original_threshold']
    assert repair['explicit_qr_factorization_error'] <= repair['original_threshold']
    assert repair['last_core_from_qr']
    actual_error = float(torch.linalg.vector_norm(expected - result.dense()))
    assert actual_error <= repair['original_threshold']
    if final_round:
        # The reference is the explicitly assembled float64 B.  QR's residual
        # and the final SVD tail cover the two compression stages; allow only
        # norm-scaled floating-point factorization/reconstruction roundoff.
        norm_B = float(torch.linalg.vector_norm(expected))
        floating_slack = 32 * torch.finfo(expected.dtype).eps * norm_B
        error_budget = (repair['explicit_qr_factorization_error']
                        + info['final_round_absolute_error'])
        assert actual_error / norm_B <= (error_budget + floating_slack) / norm_B
        assert info['estimated_absolute_error'] == pytest.approx(error_budget, abs=1e-25)
        assert info['final_round_local_threshold'] == pytest.approx(
            .5 * 1e-12 * info['input_norm_estimate'])
        assert info['final_round_performed']
        assert rounder.stats['final_round_calls'] == 1
    else:
        assert actual_error == pytest.approx(repair['explicit_qr_factorization_error'], abs=1e-17)
    assert rounder.stats['final_bond_explicit_QR_acceptances'] == 1
    assert not info['local_errors'][0]['krp_tolerance_met']
    assert info['local_errors'][0]['validation_method'] == 'explicit_final_B_QR_factorization_float64'
    assert info['tolerance_met'] is None
    assert not info['certified_probability_bound']


@pytest.mark.parametrize('final_round', [False, True])
def test_final_bond_explicit_validation_preserves_earlier_cap_failure_flags(final_round):
    generator = torch.Generator().manual_seed(39)
    left = torch.randn((1, 4, 6), dtype=torch.float64, generator=generator)
    middle = torch.randn((6, 5, 6), dtype=torch.float64, generator=generator)
    right = torch.randn((6, 2, 1), dtype=torch.float64, generator=generator)
    x = core.TTN([left, middle, right])
    y = core.TTN([left + 1e-7 * torch.randn(left.shape, dtype=torch.float64, generator=generator),
                  middle, right])
    rounder = PaperAdaptiveKRPRounder(core, 19, max_rank=3, final_round=final_round)
    result = rounder.sum_round([x, y], [1e5, -1e5], 1e-12)
    assert max(result.ranks) <= 3
    assert rounder.stats['final_bond_explicit_QR_acceptances'] == 1
    assert rounder.last_info['local_errors'][0]['forced_rank_cap_acceptance']
    assert rounder.last_info['forced_rank_cap_acceptance']
    assert not rounder.last_info['empirical_tolerance_met']
    assert rounder.stats['tolerance_unmet_calls'] == 1
    assert rounder.last_info['tolerance_met'] is None
    assert rounder.last_info['finite_precision_boundary_repair']
    if final_round:
        assert rounder.stats['final_round_calls'] == 1
        assert rounder.last_info['final_round_performed']
        assert rounder.last_info['final_round_local_threshold'] == pytest.approx(
            .5 * 1e-12 * rounder.last_info['input_norm_estimate'] / math.sqrt(2))
        # Passing the final explicit QR check and completing the SVD sweep must
        # never overwrite the first bond's forced user-cap acceptance.
        assert rounder.last_info['local_errors'][-1]['empirical_tolerance_met']
        assert rounder.stats['forced_rank_cap_acceptance_calls'] == 1
        assert rounder.stats['tolerance_unmet_calls'] == 1


def test_invalid_input_is_rejected_and_logged():
    x = tensor()
    rounder = PaperAdaptiveKRPRounder(core, 9)
    with pytest.raises(FloatingPointError, match='coefficients'):
        rounder.sum_round([x], [float('nan')], 1e-6)
    assert rounder.stats['failures'] == 1
    with pytest.raises(ValueError, match='eps'):
        rounder.round(x, 0.)
    with pytest.raises(ValueError, match='positive integer'):
        PaperAdaptiveKRPRounder(core, 1, max_rank=2.5)
