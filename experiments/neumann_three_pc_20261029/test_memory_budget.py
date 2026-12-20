"""Allocation guards must distinguish protective refusal from observed OOM."""
from pathlib import Path
import pytest
from experiments.neumann_large_pc_20261029 import tt_problem as memory
from experiments.five_case_comparison_20261023.backend import core, torch


MIB = 1024**2


def snapshot(*, groups=()):
    return dict(rss_bytes=200*MIB, host_available_bytes=4096*MIB,
                host_total_bytes=8192*MIB, cgroup_limits=list(groups))


def test_cgroup_headroom_can_be_tighter_than_free_host_memory(monkeypatch):
    group = dict(path='/test/scope', limit_bytes=512*MIB,
                 current_bytes=400*MIB, headroom_bytes=112*MIB)
    monkeypatch.setattr(memory, 'memory_snapshot', lambda: snapshot(groups=[group]))
    cfg = dict(workspace_mib=2048)
    accepted = memory.guard(cfg, 'tiny allocation', 32*MIB)
    assert accepted['allocation_budget_bytes'] == 48*MIB
    with pytest.raises(memory.MemoryBudgetExceeded) as error:
        memory.guard(cfg, 'next QR', 64*MIB)
    detail = error.value.evidence
    assert detail['limiting_budget'] == 'cgroup_headroom_0'
    assert detail['rss_bytes'] == 200*MIB
    assert detail['requested_additional_bytes'] == 64*MIB
    assert detail['host_available_bytes'] == 4096*MIB
    assert 'not an observed OOM' in str(error.value)
    assert cfg['_memory_stats']['recent_refusals'][-1] == detail


def test_guard_retains_workspace_and_host_limits_and_bounded_evidence(monkeypatch):
    monkeypatch.setattr(memory, 'memory_snapshot', snapshot)
    cfg = dict(workspace_mib=1)
    for i in range(20):
        with pytest.raises(memory.MemoryBudgetExceeded):
            memory.guard(cfg, 'too large '+str(i), 2*MIB)
    assert cfg['_memory_stats']['refusals'] == 20
    assert len(cfg['_memory_stats']['recent_refusals']) == 16
    assert cfg['_memory_stats']['peak_observed_rss_bytes'] == 200*MIB
    cfg['workspace_mib'] = 8192
    evidence = memory.guard(cfg, 'host limited', MIB)
    assert evidence['allocation_budget_bytes'] == int(.65*4096*MIB)
    assert evidence['limiting_budget'] == 'host_headroom'


def test_cgroup_reader_checks_ancestor_limits(tmp_path):
    mount = tmp_path/'cgroup'
    leaf = mount/'user.slice'/'experiment.scope'
    leaf.mkdir(parents=True)
    proc = tmp_path/'self_cgroup'
    proc.write_text('0::/user.slice/experiment.scope\n')
    (mount/'memory.max').write_text('max')
    (leaf/'memory.max').write_text(str(512*MIB))
    (leaf/'memory.current').write_text(str(100*MIB))
    parent = leaf.parent
    (parent/'memory.max').write_text(str(1024*MIB))
    (parent/'memory.current').write_text(str(1000*MIB))
    groups = memory._cgroup_limits(proc, mount)
    assert len(groups) == 2
    assert min(g['headroom_bytes'] for g in groups) == 24*MIB
    assert groups[0]['path'] == str(leaf.resolve())


def tensor(shapes):
    return core.TTN([torch.randn(*s, dtype=torch.float64) for s in shapes])


@pytest.mark.parametrize('ranks_a,ranks_b,weights', [
    ([1,2,7,1], [1,5,3,1], [1.,-2.]),
    ([1,2,7,1], [1,5,3,1], [0.,1.]),
    ([1,2,7,1], [1,5,3,1], [1.,0.]),
])
def test_sum_estimator_uses_actual_block_shapes(ranks_a, ranks_b, weights):
    ns = [4,5,6]
    a = tensor([(ranks_a[i],n,ranks_a[i+1]) for i,n in enumerate(ns)])
    b = tensor([(ranks_b[i],n,ranks_b[i+1]) for i,n in enumerate(ns)])
    actual = core.ttn_linear_combination([a,b], weights)
    predicted = memory.formal_sum_shapes([a,b], weights)
    assert predicted == memory.core_shapes(actual)
    assert memory._shape_bytes(predicted) == memory.storage(actual)
    budget = memory.sum_round_workspace_bytes([a,b], weights, rank_cap=3)
    assert budget >= memory.storage(actual)
    assert budget >= memory.round_workspace_bytes(actual, owned=True, rank_cap=3)


def test_qr_shape_propagation_matches_reduced_qr_not_input_max_rank():
    # Redundant boundary dimensions shrink immediately in reduced QR.
    shapes = [(1,3,9),(9,4,20),(20,5,1)]
    x = tensor(shapes)
    predicted_peak, predicted_shapes = memory._qr_owned_peak(shapes)
    actual = core._ttn_left_qr(core._ttn_copy_cores64(x))
    assert tuple(predicted_shapes) == tuple(tuple(g.shape) for g in actual)
    assert predicted_shapes[0] == (1,3,3)
    assert predicted_shapes[1] == (3,4,12)
    assert predicted_peak >= memory.storage(x)
    copied = memory.round_workspace_bytes(x, rank_cap=3)
    owned = memory.round_workspace_bytes(x, owned=True, rank_cap=3)
    assert copied-owned == memory.storage(x)


def test_action_budget_excludes_already_resident_input(monkeypatch):
    x = tensor([(1,7,3),(3,7,4),(4,7,1)])
    observed = []
    monkeypatch.setattr(memory, 'guard', lambda cfg, phase, amount: observed.append((phase, amount)))
    y = memory.action(x, .1, {})
    expected = memory.storage(y)+3*max(g.numel()*8 for g in x.cores)
    assert observed == [('exact Neumann TT image', expected)]


def test_fused_guard_precedes_any_local_power_allocation(monkeypatch):
    from experiments.five_case_comparison_20261023.backend import make_sketch
    x = tensor([(1,7,3),(3,7,4),(4,7,1)])
    sketch = make_sketch(x.shape, 16, 3, 2)
    def deny(*args):
        raise MemoryError('intentional refusal')
    def unexpected_allocation(*args):
        raise AssertionError('local derivative allocated before guard')
    monkeypatch.setattr(memory, 'guard', deny)
    monkeypatch.setattr(memory, 'local_laplacian', unexpected_allocation)
    with pytest.raises(MemoryError, match='intentional refusal'):
        memory.fused_image(sketch,x,.1,memory.channels(x.d),{})
