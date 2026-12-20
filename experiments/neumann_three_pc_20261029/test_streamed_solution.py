"""Small dense-oracle checks for solution STTA, not solver benchmarks."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.five_case_comparison_20261023.backend import core, torch
from experiments.neumann_three_pc_20261029.streamed_solution import StreamingSolution
from experiments.neumann_large_pc_20261029.tt_problem import MemoryBudgetExceeded


def dense(x):
    a = x.cores[0][0]
    for g in x.cores[1:]:
        a = torch.tensordot(a, g, dims=([-1], [0]))
    return a[..., 0]


def vectors():
    generator = torch.Generator().manual_seed(42)
    return [core.TTN([torch.randn(1,4,2,generator=generator,dtype=torch.float64),
                      torch.randn(2,4,2,generator=generator,dtype=torch.float64),
                      torch.randn(2,4,1,generator=generator,dtype=torch.float64)])
            for _ in range(3)]


def config(**changes):
    cfg = dict(rank_cap=8, stta_rank=8, stta_oversampling=20,
               stta_cache_mib=4, basis_mib=16, workspace_mib=64)
    cfg.update(changes)
    return cfg


class StreamingSolutionTests(unittest.TestCase):
    def setUp(self):
        self.z = vectors()
        self.p = dict(shape=(4,4,4))
        self.weights = [1., -.3, .2]

    def make(self, cfg=None, seed=80):
        obj = StreamingSolution(self.p, config() if cfg is None else cfg, seed)
        self.addCleanup(obj.close)
        return obj

    def test_weighted_recovery_matches_small_dense_oracle(self):
        store = self.make()
        original = [[g.clone() for g in z.cores] for z in self.z]
        for z in self.z:
            store.capture(z)
        answer = store.recover(self.weights, 1e-12)
        truth = sum(w*dense(z) for w,z in zip(self.weights,self.z))
        rel = torch.linalg.vector_norm(dense(answer)-truth)/torch.linalg.vector_norm(truth)
        self.assertLess(float(rel), 1e-10)
        self.assertEqual(store.stats['captures'], 3)
        self.assertEqual(store.stats['recoveries'], 1)
        self.assertFalse(store.stats['stta_error_certified'])
        self.assertEqual(store.storage_bytes, store.map_bytes+store.sample_bytes)
        for z,copy in zip(self.z,original):
            for a,b in zip(z.cores,copy):
                self.assertTrue(torch.equal(a,b))

    def test_seed_reproducibility_and_fixed_maps(self):
        first,second = self.make(),self.make()
        saved = [a.clone() for a in first.stream.y+first.stream.z]
        for z in self.z:
            first.capture(z)
            second.capture(z)
        for a,b in zip(saved,first.stream.y+first.stream.z):
            self.assertTrue(torch.equal(a,b))
        for a,b in zip(first.stream.y+first.stream.z,second.stream.y+second.stream.z):
            self.assertTrue(torch.equal(a,b))
        for a,b in zip(first.samples,second.samples):
            for x,y in zip(a.psi+a.omega,b.psi+b.omega):
                self.assertTrue(torch.equal(x,y))
        self.assertTrue(torch.equal(dense(first.recover(self.weights,1e-12)),
                                    dense(second.recover(self.weights,1e-12))))

    def test_rank_cap_is_respected_and_not_an_error_certificate(self):
        store = self.make(config(rank_cap=2,stta_rank=20))
        for z in self.z:
            store.capture(z)
        answer = store.recover(self.weights,1e-12)
        self.assertEqual(store.target_rank,2)
        self.assertLessEqual(max(answer.ranks),2)
        self.assertFalse(store.stats['stta_error_certified'])

    def test_spilled_samples_match_ram_and_cleanup_is_owned(self):
        with tempfile.TemporaryDirectory() as folder:
            sentinel = Path(folder)/'keep.txt'
            sentinel.write_text('user data')
            ram = self.make()
            disk = self.make(config(stta_cache_mib=0,_stta_spill_dir=folder))
            for z in self.z:
                ram.capture(z)
                disk.capture(z)
            self.assertEqual(disk.sample_bytes,0)
            self.assertEqual(disk.stats['spilled_count'],3)
            self.assertEqual(disk.total_sample_bytes,ram.total_sample_bytes)
            path = disk._owned_directory
            actual = dense(disk.recover(self.weights,1e-12))
            expected = dense(ram.recover(self.weights,1e-12))
            self.assertTrue(torch.equal(actual,expected))
            self.assertGreater(disk.stats['disk_bytes_read'],0)
            disk.close()
            self.assertFalse(path.exists())
            self.assertEqual(sentinel.read_text(),'user data')
            self.assertEqual(disk.storage_bytes,0)
            with self.assertRaises(RuntimeError):
                disk.recover(self.weights,1e-12)

    def test_capture_guard_runs_before_retaining_a_sample(self):
        store = self.make()
        with patch('experiments.neumann_three_pc_20261029.streamed_solution.guard',
                   side_effect=MemoryError('simulated allocation refusal')):
            with self.assertRaises(MemoryError):
                store.capture(self.z[0])
        self.assertEqual(len(store.samples),0)
        self.assertEqual(store.stats['captures'],0)

    def test_map_budget_and_invalid_inputs(self):
        with self.assertRaises(MemoryBudgetExceeded):
            self.make(config(basis_mib=0))
        store = self.make()
        with self.assertRaises(ValueError):
            store.recover([1],1e-12)
        store.capture(self.z[0])
        with self.assertRaises(ValueError):
            store.recover([float('nan')],1e-12)
        with self.assertRaises(ValueError):
            store.recover([1],-1.)

    def test_zero_weighted_sum_recovers_zero(self):
        store = self.make()
        store.capture(self.z[0])
        answer = store.recover([0.],1e-12)
        self.assertEqual(float(torch.linalg.vector_norm(dense(answer))),0.)


if __name__ == '__main__':
    unittest.main()
