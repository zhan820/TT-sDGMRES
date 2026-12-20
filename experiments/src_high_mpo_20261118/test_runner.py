import unittest
import numpy as np
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('high_mpo_benchmark',Path(__file__).with_name('run_benchmark.py'))
run=importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


class RunnerTests(unittest.TestCase):
    def test_qr_compaction_preserves_initial_vector(self):
        p=run.setup_problem(n=3,d=3,terms=4,seed=102)
        g=p['action'](p['b'])
        reduced=run.compact_exact(g)
        expected=run.tt_to_dense(g)
        actual=run.tt_to_dense(reduced)
        self.assertLess(np.linalg.norm(actual-expected)/np.linalg.norm(expected),2e-13)
        self.assertLessEqual(max(reduced.ranks),3)
        independent=p['dense_action'](run.tt_to_dense(p['b']))
        self.assertLess(np.linalg.norm(actual-independent)/np.linalg.norm(independent),2e-13)

    def test_fused_squared_operator_and_reference_check(self):
        p=run.setup_problem(n=3,d=3,terms=4,seed=102)
        x=p['reference']
        sketch=run.make_bounded_sketch('otts_r8',p['shape'],16,777,max_workspace_bytes=64*1024**2)
        direct=run.apply_operator_chain(sketch,p['operator_cores'],x,2).numpy()
        explicit=sketch.apply(run.compact_exact(p['action'](p['action'](x)))).numpy()
        self.assertLess(np.linalg.norm(direct-explicit)/np.linalg.norm(explicit),2e-12)
        bd=run.tt_to_dense(p['b'])
        denom=np.linalg.norm(p['dense_action'](bd))
        diagnostics=run.diagnose(p,x,bd,denom)
        self.assertLess(diagnostics['transformed_rel_residual'],2e-12)
        self.assertLess(diagnostics['drazin_forward_error'],2e-12)


if __name__=='__main__':
    with run.threadpool_limits(limits=1):
        unittest.main()
