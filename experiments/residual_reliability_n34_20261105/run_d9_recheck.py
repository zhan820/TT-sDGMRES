"""Re-run the resource-aborted d=9 case with identical numerical parameters.

Old data remain in main_d9. Only diagnostic memory ownership and the resource
time allowance change. No seed, tolerance, sketch width or rank is tuned.
"""
import json
import hashlib
import subprocess
import time
from pathlib import Path
import run_experiment as worker
import diagnostic_memory

ROOT=Path(__file__).resolve().parent


def main():
    print('Waiting for the original batch to release its working memory',flush=True)
    while subprocess.run(['systemctl','is-active','--quiet',
                          'case3-residual-n34-20261105.service']).returncode==0:
        time.sleep(5)
    diagnostic_memory.validate()
    cfg=dict(worker.PRESET,n=34,d=9,max_seconds=14400)
    out=ROOT/'results'/'recheck_d9'
    if (out/'status.json').exists():raise RuntimeError('Recheck exists; do not overwrite measurements')
    manifest={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
              for name in ['run_experiment.py','source_tt.py','source_algorithms.py',
                           'fused_sketch.py','diagnostic_memory.py','run_d9_recheck.py']}
    worker.write_json(ROOT/'recheck_design.json',dict(config=cfg,source_hashes=manifest,
        replaced_run='main_d9',reason='Diagnostic copy/workspace guard aborted at iteration 10',
        changes=['Consume owned diagnostic cores instead of cloning the entire temporary',
                 'Per-group wall time allowance 7200 -> 14400 seconds'],
        unchanged=['problem','seeds','basis generation','TT tolerance','STTA rank and oversampling',
                   'KR rows','reduced least-squares solver','diagnostic tolerance','maxit']))
    worker.actual_check=diagnostic_memory.actual_check
    worker.write_json(ROOT/'results'/'selected_runs.json',dict(main_d9='recheck_d9'))
    result=worker.solve_group(cfg,out,'recheck_d9')
    worker.write_json(ROOT/'recheck_result.json',result)


if __name__=='__main__':main()
