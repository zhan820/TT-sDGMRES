"""Rebuild the paper's CPU benchmark from its pinned TT-sDGMRES bundles."""
import argparse, base64, hashlib, json, os, subprocess, sys, tempfile, zlib
from pathlib import Path
import highdim as h
import pc20

HERE=Path(__file__).resolve().parent
DEST=h.OUT/'amen_cpu'
CASES=['neumann','repair','convection']


def build(case,small):
    if case=='convection':
        blob,_=pc20.heat_bundle(pc20.bundle(small,4,3)[0])
    else:
        blob,_=h.bundle(small,4,3)
        if case=='repair':
            blob,_=h.fullspan(h.structured(blob)[0])
    app=json.loads(zlib.decompress(base64.b64decode(blob)))
    f=app['files']
    if not small:
        # The A100 build hard-codes the target in these four device adapters.
        # Use their matching CPU implementations, keeping all full-size parameters.
        cpu=json.loads(zlib.decompress(base64.b64decode(h.bundle(True,4,3)[0])))['files']
        for key in ('experiments/sketch_comparison_20261018/problem_solver.py',
                    'experiments/sketch_comparison_20261018/sketches.py',
                    'experiments/ttstack_paper_sync_20261018/fused_sketch.py','original_krp.py'):
            assert f[key].replace('cuda','cpu')==cpu[key].replace('cuda','cpu')
            f[key]=cpu[key]
    # Streaming QR avoids storing a complete TT of A(b-Ax). No truncation.
    src=f['suite_solver.py']
    a=src.index('    def true_residual(')
    b=src.index('    def checkpoint(',a)
    src=src[:a]+'''    def true_residual(problem, xx, denominator):
        from amen20_worker import residual_norm
        return residual_norm(problem['action'](problem['b']), problem['powers'][2], xx)/denominator

'''+src[b:]
    src=src.replace(' in replay:\n'," in (replay if cfg['replay'] else []):\n")
    src=src.replace('    assert len(points)==len(columns)+1',"    assert not cfg['replay'] or len(points)==len(columns)+1")
    assert "if cfg['replay']" in src
    f['suite_solver.py']=src
    config=app['config']
    config.update(device='cpu',history=True,strategy='hist',nswp=40,case=case,smoke=small,
                  methods=['amen','tt_sdgmres'])
    return f,config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal',action='store_true',help='Run 20^20 on the local CPU; otherwise check 4^3 only')
    parser.add_argument('--cases',nargs='+',choices=CASES,default=CASES)
    parser.add_argument('--seeds',nargs='+',type=int,default=None)
    parser.add_argument('--methods',nargs='+',choices=['amen','tt_sdgmres'],default=None)
    parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args()
    out=DEST if args.formal else DEST/'check'
    out.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             PYTHONIOENCODING="utf-8",NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    for case in args.cases:
        files,cfg=build(case,not args.formal)
        cfg.update(seeds=args.seeds or cfg['seeds'],methods=args.methods or cfg['methods'],
                   cpu=os.environ.get('PROCESSOR_IDENTIFIER','CPU'),retry_failed=args.retry_failed)
        sha=hashlib.sha256()
        for k,v in sorted(files.items()):
            sha.update(k.encode()+v.encode())
        for k in ['amen20.py','amen20_worker.py','amen20_solver.py']:
            sha.update((HERE/k).read_bytes())
        cfg.update(source_sha256=sha.hexdigest())
        with tempfile.TemporaryDirectory(prefix='amen20_') as folder:
            base=Path(folder).resolve()
            for k,v in files.items():
                path=(base/k).resolve()
                assert base in path.parents
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_bytes(v.encode())
            (base/'config.json').write_text(json.dumps(cfg),encoding='utf8')
            print('BEGIN',case,cfg['n'],cfg['d'],cfg['seeds'],flush=True)
            subprocess.run([sys.executable,'-B','-u',str(HERE/'amen20_worker.py'),str(out)],
                           cwd=base,env=env,check=True)

if __name__=='__main__':
    main()
