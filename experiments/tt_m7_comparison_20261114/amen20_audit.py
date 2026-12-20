"""Audit saved TT solutions outside both clocks. No call to a solver."""
import argparse, hashlib, json, math, os, subprocess, sys, tempfile
from pathlib import Path


def audit():
    from amen20_worker import problem, stable_norm, core, torch, np
    from amen20_reference import build_reference
    import time
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    core.configure_tt('cpu')
    case,out=sys.argv[2],Path(sys.argv[3])
    rows=sorted(out.glob(case+'_*.npz'))
    if not rows:
        return
    cfg=json.loads(rows[0].with_suffix('.json').read_text(encoding='utf8'))['config']
    p,pi,one,_=problem(case,cfg['n'],cfg['d'])
    start=time.perf_counter()
    ref,checks=build_reference(p,pi,case)
    checks['seconds']=time.perf_counter()-start
    checks['source_sha256']=hashlib.sha256(Path(__file__).with_name('amen20_reference.py').read_bytes()).hexdigest()
    print(case,checks,flush=True)
    folder=out/'references'
    folder.mkdir(exist_ok=True)
    (folder/(case+'.json')).write_text(json.dumps(checks,indent=2,allow_nan=False),encoding='utf8')
    for path in rows:
        dest=path.with_suffix('.json')
        record=json.loads(dest.read_text(encoding='utf8'))
        assert record['case']==case and int(record['size'])==math.prod(p['shape'])
        with np.load(path,allow_pickle=False) as archive:
            x=core.TTN([torch.from_numpy(archive['arr_'+str(j)]) for j in range(len(p['shape']))])
        assert list(x.ranks)==record['ranks']
        err=stable_norm(core.ttn_axpy(x,ref,-1.,eps=None))/stable_norm(ref)
        if cfg['smoke']:
            assert abs(record['dense_solution_rel']-err)<1.e-10
        print(path.stem,err)
        record.update(solution_rel=err,reference='separable_heat_gauss',
                      refinement_rel=checks['refinement_rel'],ref_check=checks['centered_rel'])
        tmp=dest.with_suffix('.part')
        tmp.write_text(json.dumps(record,indent=1,allow_nan=False),encoding='utf8')
        tmp.replace(dest)


def run():
    import amen20
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal',action='store_true')
    args=parser.parse_args()
    dest=amen20.DEST if args.formal else amen20.DEST/'check'
    env=dict(os.environ,MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             PYTHONIOENCODING="utf-8",CUDA_VISIBLE_DEVICES="")
    for case in ['neumann','convection']:
        files,_=amen20.build(case,not args.formal)
        with tempfile.TemporaryDirectory(prefix='amen_ref_') as folder:
            base=Path(folder).resolve()
            for k,v in files.items():
                path=(base/k).resolve()
                assert base in path.parents
                path.parent.mkdir(exist_ok=True,parents=True)
                path.write_bytes(v.encode())
            subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'_audit',case,str(dest)],
                           cwd=base,env=env,check=True)

if __name__=='__main__':
    audit() if sys.argv[1:2]==['_audit'] else run()
