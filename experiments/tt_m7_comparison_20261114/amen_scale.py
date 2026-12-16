"""Run time to the same solution accuracy. Does not change the residual-based benchmark."""
from pathlib import Path
import sys, os, tempfile, subprocess, json, hashlib, argparse
import amen20

HERE=Path(__file__).resolve().parent
DEST=amen20.h.OUT/'amen_equal'
SIZES=[(20,d) for d in [20,16,12,8,4]]+[(n,5) for n in [4,8,16,32]]


def patch(case,small,pilot=False):
    heat=(case=='neumann' and not pilot)
    files,cfg=amen20.build('convection' if heat else case,small)
    cfg.update(case=case,cases=[case],heat_pc=(heat or case=='convection'))
    s=files['suite_solver.py']
    if heat:
        files['pc20_core.py']=files['pc20_core.py'].replace("heat=p['name']=='convection'","heat=True")
        s=s.replace("Cpre=lambda v:pre(v) if p['name']=='convection' else pre(p['action'](v))",
                    "Cpre=lambda v:pre(v)")
        assert 'Cpre=lambda v:pre(v)\n' in s
    # Test each candidate, but leave the production random stream untouched
    # between the same nominal checkpoints as in the original residual run.
    i=s.index('    def true_residual(')
    j=s.index('    for j in range(limit):',i)
    s=s[:i]+'''    trace=[dict(step=0,seconds=0.,solution_rel=1.,rank=0)]
    probe_elapsed=0.
    ls_s=check_s=reconstruction_s=0.
    status='iteration_limit'
    last_full=None
    last_probe_cost=0.
    last_error=1.
'''+s[j:]
    i=s.index('        ls_s += _stamp() - tm',s.index('    for j in range(limit):'))
    j=s.index('        if k == limit:',i)
    s=s[:i]+'''        ls_s += _stamp() - tm
        t_probe=_stamp()
        scheduled=(k % period==0 or sk <= tol or k==limit)
        if scheduled:
            recon=final
        else:
            state,previous=snapshot()
            recon=factory(seed+1000003,cap)
            recon.history=cfg['history']
            recon.stats.update(forced_splits=0,forced_calls=0,at_limit_calls=0)
            recon.previous=previous
            if state is not None:
                recon.generator=torch.Generator(device=original['b'].device)
                recon.generator.set_state(state)
        last_full=None
        last_full=recon.sum_round(basis[:k],y.tolist(),solution_eps)
        t_rec=_stamp()
        reconstruction_s+=t_rec-t_probe
        last_error=cfg['assess'](last_full)['eta']
        t_now=_stamp()
        if not math.isfinite(last_error):
            raise FloatingPointError('Invalid solution error')
        check_s+=t_now-t_rec
        last_probe_cost=0. if scheduled else t_rec-t_probe
        peak_solution_rank=max(peak_solution_rank,max(last_full.ranks))
        trace.append(dict(step=k,solution_rel=last_error,sketch_residual=sk,
                     rank=max(last_full.ranks),basis_rank=max(basis[j].ranks),
                     seconds=t_rec-start-probe_elapsed-check_s+(t_now-t_rec),
                     monitored_s=t_now-start,scheduled=scheduled))
        if last_error<=tol:
            status='converged'
            break
        probe_elapsed+=last_probe_cost
        if k % 20==0 or (cfg['case']=='convection' and k>=6):
            print('STEP',k,max(basis[j].ranks),'%.3g'%last_error,'%.2f'%elapsed(),flush=True)
        if elapsed() >= seconds:
            status='time_limit'
            break
'''+s[j:]
    s=s[:s.index('    if trace[-1][\'step\'] < len(columns):')]+'''
    wall=_stamp()-start
    if status!='converged':
        probe_elapsed=max(0.,probe_elapsed-last_probe_cost)
    return dict(_solution=last_full,trace=trace,steps=len(columns),status=status,
                peak_rank=max(peak_basis_rank,peak_solution_rank),peak_basis_rank=peak_basis_rank,
                peak_solution_rank=peak_solution_rank,main_rows=arm['main_rows'],
                check_s=check_s,extra_reconstruction_s=probe_elapsed,all_reconstruction_s=reconstruction_s,
                seconds=wall-probe_elapsed-check_s,monitored_s=wall,pre_error=last_error,
                sketch_residual=sk,peak_basis_bytes=basis_bytes,setup_s=setup_s,
                round_stats=local.stats,pc_apply_s=locals().get('pcstats',{}).get('pc_apply_s',0.))
'''
    files['suite_solver.py']=s
    # Preserve TorchTT's sweep, initialization, enrichment and internal tolerance.
    # Its observation callback is now an external solution-error oracle.
    src=(HERE/'amen20_solver.py').read_text(encoding='utf8')
    src=src.replace('Nonfinite AMEn global diagnostic','Invalid solution error')
    src=src.replace('Nonfinite AMEn transformed residual','Invalid solution error')
    src=src.replace('eps=tol * .1','eps=job["amen_eps"]').replace('local_tol=tol * .1','local_tol=job["amen_eps"]')
    files['scale_amen_impl.py']=src.replace('_HERE = Path(__file__).resolve().parent','_HERE = Path('+repr(str(HERE))+')')
    for k in ('scale_amen_impl.py','suite_solver.py'):
        compile(files[k],k,'exec')
    return files,cfg


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal',action='store_true')
    parser.add_argument('--pilot',action='store_true',help='Old calibration only, without the Neumann PC')
    parser.add_argument('--cases',nargs='+',default=amen20.CASES,choices=amen20.CASES)
    parser.add_argument('--sizes',nargs='+',help='nxd, for example 20x12')
    parser.add_argument('--seeds',nargs='+',type=int,default=[20261114,20261115,20261116])
    parser.add_argument('--methods',nargs='+',choices=['amen','tt_sdgmres'],default=['amen','tt_sdgmres'])
    opt=parser.parse_args()
    sizes=[tuple(map(int,z.split('x'))) for z in opt.sizes] if opt.sizes else SIZES
    if not opt.formal:
        sizes=[(4,3),(5,4)]
        opt.seeds=opt.seeds[:1]
    out=DEST if opt.pilot else DEST/'matched'
    if not opt.formal:
        out=out/'check'
    out.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
             PYTHONIOENCODING="utf-8",NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
    for case in opt.cases:
        files,cfg=patch(case,not opt.formal,opt.pilot)
        eps=1.e-10 if case=='neumann' and not opt.pilot else 1.e-7
        cfg.update(sizes=sizes,seeds=opt.seeds,methods=opt.methods,amen_eps=eps,period=10,
                   replay=False,hardware='AMD Ryzen 5 6600H',precision='FP64')
        sig=hashlib.sha256()
        for key in sorted(files):
            sig.update(files[key].encode())
        for name in ['amen_scale.py','amen_scale_worker.py','amen20_worker.py','amen20_reference.py']:
            sig.update((HERE/name).read_bytes())
        cfg['source_sha256']=sig.hexdigest()
        with tempfile.TemporaryDirectory(prefix='amen_equal_') as dirname:
            base=Path(dirname).resolve()
            for key,content in files.items():
                file=(base/key).resolve()
                assert base in file.parents
                file.parent.mkdir(exist_ok=True,parents=True)
                file.write_bytes(content.encode())
            (base/'config.json').write_text(json.dumps(cfg),encoding='utf8')
            subprocess.run([sys.executable,'-B','-u',str(HERE/'amen_scale_worker.py'),str(out)],
                           cwd=base,env=env,check=True)

if __name__=='__main__':
    main()
