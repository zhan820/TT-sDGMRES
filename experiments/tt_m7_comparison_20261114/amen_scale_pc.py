"""Scale the existing heat preconditioner by the 1D spectral gap on both PDEs."""
import sys
from pathlib import Path
import amen_scale as base

original_patch=base.patch
def scaled(case,small,pilot=False):
    assert not pilot
    files,job=original_patch(case,small)
    if case in ('convection','neumann'):
        mod=files['pc20_core.py']
        assert 'tau=.62' in mod
        mod=mod.replace('tau=.62',"""tau=-np.log(cfg['tol'])*(2./3.)/lo
        print('HEAT',p['shape'][0],len(p['shape']),lo,tau,flush=True)""")
        mod=mod.replace('leggauss(9)','leggauss(11)').replace('geomspace(3./hi,tau,7)','geomspace(3./hi,tau,10)')
        mod=mod.replace('eps=1.e-12 if j<2 else 1.e-9','eps=1.e-12')
        mod=mod.replace("        if heat and j:","""        if j==0:
            x=core.ttn_axpy(x,one,-float(core.ttn_inner(pi,x)),eps=None)
            x=core.ttn_round(x,eps)
        if heat and j:""")
        files['pc20_core.py']=mod
        source=files['suite_solver.py'].replace("if k % 20==0 or (cfg['case']=='convection' and k>=6):","if k>0:")
        source=source.replace('pc_apply_s=locals()', 'pc_setup_s=pcstats["pc_setup_s"],pc_apply_s=locals()')
        files['suite_solver.py']=source
        job.update(heat_rule='exp(-tau*gap)=tol^(2/3)',heat_panels=10,heat_order=11,
                   heat_round_eps=1e-12,heat_center_rhs=True)
    return files,job


if __name__=='__main__':
    base.patch=scaled
    base.DEST=base.DEST/'gap'
    if '--cases' not in sys.argv:
        sys.argv.extend(['--cases','neumann','convection'])
    base.main()
