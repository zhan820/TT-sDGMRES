"""Two index-one Drazin problems. No global vectors in the timed solve or large audits."""
from pathlib import Path
import math, time, sys, json, gc, traceback
sys.path.insert(0,str(Path(__file__).resolve().parent/'experiments'/'tt_m7_comparison_20261114'))
from engine import core, stable_norm, torch, np
from suite_models import apply_mpo, power_mpo, _product
from suite_solver import tensor


def chain_cost(grid, linear, pairs):
    """Exact TT for sum linear[i]*grid_i + sum pairs[i]*grid_i*grid_{i+1}."""
    cores = []
    for i, weight in enumerate(linear):
        g = grid.new_zeros((3, len(grid), 3))
        g[0,:,0] = g[2,:,2] = 1.
        g[0,:,1], g[0,:,2] = grid, weight*grid
        if i:
            g[1,:,2] = pairs[i-1]*grid
        if i == 0:
            g = g[0:1,:,:]
        if i == len(linear)-1:
            g = g[:,:,2:]
        cores.append(g.contiguous())
    return core.TTN(cores)


def make_problem(name, n, d, dev):
    if min(n,d)<2:
        raise ValueError("Need at least two modes and two grid values")
    eye = torch.eye(n, device=dev, dtype=torch.float64)
    ones = eye.new_ones(n)
    unif = _product([ones/math.sqrt(n)]*d)
    ref = None
    if name == 'neumann':
        diff = eye[1:]-eye[:-1]
        local = torch.stack([n*n*(diff.T@diff)]*d)
        point = _product([eye[(n-1)//2]]*d)
        b = core.ttn_axpy(point,unif,1.,eps=None)
        centered = core.ttn_axpy(point,unif,-1/math.sqrt(n**d),eps=None)
        pi = _product([ones/n]*d)
    elif name == 'repair':
        m = n-1
        grid = torch.arange(n,device=dev,dtype=torch.float64)
        rho = torch.linspace(1.,1.5,d,device=dev,dtype=torch.float64)
        fail, repair = .1*(m-grid), .9*grid
        a0 = torch.diag(fail+repair)-torch.diag(fail[:-1],1)-torch.diag(repair[1:],-1)
        local = rho[:,None,None]*a0
        b = chain_cost(grid,[1.]*d,[1./m]*(d-1))
        degree = [1]+[2]*(d-2)+[1]
        ref = chain_cost(grid-.1*m,[(1+.1*h)/rho[i] for i,h in enumerate(degree)],
                         1/(m*(rho[:-1]+rho[1:])))
        pi1 = eye.new_tensor([math.comb(m,j)*.1**j*.9**(m-j) for j in range(n)])
        pi = _product([pi1]*d)
        mean = m*(.1*d+.01*(d-1))
        centered = core.ttn_axpy(b,unif,-mean*math.sqrt(n**d),eps=None)
    else:
        raise ValueError(name)
    powers={p:power_mpo(local,p) for p in (1,2)}
    def power(x,p):
        return apply_mpo(powers[p],x)
    return dict(shape=(n,)*d,index=1,local=local,powers=powers,b=b,
                action=lambda x:power(x,1),power=power), (ref,pi,centered)


def examine(p, oracle, x, small):
    # Independent identity: A b - A^2 x using an exact bond-3 MPO.
    ref,pi,centered=oracle
    n, d = p['shape'][0],len(p['shape'])
    norm = stable_norm
    sub = lambda x,y:core.ttn_axpy(x,y,-1.,eps=None)
    g=p['action'](p['b'])
    out=dict(audit_rel=norm(sub(g,p['power'](x,2)))/norm(g),
             centered_rel=norm(sub(centered,p['action'](x)))/norm(centered),
             null_rel=abs(core.ttn_inner(pi,x))*math.sqrt(n**d)/max(norm(x),1.e-300))
    if ref is not None:
        out['solution_rel']=norm(sub(x,ref))/norm(ref)
        out['oracle_check']=norm(sub(p['action'](ref),centered))/norm(centered)
        if out['oracle_check']>1e-10:
            raise ValueError(out)
    if small:
        if n**d>100_000 or x.device.type!='cpu':
            raise RuntimeError('Full-vector audit restricted to small CPU tests')
        from suite_models import _dense
        from scipy.fft import dctn,idctn
        def apply(z):
            t=z.reshape(p['shape'])
            acc=torch.zeros_like(t)
            for i,h in enumerate(p['local']):
                acc+=torch.tensordot(h,t,dims=([1],[i])).movedim(0,i)
            return acc.flatten()
        u, b = _dense(x), _dense(p['b'])
        vn=torch.linalg.vector_norm
        gx=apply(b-apply(u))
        out['dense_rel']=float(vn(gx)/vn(apply(b)))
        if ref is None:
            # Exact Neumann inverse on the mean-zero space, only for the small audit.
            omega=4.*n*n*np.sin(np.pi*np.arange(n)/(2*n))**2
            spec=sum(omega.reshape([n if j==i else 1 for j in range(d)]) for i in range(d))
            spec.flat[0]=np.inf
            exact=idctn(dctn(b.numpy().reshape(p['shape']),norm='ortho')/spec,norm='ortho')
            out['solution_rel']=float(np.linalg.norm(u.numpy()-exact.ravel())/np.linalg.norm(exact))
        else:
            j=np.indices(p['shape']).reshape(d,-1)
            actual=j.sum(0)+(j[1:]*j[:-1]).sum(0)/(n-1)
            np.testing.assert_allclose(actual,b.numpy(),atol=1e-12)
            np.testing.assert_allclose(apply(_dense(ref)).numpy(),actual-(n-1)*(.1*d+.01*(d-1)),atol=1e-10)
    return out


def serial(obj):
    if isinstance(obj,np.generic):
        return obj.item()
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))


@torch.inference_mode()
def run():
    cfg=json.loads(Path('config.json').read_text(encoding='utf-8'))
    dev=cfg['device']
    small=cfg['smoke']
    torch.set_default_dtype(torch.float64)
    core.configure_tt(dev)
    if small:
        assert dev=='cpu' and cfg['n']**cfg['d']<=100_000
        hardware='CPU smoke'
    else:
        assert dev=='cuda' and cfg['n']==cfg['d']==20
        hardware=torch.cuda.get_device_name()
        if cfg['card'].upper() not in hardware.upper():
            raise RuntimeError('GPU mismatch: '+hardware)
    print("DEVICE",hardware,torch.__version__,flush=True)
    if not small:
        warm,_=make_problem('neumann',5,3,dev)
        for strategy in ('two16','hist'):
            tensor(warm,dict(cfg,maxit=3,period=3,rank_cap=12,history=True,strategy=strategy))
        del warm
    for repeat,seed in enumerate(cfg['seeds']):
      for name in cfg['cases']:
        t=time.perf_counter()
        p,oracle=make_problem(name,cfg['n'],cfg['d'],dev)
        if not small:
            torch.cuda.synchronize()
        problem_s=time.perf_counter()-t
        variants=cfg['variants']
        offset=(seed-20261114)%len(variants)
        for variant in variants[offset:]+variants[:offset]:
            job=dict(cfg,seed=seed,history=variant.endswith('history'),
                     strategy='hist' if variant.startswith('recent') else 'two16')
            gc.collect()
            if not small:
                torch.cuda.empty_cache()
            print('START',name,variant,seed,flush=True)
            try:
                out=tensor(p,job)
                t=time.perf_counter()
                checks=examine(p,oracle,out.pop('_solution'),small)
                if not small:
                    torch.cuda.synchronize()
                seconds=time.perf_counter()-t
                gap=max(abs(checks[k]-out['residual']) for k in ('audit_rel','dense_rel') if k in checks)
                ok=(gap<=max(1.e-10,1.e-5*out['residual']) and
                    max(out['residual'],checks['audit_rel'],checks.get('dense_rel',0),out['sketch_residual'])<=job['tol'])
                out.update(problem_s=problem_s,audit_s=seconds,verification=checks,verified_success=ok)
            except Exception as exc:
                if small:
                    raise
                traceback.print_exc()
                out=dict(verified_success=False,status='failed',error=str(exc)[:500])
            out.update(case=name,variant=variant,config=job,hardware=hardware,seed=seed,
                       torch_version=str(torch.__version__),exact_size=str(cfg['n']**cfg['d']),
                       sketch='BTTS',block_rank=16)
            print('RESULT '+json.dumps(out,default=serial,allow_nan=False),flush=True)


if __name__=='__main__':
    run()
