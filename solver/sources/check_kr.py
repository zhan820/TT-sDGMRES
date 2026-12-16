def audit_kr(dev,seed):
    import torch, math
    from engine import make_bounded_sketch,apply_operator_chain
    from suite_models import _dense,build,power_mpo
    small=build('poisson',5,3,dev)
    b=small['b']
    checks={}
    for offset in [31,59]:
        m=make_bounded_sketch('ttstack_r1',small['shape'],480,seed+offset)
        ref=make_bounded_sketch('kr',small['shape'],480,seed+offset)
        assert all(torch.equal(c[:,0,:,0],q) for c,q in zip(m.cores,ref.factors))
        assert m.scale==ref.scale and m.blocks==480
        design=torch.einsum('si,sj,sk->sijk',*ref.factors).reshape(480,-1).to(dev)/math.sqrt(480)
        m.cores=tuple(t.to(dev) for t in m.cores)
        op=small['A_operator']
        norm=torch.linalg.vector_norm
        for idx,(u,y) in enumerate([(m.apply(b),_dense(b)),
                (apply_operator_chain(m,power_mpo(small['local'],2),b,1),op@(op@_dense(b)))]):
            v=design@y
            e=float(norm(u-v)/norm(v))
            assert e<1.e-11,e
            checks['kr_%s_%s'%(offset,idx)]=e
    return checks
