# 图 5.4(b)  7^7 溢出排队模型。单独运行此单元格，要求 NVIDIA L4。
# 全向量 Arnoldi，两遍完全正交化。对第三展开矩阵直接做 SVD，不作 TT 截断。
def queue_rank54():
    import torch as t, json, hashlib
    gpu=t.cuda.get_device_name(0) if t.cuda.is_available() else 'CPU'
    print('DEVICE',gpu,'Torch',t.__version__,'CUDA',t.version.cuda,flush=True)
    if 'L4' not in gpu.split(): raise RuntimeError('L4 required. No measurements started.')
    import numpy as np
    lam=np.linspace(1.2,.7,7).tolist()
    shape=(7,)*7
    device='cuda:0'
    def A(x,theta):
        out=t.zeros_like(x)
        h=t.zeros_like(x)
        for i in range(7):
            h.add_(lam[i])
            u,v,q=[a.movedim(i,0) for a in (x,out,h)]
            diff=u[:-1]-u[1:]
            v[:-1].addcmul_(q[:-1],diff)
            v[1:].sub_(diff)
            q[:-1].zero_()
            q[-1].mul_(theta)
        return out
    b=t.zeros(shape,device=device,dtype=t.float64)
    b[...,6]=1.
    norm=t.linalg.vector_norm
    results=[]
    for theta in (1.,.2,.05,0.):
        assert norm(A(t.ones_like(b),theta)).item()==0
        w=A(b,theta).flatten()
        eff=b.new_full(shape,.7)
        for i in range(6):
            eff[(slice(None),)*i+(6,)*(6-i)+(slice(None),)]+= (lam[i])*theta**(6-i)
        ref=b.clone()
        ref[...,5]=-eff[...,5]
        assert (w.reshape(shape)-ref).abs().max().item()<1.e-12
        V=b.new_empty((25,b.numel()))
        r8,r6=[],[]
        for j in range(25):
            v=V[j]
            v.copy_(w/norm(w))
            Q=V[:j+1]
            s=t.linalg.svdvals(v.view(343,2401).T.contiguous(),driver='gesvd')
            assert abs(s.square().sum().item()-1.)<1e-10
            tail=s.flip(0).square().cumsum(0)
            r8.append(int((tail>1e-16*tail[-1]).sum().item()))
            r6.append(int((tail>1e-12*tail[-1]).sum().item()))
            w=A(v.view(shape),theta).flatten()
            beta=norm(w)
            for _ in range(2):
                w-=Q.T@(Q@w)
            ratio=(norm(w)/beta).item()
            if ratio<1e-12 or (theta==0. and j+1==6): break
        defect=norm(Q@Q.T-t.eye(len(Q),device=device,dtype=t.float64)).item()
        assert defect<1.e-9 and (theta!=0 or r8==[1]*6)
        print('TH',theta,'orth',format(defect,'.9g'),'rel',format(ratio,'.9g'),flush=True)
        print('R8',','.join(map(str,r8)),flush=True)
        print('R6',','.join(map(str,r6)),flush=True)
        results.append([r8,r6])
    print('Q54 SHA',hashlib.sha256(json.dumps(results,separators=(',',':')).encode()).hexdigest())
    return results
q54_result = queue_rank54()
