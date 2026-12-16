"""Patch the archived Fig. 5.3 overflow generator before packaging Colab.

Run this file directly for a CPU-only explicit matrix check on 3^4 states.
All modifications live inside the original two in-memory source strings.
"""
import math


def adapt(files, theta):
    """Use one conditional transfer probability per full queue, in place."""
    theta = float(theta)
    if not math.isfinite(theta) or not 0. <= theta <= 1.:
        raise ValueError("theta must be a probability")

    def change(src, before, after, expected=1):
        if src.count(before) != expected:
            raise ValueError("Unexpected archived source at " + before)
        return src.replace(before, after)

    # The 0->1 MPO channel enters the overflow path. Each 1->1 passes
    # another full queue. The final 1->2 transition adds the arrival.
    model = files["chain_models.py"]
    model = change(model, "self.arrivals=np.linspace(1.2,.7,d)",
                   f"self.theta={theta!r}\n            self.arrivals=np.linspace(1.2,.7,d)")
    model = change(model, "float(self.arrivals[j])*F", "float(self.arrivals[j])*self.theta*F")
    model = change(model, "=F,torch.tensor(B),eye", "=self.theta*F,torch.tensor(B),eye")
    model = change(model, "theta=1., capacity=n-1", "theta=self.theta, capacity=n-1")
    model = change(model, "self.arrivals[i]*x[aa]", "self.arrivals[i]*self.theta**(j-i)*x[aa]", 2)
    model = change(model, "self.arrivals[i]*(x[bb]-x[aa])",
                   "self.arrivals[i]*self.theta**(j-i)*(x[bb]-x[aa])")

    # Ordinary DGMRES(40) and the independent final check both call @.
    # The optional Triton path uses the same FP64 scalar buffer. This
    # avoids silently promoting a rounded single-precision literal.
    fast = files["fast_stencil.py"]
    fast = change(fast, "self.coupling = torch.tensor([self.gamma],",
                  "self.theta = float(model.theta) if self.name == 'overflow' else 0.\n"
                  "        self.coupling = torch.tensor([self.theta if self.name == 'overflow' else self.gamma],")
    fast = change(fast, "alpha=self.arrivals[i])", "alpha=self.arrivals[i]*self.theta**(j-i))")
    fast = change(fast, "# At a full queue the forward difference vanishes and all\n"
                  "                # arrivals, including redirected arrivals, go to the next one.",
                  "# At a full queue, pass theta times the effective arrival rate.")
    fast = change(fast, "carry = tl.where(coord == SIDE-1, rate, 0.0)",
                  "carry = tl.where(coord == SIDE-1, tl.load(Gamma) * rate, 0.0)")
    compile(model, "chain_models.py", "exec")
    compile(fast, "fast_stencil.py", "exec")
    files.update({"chain_models.py": model, "fast_stencil.py": fast})
    return files


def check():
    """Enumerate the first available downstream queue for each arrival."""
    import base64
    import json
    import re
    import subprocess
    import sys
    import tempfile
    import zlib
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    nb = root / "output/experiments/tt_m7_comparison_20261114/overflow_comparison/Overflow_Comparison.ipynb"
    src = next("".join(c["source"]) for c in json.loads(nb.read_text(encoding="utf8"))["cells"]
               if c["cell_type"] == "code")
    blob = re.search(r"results=run\('([^']+)'", src).group(1)
    base = json.loads(zlib.decompress(base64.b64decode(blob)))["files"]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, source in base.items():
            path = folder / name
            assert folder.resolve() in path.resolve().parents
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(source, encoding="utf8")
        for theta in (0., .001, .01, .05, 1.):
            files = adapt(base.copy(), theta)
            for name in ("chain_models.py", "fast_stencil.py"):
                (folder / name).write_text(files[name], encoding="utf8")
            subprocess.run([sys.executable, "-B", "-c", _CHECK, str(theta)], cwd=tmp, check=True)


_CHECK = r"""
import numpy as np, sys, torch
from chain_runner import build, precheck, tt
from chain_models import Problem
from fast_stencil import make_matvec
theta = float(sys.argv[1])
n,d = 3,4
p = build('overflow',n,d,'cpu')
assert p['metadata']['params']['theta'] == theta
model = Problem('overflow',n=n,d=d,seed=20261121)
op = p['A_operator']
assert op.coupling.dtype == torch.float64 and op.coupling.item() == theta
shape=(n,)*d
N=n**d
A=np.zeros((N,N))
for row,x in enumerate(np.ndindex(shape)):
    for start,arrival in enumerate(np.linspace(1.2,.7,d)):
        if x[start]>0:
            y=list(x)
            y[start]-=1
            A[row,np.ravel_multi_index(y,shape)] -= 1.
        rate=arrival
        for j in range(start,d):
            if x[j]<n-1:
                y=list(x)
                y[j]+=1
                A[row,np.ravel_multi_index(y,shape)] -= rate
                break
            rate*=theta
    A[row,row]=-A[row].sum()
mpo=model.op[0][0]
for g in model.op[1:]:
    mpo=torch.tensordot(mpo,g,dims=([-1],[0]))
mpo=mpo[...,0].permute(0,2,4,6,1,3,5,7).reshape(N,N).numpy()
assert np.array_equal(tt.to_dense(p['b'].cores).numpy(),np.arange(N)%n==n-1)
eye=np.eye(N)
mv=make_matvec(op,torch.from_numpy(eye[0]))
checks=dict(precheck(p))
checks.update(mpo=np.max(abs(mpo-A)),
    stencil=np.max(abs(np.stack([mv(torch.from_numpy(x)).numpy() for x in eye])-A.T)),
    numpy=np.max(abs(np.stack([model.dense_action(x) for x in eye])-A.T)),
    transpose=np.max(abs(np.stack([model.dense_action(x,True) for x in eye])-A)))
print('CPU explicit 3^4',theta,checks,flush=True)
assert max(checks.values())<2e-13
"""


if __name__ == "__main__":
    check()
