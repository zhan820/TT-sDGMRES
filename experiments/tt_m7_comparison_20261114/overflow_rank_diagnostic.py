"""Figure 5.4, seven queues as in Figure 5.3. Run from the project root.

  python -B experiments/tt_m7_comparison_20261114/overflow_rank_diagnostic.py --check
  python -B experiments/tt_m7_comparison_20261114/overflow_rank_diagnostic.py --plot theta

--check runs a tiny independent 3^4 check. Plotting reads saved data only.
For a fresh 7^7 control on a Colab L4, run only the cell linked by COLAB,
save its output (DEVICE to Q54 SHA) as a UTF-8 text file and pass its path
to --import-l4. The residual data and timings of Figure 5.3 are read-only.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output" / "experiments" / "tt_m7_comparison_20261114" / "overflow_comparison"
RECORDS = DATA / "records.json"
CONTROL = DATA / "arnoldi_unfolding.json"
PROBS = (1., .2, .05, 0.)


def archived():
    """last_basis_rank refers to v_j at this check, not a running maximum."""
    data = json.loads(RECORDS.read_bytes())
    assert len({r["problem"]["operator_hash"] for r in data}) == 1
    assert len({r["problem"]["rhs_hash"] for r in data}) == 1
    series = {}
    for row in data:
        if row["method"] != "tt_sdgmres":
            continue
        cap = row["rank_cap"]
        par = row["problem"]["params"]
        assert row["case"] == "overflow" and row["problem"]["shape"] == [7]*7
        assert par["theta"] == 1 and par["capacity"] == 6 and par["service_rates"] == [1]*7
        np.testing.assert_allclose(par["arrival_rates"], np.linspace(1.2, .7, 7), atol=1e-15, rtol=0)
        assert row["env"]["gpu"] == "NVIDIA L4" and row["round_eps"] == 1e-6
        points = [(t["step"], t["last_basis_rank"], t["solution_rank"], t["basis_bytes"])
                  for t in row["trace"] if t["step"]]
        assert [p[0] for p in points] == list(range(10,301,10))
        assert all(0 < p[1] <= cap and 0 < p[2] <= cap for p in points)
        assert points[-1][-1] == row["peak_basis_bytes"]
        series[cap] = np.asarray(points, dtype=np.int64)
    assert sorted(series) == [200,343]
    for cap in series:
        bonds = [1,7,49,cap,cap,49,7,1]
        elements = 7 * sum(x*y for x,y in zip(bonds, bonds[1:]))
        assert (np.diff(series[cap][6:13,3]) == 10*8*elements).all()
    return series


def apply_A(x, theta):
    out = np.zeros_like(x)
    arrivals = np.zeros_like(x)
    for j,lam in enumerate(np.linspace(1.2, .7, x.ndim)):
        arrivals += lam
        u,v,q = [np.moveaxis(a,j,0) for a in (x,out,arrivals)]
        diff = u[:-1] - u[1:]
        v[:-1] += q[:-1] * diff
        v[1:] -= diff
        q[:-1] = 0.
        q[-1] *= theta
    return out


def numerical_rank(s, eps):
    # Discard the longest suffix allowed by the relative Frobenius tolerance.
    return int(np.count_nonzero(np.cumsum(s[::-1]**2) > eps**2 * np.dot(s, s)))


def arnoldi(n, d, steps, theta):
    shape = (n,)*d
    b = np.zeros(shape)
    b[..., -1] = 1.
    w = apply_A(b,theta).ravel()
    # At theta=0, Ab belongs to the (n-1)-dimensional range of the last queue.
    limit = steps if theta else min(steps, n-1)
    basis = np.empty((limit, b.size))
    rows = []
    for j in range(limit):
        v = basis[j]
        v[:] = w / np.linalg.norm(w)
        Q = basis[:j+1]
        s = np.linalg.svd(v.reshape(n**3, n**(d-3)), compute_uv=False)
        assert abs(np.dot(s,s) - 1) < 1e-10
        rows.append([j+1, numerical_rank(s,1e-8), numerical_rank(s,1e-6)])
        w = apply_A(v.reshape(shape),theta).ravel()
        norm = np.linalg.norm(w)
        for _ in range(2):
            w -= Q.T @ (Q @ w)
        ratio = float(np.linalg.norm(w)/norm)
        if ratio < 1e-12:
            break
    ortho = float(np.linalg.norm(Q @ Q.T - np.eye(len(Q))))
    assert ortho < 1.e-9
    if theta == 0:
        assert len(rows)==n-1 and all(pt[1]==1 for pt in rows)
    return dict(theta=theta, rows=rows, orthogonality_F=ortho, final_ratio=ratio)


def check():
    """Tiny independent state-by-state generator check including service."""
    n,d = 3,4
    x = np.sin(np.arange(n**d).reshape((n,)*d) * .71)
    for th in PROBS:
        ref = np.zeros_like(x)
        for state in np.ndindex(x.shape):
            for j,rate in enumerate(np.linspace(1.2,.7,d)):
                t = list(state)
                if state[j] > 0:
                    t[j] -= 1
                    ref[state] += x[state] - x[tuple(t)]
                q = j
                while q < d and state[q] == n-1:
                    q += 1
                if q < d:
                    t = list(state)
                    t[q] += 1
                    ref[state] += rate * th**(q-j) * (x[state] - x[tuple(t)])
        np.testing.assert_allclose(apply_A(x,th),ref,atol=2e-14,rtol=1e-14)
        v = arnoldi(n,d,6,th)
        assert all(1 <= e[2] <= e[1] <= n for e in v["rows"])
    print("Small model check passed, 3^4.")


COLAB = "overflow_rank_l4.py"


def validate_control(doc):
    assert doc["device"] == "NVIDIA L4"
    assert (doc["n"], doc["d"], doc["unfolding"]) == (7, 7, [343, 2401])
    assert doc["source_sha256"] == hashlib.sha256(RECORDS.read_bytes()).hexdigest()
    assert tuple(g["theta"] for g in doc["groups"]) == PROBS
    results = []
    for g in doc["groups"]:
        j, r8, r6 = np.asarray(g["rows"], dtype=int).T
        assert g["orthogonality_F"] < 1e-9
        assert j.tolist() == list(range(1,26 if g["theta"] else 7))
        assert ((1 <= r6) & (r6 <= r8) & (r8 <= 343)).all()
        if not g["theta"]:
            assert (r8 == 1).all() and g["final_ratio"] < 1e-12
        results.append([r8.tolist(), r6.tolist()])
    raw = json.dumps(results, separators=(",",":")).encode()
    assert hashlib.sha256(raw).hexdigest() == doc["rank_sha256"]


def import_l4(log):
    lines = [s.strip() for s in log.splitlines() if s.strip()]
    assert len(lines) == 14 and lines[0].startswith("DEVICE NVIDIA L4 Torch ")
    assert lines[-1].startswith("Q54 SHA ")
    groups = []
    for i in range(1, 13, 3):
        th, theta, orth, defect, rel, ratio = lines[i].split()
        assert (th,orth,rel) == ("TH","orth","rel")
        assert lines[i+1].startswith("R8 ") and lines[i+2].startswith("R6 ")
        r8, r6 = [list(map(int, s[3:].split(","))) for s in lines[i+1:i+3]]
        assert len(r8) == len(r6)
        rows = [[j+1, a, b] for j,(a,b) in enumerate(zip(r8,r6))]
        groups.append(dict(theta=float(theta), rows=rows, orthogonality_F=float(defect),
                           final_ratio=float(ratio)))
    doc = dict(n=7, d=7, device="NVIDIA L4", colab=COLAB, torch=lines[0].split()[4],
               cuda=lines[0].split()[-1], dtype="float64", svd_driver="gesvd",
               source_sha256=hashlib.sha256(RECORDS.read_bytes()).hexdigest(),
               rank_sha256=lines[-1].split()[-1], unfolding=[343,2401],
               model="A=-Q, v1=Ab/||Ab||_2, b=1[z7=6], zero-based state coordinates",
               arrival_rates=np.linspace(1.2,.7,7).tolist(), service_rates=[1]*7,
               max_steps=25, passes=2, breakdown_tol=1e-12,
               columns=["j","rank_1e-8","rank_1e-6"], groups=groups)
    validate_control(doc)
    CONTROL.write_text(json.dumps(doc,indent=2)+"\n",encoding="utf8")
    print("L4 ranks verified:", doc["rank_sha256"])


def draw(mode, out):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    sys.path.insert(0,str(ROOT))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    series = archived()
    out.mkdir(exist_ok=True, parents=True)
    control = {}
    if mode == "theta":
        doc = json.loads(CONTROL.read_bytes())
        validate_control(doc)
        control = {g["theta"]:np.asarray(g["rows"]) for g in doc["groups"]}
        assert set(control)==set(PROBS)
    with (out/"rank_diagnostic.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n","d","theta","method","cap","j","basis_rank","solution_rank",
                         "basis_bytes","r3_svd_eps_1e-8","r3_svd_eps_1e-6"])
        for cap,points in sorted(series.items()):
            for j,r,x,storage in points:
                writer.writerow([7,7,1,"TTStack",cap,j,r,x,storage,None,None])
        for th,points in control.items():
            for j,r8,r6 in points:
                writer.writerow([7,7,th,"Full Arnoldi",None,j,None,None,None,r8,r6])
    mpl.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif", "Arial"], "mathtext.fontset": "cm",
        "font.size": 9.3, "axes.formatter.use_mathtext": True, "axes.linewidth": .36,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.fancybox": False,
        "legend.framealpha": 1., "legend.edgecolor": "black", "legend.fontsize": 8.2,
        "xtick.direction": "in", "ytick.direction": "in", "lines.scale_dashes": False,
        "path.simplify": False,
    })
    fig,(a,b)=plt.subplots(1,2,figsize=(7.205, 2.38))
    fig.subplots_adjust(left=.082, right=.992, bottom=.178, top=.953, wspace=.25)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.tick_params(width=.24, length=3.1, color=".5", pad=2.5, top=True, right=True)
        ax.grid(axis="y", lw=.36, ls=(0,(2.65,2.65)), color=".75")
        ax.set_ylim(-10,366)
        ax.yaxis.set_major_locator(FixedLocator([0,100,200,300,343]))

    def tt_panel(ax, cap, letter):
        j,v,x,_ = series[cap].T
        caption = rf"({letter}) Correction step $j$"
        if mode == "caps":
            caption += rf", $r_{{\max}}={cap}$"
        ax.set(xlim=(-4,309),xticks=[0,50,100,150,200,250,300],
               xlabel=caption, ylabel="Maximum TT rank")
        ax.plot(j,v,color="blue",lw=.72,marker="^",ms=3.4,mew=.34,
                markevery=([0,1]+list(range(3,len(j),2)) if cap==200 else None),
                label=r"Basis vector $v_j$")
        ax.plot(j,x,color="red",lw=.72,marker="s",ms=2.9,solid_joinstyle="round",
                mew=.32,markevery=([0,1]+list(range(2,len(j),2)) if cap==200 else None),
                label=r"Iterate $x_j$")

    if mode == "caps":
        tt_panel(a,200,"a")
        tt_panel(b,343,"b")
    else:
        tt_panel(a,343,"a")
        b.set(xlim=(0,25.8),xticks=[0,5,10,15,20,25],xlabel=r"(b) Basis index $j$",
              ylim=(-9,258), yticks=[0,50,100,150,200,250], ylabel="Numerical rank")
        for idx,(th,c,m,ms) in enumerate([(1.,"blue","^",3.4),(.2,"red","s",2.9),
                                         (.05,"#008080","o",3.),(0.,"black","D",2.6)]):
            j,r,_=control[th].T
            marks = sorted(set(range(3+idx, len(j)-1, 3)) | {len(j)-1}) if th else 1
            b.plot(j,r,color=c,lw=.72,marker=m,ms=ms,mew=.32,solid_joinstyle="round",
                   markevery=marks,label=rf"$\theta={th:g}$")

    for ax in (a,b):
        # The basis reaches rank 343 near the left edge and then stays there.
        # Anchor its key in the open band between the two measured series.
        position = dict(loc="upper right", bbox_to_anchor=(.98, .84))
        if ax is b and mode == "theta":
            position = dict(loc="upper left", bbox_to_anchor=(.02, .97))
        elif ax is a and mode == "caps":
            position = dict(loc="upper right", bbox_to_anchor=(.98, .97))
        box = ax.legend(**position, handlelength=2., handletextpad=.46, borderaxespad=0,
                        borderpad=.4, labelspacing=.36)
        box.get_frame().set_linewidth(.36)

    # Break horizontal guides around each legend in both vector formats.
    fig.canvas.draw()
    for ax in (a,b):
        unit = ax.transAxes.inverted()
        key = ax.get_legend().get_window_extent().transformed(unit)
        for y, line in zip(ax.get_yticks(), ax.get_ygridlines()):
            h = unit.transform(ax.transData.transform((0, y)))[1]
            if key.y0 <= h <= key.y1:
                line.set_xdata([0., key.x0, np.nan, key.x1, 1.])
                line.set_ydata([y] * 5)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,axes=[a,b],panel_ids=["a","b"],strict=True,
                                       json_out=out/"rank_diagnostic.alignment.json")
    fig.savefig(out/"rank_diagnostic.pdf")
    fig.savefig(out/"rank_diagnostic.svg")
    fig.savefig(out/"rank_diagnostic.png",dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check",action="store_true")
    group.add_argument("--import-l4",type=Path)
    group.add_argument("--plot",choices=["caps","theta"])
    parser.add_argument("--out",type=Path,default=DATA)
    cfg=parser.parse_args()
    archived()
    if cfg.check:
        check()
    elif cfg.import_l4:
        import_l4(cfg.import_l4.read_text(encoding="utf-8-sig"))
    else:
        draw(cfg.plot,cfg.out)
