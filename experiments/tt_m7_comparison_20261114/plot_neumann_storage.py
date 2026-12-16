"""Plot measured Neumann basis storage and GPU allocation versus tensor order."""
import math
from pathlib import Path
import shutil
import subprocess
import tempfile


_METHODS = (
    ("dgmres", "denseplot", "DGMRES"),
    ("krp16", "krpplot", "TT-sDGMRES (KRP)"),
    ("two16", "ttplot", "TT-sDGMRES (TTStack)"),
)


_TEX = r"""\documentclass[border=4pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
% Only measurements are included. No full-vector estimate at d=8.
@TABLES@
\pgfplotsset{
  denseplot/.style={black,line width=.80pt,line join=round,
    dash pattern=on 3.4pt off 2.3pt,mark=diamond*,mark size=2.20pt,
    mark options={solid,fill=black,line width=.35pt}},
  krpplot/.style={red,line width=.80pt,line join=round,solid,
    mark=square*,mark size=1.65pt,
    mark options={solid,draw=red,fill=red,line width=.35pt}},
  ttplot/.style={blue,line width=.80pt,line join=round,solid,
    mark=triangle*,mark size=2.10pt,
    mark options={solid,draw=blue,fill=blue,line width=.35pt}},
  failedplot/.style={only marks,mark=x,mark size=2.80pt,
    mark options={solid,draw=black,line width=.85pt}}
}
\newcommand{\storagecurves}[1]{%
@PLOTS@
}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1,horizontal sep=60pt},
  width=241pt,height=151pt,scale only axis,
  xlabel={Tensor order $d$},xmin=2.75,xmax=8.25,xtick={3,4,5,6,7,8},
  ymode=log,log basis y=10,scaled x ticks=false,
  tick label style={font=\normalsize},
  xlabel style={font=\normalsize},ylabel style={font=\normalsize},
  axis lines=box,axis line style={black,line width=.4pt},
  tick align=inside,tick pos=both,major tick length=3.5pt,
  major tick style={black!50,line width=.25pt},
  minor tick num=0,minor ytick={},
  ymajorgrids=true,xmajorgrids=false,
  major grid style={black!25,line width=.4pt,dash pattern=on 3pt off 3pt},
  legend style={font=\footnotesize,at={(.026,.965)},anchor=north west,
    draw=black,fill=white,line width=.4pt,inner sep=2.15pt,
    row sep=-.5pt,column sep=1pt,legend cell align=left},
  legend columns=1,unbounded coords=jump
]
\nextgroupplot[ylabel={Basis storage (MiB)},@BASIS@]
@LEGEND@
\storagecurves{basis}
\nextgroupplot[ylabel={Peak GPU memory (MiB)},@GPU@]
@LEGEND@
\storagecurves{gpu}
\end{groupplot}
\end{tikzpicture}
\end{document}
"""


def _vertical(values):
    lo, hi = math.log10(min(values)), math.log10(max(values))
    pad = max(.25, (hi - lo) * .06)
    low, high = lo - pad, hi + pad
    interval = max(1, math.ceil((math.floor(high) - math.ceil(low)) / 5))
    powers = list(range(math.ceil(low / interval) * interval, math.floor(high) + 1, interval))
    if len(powers) < 2:
        powers = list(range(math.floor(lo), max(math.floor(lo) + 1, math.ceil(hi)) + 1))
        low, high = powers[0] - .15, powers[-1] + .15
    # Leave a small gap below the lowest gridline and room for the inset key.
    low = min(low, powers[0] - .03 * (high - low))
    high = max(high, powers[-1] + (powers[-1] - low) * .12 / .88)
    ticks = ",".join(f"1e{p}" for p in powers)
    labels = ",".join(f"$10^{{{p}}}$" for p in powers)
    return (f"ymin={10**low:.10g},ymax={10**high:.10g},"
            f"ytick={{{ticks}}},yticklabels={{{labels}}}")


def _source(rows):
    data = {method: {} for method, _, _ in _METHODS}
    for row in rows:
        method, d = row["method"], int(row["d"])
        if method not in data or not 3 <= d <= 8:
            raise ValueError(f"Unexpected Neumann run: {method}, d={d}")
        if method == "dgmres" and d == 8:
            continue  # Omit the out-of-budget case, including any theoretical estimates.
        if d in data[method]:
            raise ValueError(f"Duplicate storage measurement: {method}, d={d}")
        basis, gpu = float(row["basis_MiB"]), float(row["peak_GPU_MiB"])
        if not all(math.isfinite(x) and x > 0 for x in (basis, gpu)):
            raise ValueError(f"Expected positive measured MiB for {method}, d={d}")
        data[method][d] = basis, gpu, row["status"]

    tables, plots, legend, failed = [], [], [], []
    for method, style, name in _METHODS:
        if not data[method]:
            raise ValueError(f"Missing measurements for {method}")
        table = [r"\pgfplotstableread{", "d basis gpu"]
        for d, (basis, gpu, status) in sorted(data[method].items()):
            line = f"{d} {basis:.17g} {gpu:.17g}"
            table.append(line)
            if status != "converged":
                failed.append(line)
        table.append(r"}\data" + style)
        tables.append("\n".join(table))
        plots.append(rf"  \addplot[{style},forget plot] table[x=d,y=#1] {{\data{style}}};")
        legend.append(rf"\addlegendimage{{{style},mark repeat=3,mark phase=2}}\addlegendentry{{{name}}}")
    if failed:
        tables.append("\\pgfplotstableread{\nd basis gpu\n" + "\n".join(failed) + "\n}\\notconverged")
        plots.append(r"  \addplot[failedplot,forget plot] table[x=d,y=#1] {\notconverged};")
        legend.append(r"\addlegendimage{failedplot,mark repeat=3,mark phase=2}\addlegendentry{Not converged}")
    values = [v for group in data.values() for v in group.values()]
    return (_TEX.replace("@TABLES@", "\n".join(tables))
            .replace("@PLOTS@", "\n".join(plots))
            .replace("@LEGEND@", "\n".join(legend))
            .replace("@BASIS@", _vertical([v[0] for v in values]))
            .replace("@GPU@", _vertical([v[1] for v in values])))


def draw(rows, root):
    """Write standalone storage.tex, vector PDF and 360 dpi PNG under root."""
    source = _source(rows)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="neumann_storage_") as tmp:
        folder = Path(tmp)
        (folder / "storage.tex").write_text(source, encoding="ascii")
        for cmd in (["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                     "-no-shell-escape", "storage.tex"],
                    ["pdftoppm", "-singlefile", "-r", "360", "-png", "storage.pdf", "storage"]):
            job = subprocess.run(cmd, cwd=folder, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 timeout=120)
            if job.returncode:
                raise RuntimeError(job.stdout.decode("utf8", errors="replace")[-2400:])
        for suffix in ("tex", "pdf", "png"):
            name = "storage." + suffix
            shutil.copyfile(folder / name, root / name)
