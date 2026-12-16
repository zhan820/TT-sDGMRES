# -*- coding: utf-8 -*-
"""Build a two-page overview from the actual experiment exports and audited figures."""
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import median

import fitz
from history_width import OUT, ARMS, validate_batch


PAGE = r"""\documentclass[UTF8,zihao=5,fontset=windows,a4paper]{ctexart}
\usepackage[left=21mm,right=21mm,top=17mm,bottom=17mm]{geometry}
\usepackage{graphicx,amsmath,booktabs,array}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0pt}
\begin{document}
{\small TT-sDGMRES\hfill Neumann--Poisson \quad $12^7$ \quad NVIDIA L4\par}
\vspace{3pt}\hrule
\vspace{10pt}
{\LARGE\bfseries 初始采样列数对随机 TT 截断的影响\par}
\vspace{7pt}
@@LEAD@@\par
\vspace{8pt}
\includegraphics[width=\linewidth]{history_comparison.pdf}\par
\vspace{4pt}
{\small\textbf{图 1}\quad
（a）生成 $q_2,\ldots,q_j$ 时追加采样块的累计次数，按基向量编号取各轮中位数。@@SCALE@@
（b）纵轴为对数刻度。每个点为同轮两组均达标时的净求解时间比，短横线为中位数，比值大于 1 表示历史预测更快。两图括号内分别为有效轮数与配对数。F32 至 F128 表示四种固定初始列数。\par}
\vspace{11pt}
\textbf{表 1\quad 逐轮净求解时间（秒）与修正步数}\hfill{\small 括号内为步数}\par
\vspace{4pt}
{\small
\setlength{\tabcolsep}{1.8pt}
\renewcommand{\arraystretch}{1.19}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}crrrrr@{}}
\toprule
轮次 & 固定 32 & 固定 64 & 固定 96 & 固定 128 & 历史预测\\
\midrule
@@BODY@@
\midrule
达标轮数 & @@OK@@\\
单轮最快 & @@WIN@@\\
\bottomrule
\end{tabular*}\par
\vspace{4pt}
粗体表示当轮达标且用时最短的策略。@@FAIL@@
各轮共用同一算例，轮内五组使用相同的主、辅助草图及截断随机种子。采样列数会影响后续随机数的使用顺序和迭代轨迹。\par}
\vspace{10pt}
\textbf{实验设置}\quad
TTStack 主、辅助草图各有 480 行，块秩为 8。每步从至多 16 个候选方向中选取至多 4 个。各组均采用双精度，不重启，TT 秩上限为 200，构基与重构容差均为 $10^{-8}$。检验未通过时每次最多追加 32 列。\par
\vspace{4pt}
\textbf{计时与停止}\quad
时间包含草图构造、构基、最小二乘求解、必要的解重构和残差检验。逐步补录与独立全向量复核单独计时。草图残差和真实相对变换残差均不超过 $10^{-8}$ 才判定达标，上限为 300 步或 1000 秒。\par
\end{document}
"""


def main():
    records=json.loads((OUT/'records.json').read_bytes())
    assert len(records)==50 and all(r['env']['gpu']=='NVIDIA L4' for r in records)
    by={(r['repeat'],r['variant']):r for r in records}
    wins=[0]*5
    ok=[0]*5
    lines=[]
    for i in range(10):
        paired=[by[i,v] for v in ARMS]
        validate_batch(paired)
        valid=[r['online'] for r in paired if r['status']=='converged']
        best=min(valid,default=float('inf'))
        cells=[str(i+1)]
        for j,r in enumerate(paired):
            val=f"{r['online']:.2f}\\,({r['steps']})"
            if r['status']!='converged':
                val+=r'^{*}'
            else:
                ok[j]+=1
                if r['online']==best:
                    val=r'\mathbf{'+val+'}'
                    wins[j]+=1
            cells.append('$'+val+'$')
        lines.append(' & '.join(cells)+r' \\')
    count=sum(ok)
    failure='' if count==50 else r'星号标出未达标的运行，所列时间为终止时的耗时。'
    # Some runs may meet tolerance before the prespecified step 60.
    # Use the last common periodic checkpoint for the all-runs supplement.
    steps=min(60,10*(min(r['steps'] for r in records)//10))
    assert steps>0
    def work(v):
        pairs=[by[i,v] for i in range(10) if by[i,v]['steps']>=steps]
        return (median(sum(e[6] for e in r['split_log']['basis'] if e[0]<steps) for r in pairs),
                median(next(t['seconds'] for t in r['trace'] if t['step']==steps) for r in pairs))
    expansion,early=work('History')
    fixed,base=work('F32')
    counts60=[median(sum(e[6] for e in r['split_log']['basis'] if e[0]<60)
                     for r in records if r['variant']==v and r['steps']>=60) for v in ARMS]
    scale='仅统计到达第 60 步的运行。'
    if max(counts60)>=12:
        scale+=r'纵轴按 $\log(1+x)$ 缩放，刻度标出实际次数。'
    checkpoints={k:next(t['seconds'] for t in r['trace'] if t['step']==steps) for k,r in by.items()}
    first=sum(all(checkpoints[i,'History']<checkpoints[i,v] for v in ARMS[:-1]) for i in range(10))
    pairs=[(by[i,'F32'],by[i,'History']) for i in range(10)
           if by[i,'F32']['status']==by[i,'History']['status']=='converged']
    faster=sum(h['online']<f['online'] for f,h in pairs)
    lead=(f'全部 50 组都完成了前 {steps} 步。在这一共同检查点，历史预测在 {first} 轮中用时最短。'
          f'相对固定 32 列，构基扩列次数中位数从 {fixed:g} 次降至 {expansion:g} 次，'
          f'累计净时间中位数从 {base:.3f} 秒降至 {early:.3f} 秒。'
          f'按达到目标精度所需的时间比较，两组均达标的 {len(pairs)} 轮中，历史预测有 {faster} 轮更快。')
    tex=(PAGE.replace('@@LEAD@@',lead).replace('@@FAIL@@',failure)
         .replace('@@SCALE@@',scale).replace('@@BODY@@','\n'.join(lines))
         .replace('@@OK@@',' & '.join(str(x)+'/10' for x in ok))
         .replace('@@WIN@@',' & '.join(map(str,wins))))
    with TemporaryDirectory() as td:
        tmp=Path(td)
        (tmp/'overview.tex').write_text(tex,encoding='utf8')
        shutil.copyfile(OUT/'history_comparison.pdf',tmp/'history_comparison.pdf')
        p=subprocess.run(['xelatex','-no-shell-escape','-halt-on-error','-interaction=nonstopmode',
                          'overview.tex'],cwd=tmp,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError(p.stdout[-1500:])
        log=(tmp/'overview.log').read_text(encoding='utf8',errors='replace')
        assert not any(s in log for s in ['Overfull','Missing character']),[l for l in log.splitlines() if 'Overfull' in l or 'Missing character' in l]
        with fitz.open(tmp/'overview.pdf') as doc,fitz.open(OUT/'history_table.pdf') as tab:
            assert len(doc)==len(tab)==1
            doc.insert_pdf(tab)
            doc.set_toc([[1,'扩列与配对时间比',1],[1,'精度、存储与截断开销',2]])
            doc.set_metadata({'title':'历史秩预测对 TT-sDGMRES 求解效率的影响'})
            data=doc.tobytes(deflate=True,garbage=4)
    (OUT/'history_results.pdf').write_bytes(data)
    print('Paired wins',wins,'Converged',ok)
    print(lead)


if __name__=='__main__':
    main()
