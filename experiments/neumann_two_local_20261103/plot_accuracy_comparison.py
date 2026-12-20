"""Plot the isolated accuracy experiments from saved true checks only.

No solver is launched. The preconditioned configuration is a complete accuracy
variant, not a single-factor timing experiment.
"""
from pathlib import Path
import argparse
import base64
import csv
import hashlib
import json
import math
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.neumann_two_local_20261103.plot import _configure_style

DEFAULT_ROOT = ROOT/'local_neumann/runs/accuracy_n108_rank80_20261104'
BASELINE = ROOT/'local_neumann/runs/long_n108_rank80_20261104_110102/results/n108/paper_kr_sdgmres_seed3/result.json'
CASE_LABELS = {
    'original': 'Original', 'rank79': 'STTA rank 79',
    'ell2': r'STTA79 + $\ell=2$', 'tight': r'STTA79 + round $10^{-12}$',
    'pc': 'PC + tight round + STTA79', 'pc_only': 'Right PC only',
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def checked(history):
    values = [h for h in history if h.get('actual_error_evaluated', False)
              and finite(h.get('transformed_relative_residual'))
              and h['transformed_relative_residual'] > 0]
    if any(b['iteration'] < a['iteration'] for a, b in zip(values, values[1:])):
        raise ValueError('True-check iterations are not monotone')
    return values


def save_figure(fig, out, stem, require_matplotlib_panel_alignment, plt):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=str(out/(stem+'.alignment.json')),
        overlay_svg=str(out/(stem+'.alignment.svg')), tolerance_pt=1.5,
        gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(out/(stem+'.pdf'))
    fig.savefig(out/(stem+'.svg'))
    fig.savefig(out/(stem+'.png'),dpi=600)
    fig.savefig(out/(stem+'.preview.png'),dpi=300)
    plt.close(fig)


def load(root):
    records = []
    for name, path in [('original', BASELINE)] + [(k, root/k/'result.json') for k in ('rank79','ell2','tight','pc','pc_only')]:
        if not path.is_file():
            records.append(dict(name=name, path=path, summary=dict(status='missing'), history=[]))
            continue
        data = read(path)
        cfg = (root/(name+'_config.json')) if name != 'original' else BASELINE.parents[2]/'config.json'
        # Each isolated worker also saves its effective config when available.
        if (path.parent/'config.json').is_file():
            cfg = path.parent/'config.json'
        records.append(dict(name=name, path=path, config=read(cfg) if cfg.is_file() else {}, **data))
    return records


def main(root=DEFAULT_ROOT):
    root = Path(root).resolve()
    out = root/'figures'
    out.mkdir(exist_ok=True)
    records = load(root)
    hashes = {str(r['path']): hashlib.sha256(r['path'].read_bytes()).hexdigest()
              for r in records if r['path'].is_file()}
    write(out/'figure_contract.json', dict(
        question='Which tested accuracy changes reduce the same original-system transformed residual?',
        claim='The tested right-preconditioned configuration reaches the target on this case and seed; isolated alternatives are retained even if ineffective.',
        backend='Python/matplotlib', archetype='quantitative grid', size_mm=[150, 80],
        metrics=dict(rho='||A(b-Ax)||/||Ab||', backward='||A(b-Ax)||/(||A||^2||x||+||Ab||)'),
        integrity='Only actual checked positive residuals; all recorded histories exported; no synthetic trajectories or timing shifts.',
        scope='Neumann 108^5, problem seed2026, KR seed3, rank cap80. No generality claim from one case.',
        timing='Monitoring schedules differ for the three isolated alternatives. No speedup ratios are inferred.'))
    plt, _, alignment = _configure_style()
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','Times New Roman','DejaVu Serif'],
                         'font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
                         'legend.fontsize':9,'pdf.fonttype':42,'svg.fonttype':'none'})
    from matplotlib.ticker import FixedLocator, LogFormatterMathtext
    active = {r['name']:r for r in records}
    fig, axes = plt.subplots(1, 2, figsize=(150/25.4, 80/25.4))
    fig.subplots_adjust(left=.11, right=.97, bottom=.19, top=.77, wspace=.40)
    focus = 'pc_only' if active['pc_only']['path'].is_file() else 'pc'
    colors = {'original':'#2D63A3', focus:'#A62F38'}
    labels = {'original':'KR, original', focus:'KR, right PC'}
    handles = []
    for index, ax in enumerate(axes):
        for name in ('original',focus):
            observations = checked(active[name]['history'])
            if not observations:
                continue
            observations = [h for h in observations if index == 0 or h['iteration'] <= 6]
            x, y = [h['iteration'] for h in observations], [h['transformed_relative_residual'] for h in observations]
            marker, ls = ('o',(0,(4.5,2.5))) if name == 'original' else ('s','-')
            line, = ax.plot(x,y,color=colors[name],linestyle=ls,marker=marker,
                           markevery=1 if name!= 'original' or index else max(1,len(x)//7),
                           markersize=4.2,markeredgewidth=1.,markerfacecolor='white',
                           linewidth=1.35,clip_on=False,label=labels[name])
            if index == 0:
                handles.append(line)
        ax.set_yscale('log'); ax.set_ylim(5e-10,1.7)
        ax.yaxis.set_major_locator(FixedLocator([1.,1e-2,1e-4,1e-6,1e-8]))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.axhline(1e-8,color='#888888',linewidth=1.,linestyle=(0,(2.5,3)),zorder=0)
        ax.set_title(f'({chr(97+index)})' + ('  Early iterations' if index else ''),loc='left',pad=8)
        ax.set_xlim(0,100 if not index else 6)
        ax.set_xticks([0,25,50,75,100] if not index else [0,2,4,6])
        ax.set_xlabel(r'Arnoldi step $j$',labelpad=5)
        if not index:
            ax.set_ylabel(r'True relative residual $\rho_j$',labelpad=6)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.965),ncol=2,frameon=False)
    save_figure(fig,out,'accuracy_convergence',alignment,plt)

    fig,ax=plt.subplots(figsize=(150/25.4,96/25.4))
    fig.subplots_adjust(left=.36,right=.96,bottom=.18,top=.94)
    used=[]
    for row,r in enumerate(records):
        metric = r['summary'].get('final_metrics') or {}
        rho=metric.get('transformed_relative_residual')
        if finite(rho) and rho>0:
            ax.plot(rho,row,linestyle='none',marker='s' if r['name'] in ('pc','pc_only') else 'o',
                    markersize=5,markeredgewidth=1.1,markerfacecolor='white',
                    color='#A62F38' if r['name'] in ('pc','pc_only') else '#2D63A3')
            used.append(rho)
    ax.set_xscale('log'); ax.set_xlim(5e-10,1e-3)
    ax.set_ylim(len(records)-.5,-.5)
    ax.set_yticks(range(len(records)));ax.set_yticklabels([CASE_LABELS[r['name']] for r in records])
    ax.xaxis.set_major_locator(FixedLocator([1e-9,1e-7,1e-5,1e-3]));ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.axvline(1e-8,color='#888888',linewidth=1.,linestyle=(0,(2.5,3)),zorder=0)
    ax.set_xlabel(r'Final true relative residual $\rho$',labelpad=6)
    save_figure(fig,out,'accuracy_candidates',alignment,plt)

    fields=['variant','status','iterations','rho','backward_error','seconds','true_evaluations','orth_window','stta_rank','round_eps','preconditioner','rho_target_met','rank_cap_hits','round_tolerance_unmet']
    summaries=[]
    for r in records:
        s,c=r['summary'],r.get('config',{})
        metrics=s.get('final_metrics') or {};stats=s.get('statistics') or {};rnd=stats.get('rounding') or {}
        rho=metrics.get('transformed_relative_residual')
        summaries.append(dict(variant=r['name'],status=s.get('status'),iterations=s.get('iterations'),
            rho=rho,backward_error=metrics.get('backward_error'),seconds=s.get('algorithm_seconds'),
            true_evaluations=s.get('actual_error_evaluations'),orth_window=s.get('incomplete_orthogonalization_window',1),
            stta_rank=c.get('stta_rank',50),round_eps=c.get('round_eps'),preconditioner=s.get('preconditioner',c.get('preconditioner')),
            rho_target_met=bool(finite(rho) and rho<=1e-8),rank_cap_hits=rnd.get('rank_cap_hits'),
            round_tolerance_unmet=rnd.get('tolerance_unmet_calls')))
    with (out/'accuracy_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(summaries)
    with (out/'source_data.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields2=['variant','iteration','algorithm_seconds','transformed_relative_residual','backward_error','actual_error_evaluated','model_relative_residual','basis_rank','rank','ls_rank','small_ls_condition','coefficient_norm']
        w=csv.DictWriter(f,fieldnames=fields2);w.writeheader()
        for r in records:
            for h in r['history']:
                w.writerow(dict(variant=r['name'],**{k:h.get(k) for k in fields2 if k!='variant'}))
    caption=(
        'Neumann problem n=108,d=5,rank cap80,problem seed2026,KR seed3,200 sketch rows. '
        'rho=||A(b-Ax)||/||Ab|| is independently evaluated in the original system. '
        'The first convergence panel shows all true checkpoints of the original and right-preconditioned configurations; '
        'the second is an explicitly labelled early-iteration view from j=0 to 6. '
        'no unmeasured residual is supplied. The original run uses ell=1,STTA50,local round1e-9. '
        'The Right-PC-only variant retains ell=1,STTA50 and local/update round1e-9; '
        'only the positive exponential-sum right range preconditioner is added, compressed at1e-12. '
        'A separate combined accuracy variant uses right PC,STTA79 and local/update/preconditioner compression1e-12. '
        'The main convergence figure prefers the PC-only variant once its completed result exists. '
        'Both variants solve the same original Drazin target; '
        'its final verification uses A, not the preconditioned operator. The 1e-8 line is the rho target. '
        'Recorded running times include each run\'s setup,recovery and actual checks. '
        'The final-point panel retains all tested alternatives, including ineffective ones. '
        'STTA79,ell2 and tight-round isolated alternatives only perform initial/final true checks; '
        'their times are listed for transparency and must not be used for a solver speedup claim. '
        'All values,including statuses and rank-cap/truncation flags,are exported. '
        'The rank80 cap can force local/preconditioner compression to miss its requested local tolerance; '
        'the final original-system residual is independently evaluated and governs the reported target attainment. '
        'These measurements concern one problem size and one seed and do not establish general superiority.\n')
    (out/'caption.txt').write_text(caption,encoding='utf-8')
    manifest=dict(numerical_jobs_launched=False,main_preconditioned_variant=focus,numerical_data_unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in hashes.items()),
                  data_sha256=hashes,summary=summaries,figure_stems=['accuracy_convergence','accuracy_candidates'])
    write(out/'figure_manifest.json',manifest)
    return out,summaries


def notebook(root,out,summaries):
    import nbformat
    target=ROOT/'local_neumann/Neumann_accuracy_improvements.ipynb'
    nb=nbformat.v4.new_notebook()
    header='''# Neumann 随机化 TT-DGMRES：精度改进实验

规模为 $108^5$，TT 截断秩上限为 **80**。所有精度结果都使用原系统的实际变换相对残差：

$$\rho_k=\frac{\|A(b-Ax_k)\|}{\|Ab\|}.$$

本页读取已经保存的结果并绘图。下方重绘单元不启动求解。右预条件版本仍用原算子 $A$ 核验残差；主图优先采用保持原版 STTA50 与截断容差1e−9、只增加指数和右预条件的配置。另一个“PC + 紧截断 + STTA79”是组合改进，单独列出。'''
    table='| 配置 | ℓ | STTA目标秩 | 局部截断容差 | 预条件 | 步数 | 实际相对残差 | 后向误差 | 原始用时/s | 核验次数 | 状态 |\n|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|\n'
    names={'original':'原版','rank79':'STTA79','ell2':'STTA79 + ℓ=2','tight':'STTA79 + 紧截断','pc':'PC + 紧截断 + STTA79','pc_only':'仅新增右预条件'}
    for s in summaries:
        def fmt(v):return f'{v:.3e}' if finite(v) else '—'
        table+=f"| {names[s['variant']]} | {s.get('orth_window')} | {s.get('stta_rank')} | {fmt(s.get('round_eps'))} | {s.get('preconditioner')} | {s.get('iterations') or '—'} | {fmt(s.get('rho'))} | {fmt(s.get('backward_error'))} | {s['seconds']:.2f} | {s.get('true_evaluations')} | {s.get('status')} |\n" if finite(s.get('seconds')) else f"| {names[s['variant']]} | — | — | — | — | — | — | — | — | — | {s.get('status')} |\n"
    table+='\n**计时说明：** 原版和预条件版逐步核验；三个中间候选只做初始/最终核验，监测开销不同，不能由本表计算公平的加速倍率。所有候选均保留，包括未改善或未达标结果。\n'
    table+='\n**截断说明：** 秩上限80有时使局部或预条件压缩无法满足请求的局部容差；是否达到最终精度以独立计算的原系统实际残差为准。预条件运算的临时中间秩可能超过80，持久方向和解会重新受秩上限约束。\n'
    nb.cells=[nbformat.v4.new_markdown_cell(header),nbformat.v4.new_markdown_cell(table)]
    for stem,description in [('accuracy_convergence','原版与右预条件精度方案的实际残差轨迹。'),('accuracy_candidates','各配置最终实际残差；灰线为10⁻⁸参考目标。')]:
        nb.cells.append(nbformat.v4.new_markdown_cell(description))
        data=base64.b64encode((out/(stem+'.preview.png')).read_bytes()).decode()
        cell=nbformat.v4.new_code_cell(f"from IPython.display import Image, display\ndisplay(Image(filename={str(out/(stem+'.preview.png'))!r}, width=900))")
        cell.outputs=[nbformat.v4.new_output(output_type='display_data',data={'image/png':data,'text/plain':description},metadata={'image/png':{'width':900}})]
        nb.cells.append(cell)
    code=f'''# 仅重绘已经保存的结果，不启动数值求解。
from pathlib import Path
import subprocess, sys
project = Path({str(ROOT)!r})
completed = subprocess.run([sys.executable, '-m', 'experiments.neumann_two_local_20261103.plot_accuracy_comparison',
                            '--root', {str(root)!r}], cwd=str(project), check=True)
from IPython.display import Image, display
for stem in ('accuracy_convergence','accuracy_candidates'):
    display(Image(filename=str(Path({str(out)!r})/(stem+'.preview.png')), width=900))
'''
    nb.cells.append(nbformat.v4.new_code_cell(code))
    nb.metadata.update(kernelspec=dict(display_name='Python (Anaconda3)',language='python',name='tt-neumann-local'),
                       language_info=dict(name='python',version='3.9.13'),
                       accuracy_results=dict(directory=str(root),figures_only=True,numerical_jobs_launched=False))
    nbformat.validate(nb)
    nbformat.write(nb,target)
    return target


def qa(out):
    scripts=Path(__file__).resolve().parents[1]
    report={}
    for stem in ('accuracy_convergence','accuracy_candidates'):
        pdf=out/(stem+'.pdf'); item={}
        for name,args in [('audit_pdf_text.py',['--min-pt','5','--json']),
                          ('audit_figure_collisions.py',['--json-out',str(out/(stem+'.collision.json'))])]:
            result=subprocess.run([sys.executable,str(scripts/name),str(pdf)]+args,capture_output=True,text=True,encoding='utf-8',errors='replace')
            item[name]=dict(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)
        report[stem]=item
    write(out/'accuracy_qa.json',report)
    return all(v['exit_code']==0 for item in report.values() for v in item.values())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default=str(DEFAULT_ROOT))
    parser.add_argument('--notebook',action='store_true')
    parser.add_argument('--qa',action='store_true')
    args=parser.parse_args()
    destination,summary=main(args.root)
    if args.qa and not qa(destination):
        raise SystemExit('Rendered QA requires review')
    if args.notebook:
        print(notebook(Path(args.root).resolve(),destination,summary))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
