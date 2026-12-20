"""Four-size publication panels, preserving failures and actual initial points."""
from pathlib import Path
import csv
import hashlib
import json
import math
from experiments.restart_reuse_comparison_20261029 import plot as style

LABELS={'dgmres':'DGMRES','tt_dgmres':'TT-DGMRES','tt_sdgmres':'TT-sDGMRES',
        'tt_sdgmres_kr_adaptive':'KR + adaptive TT','tt_sdgmres_restart':'Restart + adaptive TTStack',
        'tt_sdgmres_fused':'OTTS + fused RTO','tt_sdgmres_fused_stta':'OTTS + RTO + STTA'}
COLORS={'dgmres':'#777777','tt_dgmres':'#000000','tt_sdgmres':'#B33C3C',
        'tt_sdgmres_kr_adaptive':'#2D63A3','tt_sdgmres_restart':'#7954A1','tt_sdgmres_fused':'#7954A1',
        'tt_sdgmres_fused_stta':'#38866B'}
MARKERS={'dgmres':'o','tt_dgmres':'s','tt_sdgmres':'^','tt_sdgmres_kr_adaptive':'D','tt_sdgmres_restart':'v',
         'tt_sdgmres_fused':'v','tt_sdgmres_fused_stta':'P'}
RANDOMIZED_METHODS=('tt_sdgmres','tt_sdgmres_kr_adaptive','tt_sdgmres_restart','tt_sdgmres_fused','tt_sdgmres_fused_stta')
TIME_WINDOW_SECONDS=(0.,1000.)


def measured_rows(history, metric):
    """Never use an unchecked/stale actual error or solution rank as a measurement."""
    return [row for row in history
            if isinstance(row.get(metric),(int,float)) and math.isfinite(row[metric])
            and (metric not in ('backward_error','rank') or row.get('actual_error_evaluated',True))]


def load(root):
    c=json.loads((root/'config.json').read_text(encoding='utf-8'))
    records=[]
    for n in c['sizes']:
        for method in c['methods']:
            for seed in (c['seeds'] if method in RANDOMIZED_METHODS else [c['seeds'][0]]):
                path=root/f'n{n}/{method}_seed{seed}/result.json'
                if path.exists(): item=json.loads(path.read_text(encoding='utf-8'))
                else:
                    hist=path.with_name('history.jsonl'); rows=[]
                    if hist.exists():
                        for line in hist.read_text(encoding='utf-8').splitlines():
                            try: rows.append(json.loads(line))
                            except json.JSONDecodeError: pass
                    item=dict(summary=dict(status='running' if rows else 'pending',actual_accuracy_target_met=False),history=rows)
                records.append(dict(n=n,method=method,seed=seed,**item))
    return c,records


def main(root):
    root=Path(root); figures=root/'figures'; figures.mkdir(exist_ok=True)
    project=Path(__file__).resolve().parents[2]
    if (project/'vendor/figure_qa').is_dir(): style.SKILL=project/'vendor/figure_qa'
    c,records=load(root)
    stta='tt_sdgmres' in c['methods'] and c.get('solution_recovery','deterministic')=='stta'
    adaptive_kr='tt_sdgmres_kr_adaptive' in c['methods']
    deferred=c.get('actual_check_every',1)!=1
    labels=dict(LABELS)
    if stta: labels['tt_sdgmres']='OTTS + STTA'
    preconditioned=c.get('preconditioner','exponential_sum_right')!='none'
    single_panel=len(c['sizes'])==1
    figure_mm=[183,110] if single_panel else [183,148]
    contract=dict(question='Accuracy and TT-rank growth at requested Neumann sizes; preconditioner='+c.get('preconditioner','exponential_sum_right'),
        claim='All measured trajectories and all resource failures are shown; no speedup or convergence claim is presupposed.',
        panel_roles='Each panel tests a requested size; companion figures separate measured actual-error checkpoints, projected residual progress and stored TT ranks.',
        backend='Python/matplotlib',archetype='quantitative grid',dimensions_mm=figure_mm,
        uncertainty='Prespecified sketch seeds drawn individually; deterministic baselines run once',
        selection='All finite observations exported; all iterations shown; time panel displays 0..1000 s without changing recorded times or error values; no smoothing, interpolation or synthetic origins',
        time_axis=dict(scale='linear',display_window_seconds=TIME_WINDOW_SECONDS,
                       complete_trajectories='source_data.csv'),
        legend_labels={m:labels[m] for m in c['methods']},
        target=c['target'])
    style.write_json(figures/'figure_contract.json',contract)
    plt,Line2D,require_matplotlib_panel_alignment=style._setup_plotting()
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
        'mathtext.fontset':'stix','pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    dash=['-','--',':']; rows_export=[]
    for record in records:
        for row in record['history']: rows_export.append(dict(n=record['n'],method=record['method'],seed=record['seed'],**row))
    fields=['n','method','seed','iteration','correction_dimension','algorithm_seconds','backward_error','rank','basis_rank','preconditioned_direction_rank',
            'actual_error_evaluated','model_relative_residual','actual_check_reason',
            'solution_recovery','stta_captures','retained_tt_basis_count',
            'cycle','cycle_iteration','sketch_r','sketch_p','sketch_rows','event']
    with (figures/'source_data.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows_export)
    specs=[('backward_error_iterations','backward_error','iteration','Transformed backward error $\\eta_D$'),
           ('backward_error_time','backward_error','algorithm_seconds','Transformed backward error $\\eta_D$'),
           ('basis_rank_iterations','basis_rank','iteration','Maximum TT rank of $v_j$'),
           ('solution_rank_iterations','rank','iteration','Maximum TT rank of $x_j$')]
    if deferred:
        specs += [('projected_residual_iterations','model_relative_residual','iteration','Projected relative residual'),
                  ('projected_residual_time','model_relative_residual','algorithm_seconds','Projected relative residual')]
    memory_failed=any(r['summary']['status']=='memory_infeasible' for r in records)
    live_preview=any(r['summary']['status'] in ('running','pending') for r in records)
    for stem,metric,xkey,ylabel in specs:
        error_metric=metric in ('backward_error','model_relative_residual')
        sparse_actual=deferred and metric in ('backward_error','rank')
        grid=(1,1) if single_panel else (2,2)
        methods=[m for m in c['methods'] if error_metric or m!='dgmres']
        single_many_live=single_panel and len(methods)>=4 and live_preview
        fig,axes=plt.subplots(*grid,figsize=tuple(v/25.4 for v in figure_mm),squeeze=False)
        # The shorter single-panel canvas needs extra room below its x label
        # for the two figure-level notes; retain the existing multi-panel grid.
        fig.subplots_adjust(left=.115,right=.98,bottom=.215 if single_panel else .15,
                            top=.77 if single_many_live else .80,wspace=.30,hspace=.40)
        for index,ax in enumerate(axes.flat):
            if index>=len(c['sizes']): ax.set_visible(False); continue
            n=c['sizes'][index]; any_curve=False; statuses=[]
            for r in records:
                if r['n']!=n: continue
                statuses.append(r['summary']['status'])
                rows=measured_rows(r['history'],metric)
                if error_metric:
                    if any(h[metric]<=0 for h in rows): raise ValueError('Log error plot requires positive measured error')
                if not rows: continue
                any_curve=True; x=[h[xkey] for h in rows]; y=[h[metric] for h in rows]
                method=r['method']; ls=dash[c['seeds'].index(r['seed'])%3] if method in RANDOMIZED_METHODS else '-'
                ax.plot(x,y,color=COLORS[method],linestyle='none' if sparse_actual else ls,
                    marker=MARKERS[method],markersize=3.1,markerfacecolor='white',markeredgewidth=.7,
                    linewidth=1.,markevery=1 if sparse_actual else max(1,len(x)//7))
                if r['summary'].get('actual_accuracy_target_met'):
                    ax.plot(x[-1],y[-1],marker=MARKERS[method],color=COLORS[method],markersize=3.8,linestyle='none')
                elif r['summary']['status'] not in ('pending','running'):
                    ax.plot(x[-1],y[-1],marker='x',color=COLORS[method],markersize=4,linestyle='none')
            if error_metric:
                reference=c.get('sketch_check_tolerance',c['target']) if metric=='model_relative_residual' else c['target']
                ax.set_yscale('log'); ax.axhline(reference,color='#999999',linewidth=.7,linestyle=(0,(3,3)))
                if not any_curve: ax.set_ylim(1e-9,2)
            else:
                ax.axhline(c['rank_cap'],color='#999999',linewidth=.7,linestyle=(0,(3,3)))
                ax.set_ylim(0,c['rank_cap']*1.08)
            if xkey=='algorithm_seconds':
                ax.set_xscale('linear')
                ax.set_xlim(*TIME_WINDOW_SECONDS)
                ax.set_xticks([0,250,500,750,1000])
            else:
                from matplotlib.ticker import MaxNLocator
                ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5))
            ax.set_xlim(left=0); ax.set_xlabel('Elapsed time (s)' if xkey=='algorithm_seconds' else 'Arnoldi steps $j$',fontsize=9)
            if index%2==0: ax.set_ylabel(ylabel,fontsize=9)
            ax.tick_params(labelsize=8)
            ax.set_title(f'({chr(97+index)})  $n={n},\\ d={c["d"]}$',loc='left',fontsize=9,pad=7)
            if not any_curve: ax.text(.5,.5,'Pending' if any(s in ('pending','running') for s in statuses) else 'No iterates returned',transform=ax.transAxes,ha='center',fontsize=8,color='#666666')
        handles=[Line2D([],[],color=COLORS[m],linestyle='none' if sparse_actual else '-',
                       marker=MARKERS[m],markersize=3.5,markerfacecolor='white',label=labels[m]) for m in methods]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.99),ncol=2 if len(handles)==4 else min(3,len(handles)),
            frameon=False,fontsize=8,handlelength=1.8,columnspacing=1.5)
        if any(m in RANDOMIZED_METHODS for m in methods):
            seed_handles=[Line2D([],[],color='#777777',linestyle=dash[i%3],label=f'Random seed {s}') for i,s in enumerate(c['seeds'])]
            fig.legend(handles=seed_handles,loc='upper center',bbox_to_anchor=(.55,.88 if len(handles)>=4 else .92),ncol=min(4,len(seed_handles)),frameon=False,fontsize=8)
        if live_preview:
            live_y=.80 if single_many_live else (.82 if len(handles)>=4 else .855)
            fig.text(.55,live_y,'Live preview: remaining runs are in progress or queued.',ha='center',fontsize=7.5,color='#666666')
        note='DGMRES: memory infeasible; no curve.' if memory_failed else 'Filled endpoint: target met. Cross: run stopped without meeting target.'
        fig.text(.55,.065,note,ha='center',fontsize=8)
        footer=('Time includes preconditioning and actual-error checks;' if preconditioned else 'No preconditioning; time includes actual-error checks;')
        if sparse_actual:
            footer='Measured checkpoints only; no interpolation;'
        elif metric=='model_relative_residual':
            footer='Projected residual is a progress indicator, not the actual backward error;'
        fig.text(.55,.027,footer+' TT-rank cap = '+str(c['rank_cap'])+'.',ha='center',fontsize=7.5)
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig,json_out=str(figures/(stem+'.alignment.json')),
            overlay_svg=str(figures/(stem+'.alignment.svg')),tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
        for extension in ('pdf','svg'): fig.savefig(figures/(stem+'.'+extension))
        fig.savefig(figures/(stem+'.png'),dpi=600); plt.close(fig)
    method_descriptions={
        'dgmres':'ordinary full-vector DGMRES',
        'tt_dgmres':'TT-DGMRES (black; full MGS and Hessenberg-product model)',
        'tt_sdgmres':('TT-sDGMRES with OTTS outer sketch and STTA solution recovery (red; legend: OTTS + STTA)' if stta else
                     'TT-sDGMRES with an OTTS outer sketch (red)'),
        'tt_sdgmres_kr_adaptive':'TT-sDGMRES with a row-wise Khatri-Rao outer sketch and adaptive KRP TT-round (blue; legend: KR + adaptive TT)',
        'tt_sdgmres_restart':'Restarted TT-sDGMRES with cycle-adaptive Gaussian TTStack and deterministic TT-SVD (legacy)',
        'tt_sdgmres_fused':'Unrestarted TT-sDGMRES with OTTS and fused randomize-then-orthogonalize TT-round (purple; ell=1; no STTA)',
        'tt_sdgmres_fused_stta':'Unrestarted TT-sDGMRES with OTTS, fused RTO basis truncation and STTA solution recovery (green; ell=1)'}
    caption=(f"Neumann systems n={c['sizes']}, d={c['d']}. Methods: "+'; '.join(method_descriptions[m] for m in c['methods'])+'. '
        "All randomized variants, when included, use ell=1 and directly contracted sketched operator images. "
        "All use the same positive exponential-sum right preconditioner. "
        "The native iteration is on C=A M and its transformed residual C(b-Cu); the physical iterate is x=sum_j y_j M_j(v_j). "
        "Finite TT truncation makes preconditioner applications inexact; actual original-system eta_D=||A(b-Ax)||/(||A||^2||x||+||Ab||) governs acceptance. "
        "The rank cap applies to stored bases, preconditioned directions and solutions; transient exact operator images/residuals may have higher ranks. "
        "Basis and solution rank figures show their maximum bond ranks, not sketch or operator ranks. Ordinary DGMRES has no TT rank. "
        "The x iteration axis counts completed Arnoldi steps, including full DGMRES's initial look-ahead; correction dimensions are retained in CSV. "
        "Time includes all algorithmic setup, preconditioning, assembly and actual residual checks, excluding shared RHS construction. "
        "Initial actual x=0 observations have time zero; setup costs enter subsequent times. "
        "The time panels use a linear horizontal axis restricted to the display window 0-1000 s and a logarithmic backward-error axis. "
        "Observations after 1000 s, including later endpoints, lie outside that display window; their complete original times and values remain in source_data.csv and the iteration panels. "
        "All prespecified stochastic seeds appear individually; deterministic methods run once. No smoothing, fabricated curves or omitted failures. "
        "An unavailable full-vector method is explicitly reported as memory-infeasible, not as numerically nonconvergent. "
        "Pending/running data, if any, are provisional; filled endpoints mark actual target attainment and crosses indicate unsuccessful termination.")
    if not preconditioned:
        caption=caption.replace('All use the same positive exponential-sum right preconditioner.', 'All displayed methods run without preconditioning (M=I).')
        caption=caption.replace('The native iteration is on C=A M and its transformed residual C(b-Cu); the physical iterate is x=sum_j y_j M_j(v_j).',
            'The native iteration uses A, the transformed residual A(b-Ax), and x=V y; sketched columns are S A^2 v_j.')
        caption=caption.replace('Finite TT truncation makes preconditioner applications inexact;', 'Finite TT truncation perturbs the Arnoldi recurrence;')
        caption=caption.replace('preconditioned directions', 'solution directions').replace('setup, preconditioning, assembly', 'setup, assembly')
    if deferred:
        caption+=(' Full-solution recovery and independent actual-error evaluation are deferred to '
            'suspected convergence, termination, and any explicitly configured periodic checkpoints. '
            'Unchecked rows do not carry forward old actual errors or solution ranks. '
            'Actual backward errors and solution ranks are plotted as isolated measured points; '
            'unmeasured intervals have no interpolated curve. The two projected-relative-residual figures '
            'show the cheap small-problem residual trajectory, which is not an actual-error certificate. '
            'Their horizontal reference line is the check-trigger tolerance, not the acceptance criterion. '
            'Final solution recovery and actual-error verification are included in elapsed time. '
            'An unsuccessful actual check is not repeated at every subsequent step; the configured retry '
            'spacing applies unless termination requires a final check.')
        caption+=(' The black projected-residual curve is obtained from its Hessenberg small problem; '
            'the randomized curves use their respective sketched small problems. These progress indicators '
            'are different models; cross-method accuracy comparisons use independently measured eta_D.')
    if stta:
        caption+=(f' The red OTTS + STTA variant reconstructs the actual solution directions with two-sided Gaussian TT STTA, '
            f'target rank {c.get("stta_rank",50)}, oversampling {c.get("stta_oversampling",20)}; '
            'its Arnoldi truncation remains deterministic TT-SVD. Only the latest TT basis vector is retained by that variant; '
            'STTA samples may use temporary disk storage, whose I/O time is included. '
            'The STTA target rank can restrict solution rank below the common TT rank cap, and its error is not certified by the final TT-round tolerance. '
            'A final rank-one projection removes the Neumann null mode, reserving one rank when necessary; '
            'STTA acceptance also checks the relative nullspace component of the recovered solution.')
    if adaptive_kr:
        caption+=(' The blue KR variant uses adaptive KRP TT truncation and fused weighted Sum+Round solution assembly, '
            'not STTA solution recovery. It uses the paper\'s rank-proportional blocks and final SVD compression, '
            'with at least 16 fresh validation samples, a split tolerance budget, and a logged full-local-range QR repair '
            'only if the natural-rank boundary fails validation; the requested tolerance is unchanged. '
            'Its random seeds are displayed separately with the same line-style mapping as the red variant.')
    if 'tt_sdgmres_fused' in c['methods']:
        caption+=(' The purple variant uses fixed OTTS with ell=1 true TT inner products and no restarting. '
            'It applies section 5.2.1 by summing small contraction samples of the individual TT summands, '
            'without assembling block-sum TT cores. Section 5.2.2 is applied to implicit A*v rounding '
            'and directly contracted S*A^2*v, without forming product TT cores in these operations. '
            'Randomize-then-orthogonalize range construction uses independent empirical validation, '
            'followed by TT-SVD on the reduced cores; this is not STTA or a certified probability bound. '
            'The independent actual-residual evaluator may still form untruncated TT operator images. '
            'Outer sketch rows and block rank match the red OTTS baseline. No whitening or cached operator powers are used.')
    if 'tt_sdgmres_restart' in c['methods']:
        caption+=(' The purple variant restarts from the verified transformed residual A(b-Ax_base), '
            'retains a fixed Gaussian TTStack in each cycle, and chooses R/P only between cycles. '
            'The accumulated Arnoldi count includes rejected cycles; parameter selection, reconstruction, '
            'and actual residual checks are included in elapsed time. Probe scores are diagnostics, not OSE certificates. '
            'It uses deterministic TT-SVD and no STTA, preconditioner, basis whitening or recycled directions. '
            'These Drazin-system variants are not a verbatim reproduction of the ordinary TT-sGMRES paper.')
    if 'tt_sdgmres_fused_stta' in c['methods']:
        caption+=(f' The green OTTS + RTO + STTA variant uses the same outer OTTS map, ell=1 '
            'orthogonalization and fused RTO basis truncation as the purple variant, but captures each basis '
            f'direction once for STTA solution recovery with target rank {c.get("stta_rank",50)} and '
            f'oversampling {c.get("stta_oversampling",20)}. Only the latest full TT basis vector is retained; '
            'stored STTA samples are combined when a solution check is required. A final null-mode projection '
            'and independent actual-error evaluation are included in elapsed time. STTA recovery accuracy '
            'is not certified by the final TT-round tolerance. Identical projected trajectories can overlap; '
            'no curve offsets or artificial differences are introduced.')
    reused_methods=[m for m in c['methods'] if any(r['method']==m and
        (r['summary'].get('method_reuse') or r['summary'].get('baseline_reuse') or r['summary'].get('reused_from')) for r in records)]
    if reused_methods:
        fresh_methods=[m for m in c['methods'] if m not in reused_methods]
        caption+=' Earlier matching measurements retained with their original timings: '+', '.join(labels[m] for m in reused_methods)+'.'
        if fresh_methods: caption+=' Newly measured in this batch: '+', '.join(labels[m] for m in fresh_methods)+'.'
        caption+=' Per-result provenance identifies the original run; reused observations are not reported as fresh executions.'
    elif c.get('reuse_baseline_run') or c.get('reuse_method_runs'):
        caption+=' Earlier result sources were requested; only records with verified matching provenance are reused.'
    (figures/'caption.txt').write_text(caption,encoding='utf-8')
    manifest=dict(config=c,time_axis=dict(scale='linear',display_window_seconds=TIME_WINDOW_SECONDS,
        observations_after_display_window=sum(isinstance(r.get('algorithm_seconds'),(int,float)) and
            r['algorithm_seconds']>TIME_WINDOW_SECONDS[1] for r in rows_export),complete_trajectories='source_data.csv'),
        records=[dict(n=r['n'],method=r['method'],seed=r['seed'],summary=r['summary']) for r in records],
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in figures.iterdir() if p.suffix in ('.csv','.pdf','.png','.svg')})
    style.write_json(figures/'figure_manifest.json',manifest)
