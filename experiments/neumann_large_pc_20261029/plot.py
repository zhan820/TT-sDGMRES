"""Reuse the established mathematical-paper layout, with Neumann-specific provenance."""
from pathlib import Path
import hashlib
import os
from experiments.restart_reuse_comparison_20261029 import plot as style


def main(runroot,run_qa=False):
    runroot=Path(runroot).resolve(); figures=runroot/'figures'; figures.mkdir(exist_ok=True)
    root=Path(__file__).resolve().parents[2]
    if (root/'vendor/figure_qa').is_dir(): style.SKILL=root/'vendor/figure_qa'
    config,records=style.load_runs(runroot)
    contract=dict(question='Does restart/reuse improve the preconditioned Neumann solve at this size?',
        claim='No speed or convergence advantage is presumed; all planned outcomes are retained.',
        backend='Python/matplotlib',archetype='quantitative grid',
        panel_roles=dict(a='actual transformed backward error versus cumulative iterations',
                         b='same acceptance error versus full solver time, including preconditioning'),
        secondary='paired four-arm timing with unsuccessful runs explicitly marked',
        uncertainty='all prespecified seeds, individual trajectories; no aggregate intervals',
        export=dict(width_mm=183,height_mm=100,editable_pdf_svg=True,png_dpi=600,minimum_glyph_pt=5),
        target=config['target'])
    style.write_json(figures/'figure_contract.json',contract)
    counts,table=style.export_source_data(runroot,config,records)
    geometry=style.draw_main(config,records,runroot)
    style.draw_ablation(config,records,runroot)
    caption=(f"Preconditioned Neumann problem, n={config['n']}, d={config['d']}, "
        f"N={config['n']**config['d']:,}, Drazin index one. All arms use ell=1, "
        f"the same {2*config['exponential_q']+1}-term exponential-sum right preconditioner, "
        "ordinary deterministic TT rounding, and matched random sketch seeds. "
        "Baseline has no restarting or operator-power cache; the four-arm comparison separates those components. "
        "No whitening is used. The preconditioner removes the constant null mode and approximates the inverse on the positive spectrum. "
        "Its TT rounding makes its applications inexact: the actual preconditioned directions Z are stored, "
        "the reduced problem uses S*A^2*Z, and the update uses Z*y. "
        "Acceptance uses eta_D=||A(b-Ax)||/(||A||^2*||x||+||Ab||), evaluated with untruncated TT contractions, "
        f"with target {config['target']:.0e}; a small sketched residual alone is insufficient. "
        "Panel a reports cumulative iterations and panel b elapsed solver time. "
        "Setup, preconditioning, cache probes, monitoring, actual residual evaluations and solution assembly are all timed; "
        "common right-hand-side construction is excluded and reported separately. The initial x=0 has time zero; "
        "initial setup costs appear in subsequent elapsed times. The time axis is linear on [0,0.1] seconds and logarithmic thereafter. "
        "All seeds are drawn separately; no smoothing, interpolated crossings or invented data are used. "
        "Filled endpoints indicate target attainment; crosses in the timing comparison indicate unsuccessful termination, "
        "whose time is not time-to-target. Raw histories and failures are retained. "
        "This figure compares restart/reuse under a shared preconditioner; it does not measure acceleration relative to no preconditioning.")
    (figures/'caption.txt').write_text(caption+'\n',encoding='utf-8')
    manifest=dict(config=config,observations=counts,primary=geometry,run_table_rows=len(table),
        sources=[{k:r.get(k) for k in ('method','seed','source','sha256')} for r in records],
        policy='Every planned run retained; no faster-method assumption; failure times are not times to target',
        adaptation='Established serif/STIX mathematical-paper style, unchanged geometry; new Neumann data and caption')
    if run_qa:
        os.environ.setdefault('PYTHONIOENCODING','utf-8')
        manifest['qa']=style.qa(runroot)
    manifest['exports']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in figures.iterdir()
                         if p.suffix in ('.png','.pdf','.svg','.csv')}
    style.write_json(figures/'figure_manifest.json',manifest)
    return manifest
