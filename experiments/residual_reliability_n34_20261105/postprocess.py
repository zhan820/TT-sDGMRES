"""Local batch postprocessing for this experiment; no user notifications.

The numerical worker is a separate unit and is never started, stopped or
modified here. Rebuild measured plots as checkpoints arrive, and save final
plots, CSVs, PDF geometry audits and an executed review notebook when done.
"""
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'results'
UNIT='case3-residual-n34-20261105.service'


def running():
    return any(subprocess.run(['systemctl','is-active','--quiet',unit]).returncode==0
               for unit in [UNIT,'case3-residual-n34-d9-recheck-20261105.service'])


def command(args):
    result=subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,capture_output=True,text=True)
    if result.returncode:
        raise RuntimeError(result.stdout+'\n'+result.stderr)
    return result.stdout


def plot_and_audit():
    print(command(['plot_results.py',RESULTS]).strip(),flush=True)
    for pdf in sorted((RESULTS/'figures').glob('*.pdf')):
        if pdf.name.endswith('.collision.pdf'):continue
        text=command([ROOT/'_qa/audit_pdf_text.py',pdf,'--min-pt','5','--json'])
        pdf.with_suffix('.text-audit.json').write_text(text,encoding='utf-8')
        command([ROOT/'_qa/audit_figure_collisions.py',pdf,'--json-out',
                 pdf.with_suffix('.collision.json'),'--overlay-pdf',pdf.with_suffix('.collision.pdf')])
    (RESULTS/'figures/qa_notes.json').write_text(json.dumps(dict(
        target='Mathematical journal; SIAM-like serif plots',
        font_policy='STIXGeneral serif intentionally follows the mathematical-paper reference; generic Nature sans-serif source check is inapplicable',
        glyph_floor='5 pt; checked from final PDF',
        width_mm=172.72,source_width_note='6.8 inches chosen for the mathematical-paper double-column layout',
        seed_policy='Representative seed 3 fixed before running. Dimension summary shows every fixed seed and medians; no confidence interval or significance claim',
        mapping='Matched-iteration plot uses the intersection of true checkpoints in all 20 runs, paired ratios before median, interquartile bands and every seed at the last shared checkpoint. Full residual plots use norm(Ab) for both curves; original normalization and first-crossing statistics preserved separately. No synthetic data',
        static_preflight_exceptions='Generic Nature font-family warning is an intentional SIAM-style serif choice; no TIFF required for vector line figures; every seed shown in dimension plot, so no hidden variation behind median bars',
        interpolation='Only lines joining actual diagnostic checkpoints; no smoothing or synthetic points',
        axes='Matched comparison uses only shared observed checkpoints; full convergence plots separately retain every observation beyond this interval. Maximum 200 steps is a solver budget, not a forced blank axis range'
    ),indent=2),encoding='utf-8')


def archive():
    with zipfile.ZipFile(ROOT/'results_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in RESULTS.rglob('*'):
            if f.is_file() and f.suffix in ['.json','.csv','.pdf','.svg','.png']:
                z.write(f,f.relative_to(ROOT))
        for name in ['Residual_reliability.ipynb','validation.json','provenance.json','source_manifest.json','README.md',
                     'AUDIT_20261105.md','residual_definition_validation.json','diagnostic_memory_validation.json',
                     'recheck_design.json','recheck_result.json']:
            if (ROOT/name).exists():z.write(ROOT/name,name)


def save_state(status,error=None):
    (ROOT/'postprocess_status.json').write_text(json.dumps(dict(status=status,error=error,
        updated_unix=time.time()),indent=2),encoding='utf-8')


def main():
    save_state('running')
    try:
        # The worker imports the numerical libraries before writing design.
        # Wait for that atomic write instead of racing the worker startup.
        startup_deadline=time.monotonic()+60
        while not (RESULTS/'design.json').exists():
            if not running() or time.monotonic()>=startup_deadline:
                raise RuntimeError('Numerical worker has not produced its experiment design')
            time.sleep(1)
        while running():
            plot_and_audit()
            for _ in range(6):
                time.sleep(20)
                if not running():break
        plot_and_audit()
        import nbformat
        from nbclient import NotebookClient
        notebook=nbformat.read(ROOT/'Residual_reliability.ipynb',as_version=4)
        NotebookClient(notebook,timeout=180,kernel_name='case3',
                       resources={'metadata':{'path':str(ROOT)}}).execute()
        nbformat.write(notebook,ROOT/'Residual_reliability.ipynb')
        # The notebook's plotting cell also exports the figures. Audit the
        # authoritative files again after that last export before archiving.
        plot_and_audit()
        archive()
        progress=json.loads((RESULTS/'progress.json').read_text())
        complete=len(progress['completed'])==progress['total']
        converged=complete and all(item['status']=='all_true_target_met' for item in progress['completed'])
        save_state('complete' if converged else 'finished_with_unconverged_runs' if complete
                   else 'worker_ended_with_incomplete_results')
    except Exception:
        error=traceback.format_exc();print(error,flush=True);save_state('failed',error)
        raise


if __name__=='__main__':main()
