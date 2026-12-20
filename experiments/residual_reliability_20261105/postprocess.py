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
UNIT='case3-residual-study-20261105.service'


def running():
    r=subprocess.run(['systemctl','is-active','--quiet',UNIT])
    return r.returncode==0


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
        seed_policy='Representative seed 3 fixed before running; no seed aggregation in main panels; all seeds in CSV',
        interpolation='Only lines joining actual diagnostic checkpoints; no smoothing or synthetic points',
        axes='Common measured extent, includes every plotted observation; maximum 200 steps is a solver budget, not a forced blank axis range'
    ),indent=2),encoding='utf-8')


def archive():
    with zipfile.ZipFile(ROOT/'results_snapshot.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in RESULTS.rglob('*'):
            if f.is_file() and f.suffix in ['.json','.csv','.pdf','.svg','.png']:
                z.write(f,f.relative_to(ROOT))
        for name in ['Residual_reliability.ipynb','validation.json','provenance.json','source_manifest.json','README.md']:
            z.write(ROOT/name,name)


def save_state(status,error=None):
    (ROOT/'postprocess_status.json').write_text(json.dumps(dict(status=status,error=error,
        updated_unix=time.time()),indent=2),encoding='utf-8')


def main():
    save_state('running')
    try:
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
        save_state('complete' if complete else 'worker_ended_with_incomplete_results')
    except Exception:
        error=traceback.format_exc();print(error,flush=True);save_state('failed',error)
        raise


if __name__=='__main__':main()
