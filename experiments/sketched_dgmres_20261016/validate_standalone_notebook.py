"""Execute the complete notebook in isolation and prohibit project-source reads."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import tempfile

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOTEBOOK = HERE / 'TT_DGMRES_standalone.ipynb'


def main():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == 'code']
    for cell in code_cells:
        source = cell.source
        if source.startswith('%%tt_module'):
            source = source.split('\n', 1)[1]
        ast.parse(source)
        assert '# 本单元格用途：' in source

    isolated = Path(tempfile.mkdtemp(prefix='tt_dgmres_notebook_isolated_'))
    # This hook applies only inside the fresh notebook kernel. The validation
    # controller can still save its own report in the workspace afterward.
    forbidden = [str(ROOT.resolve()).casefold(),
                 str((Path(__file__).resolve().parents[1] / 'pytorch_version').resolve()).casefold()]
    guard_source = '''import os, sys
_forbidden_project_roots = FORBIDDEN
def _deny_external_project_source(event, args):
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.abspath(os.fsdecode(args[0])).casefold()
        if any(path == prefix or path.startswith(prefix + os.sep) for prefix in _forbidden_project_roots):
            raise PermissionError('Standalone audit: external project access blocked: ' + path)
sys.addaudithook(_deny_external_project_source)
print('Isolation audit enabled; external project and original backend cannot be read.')
'''.replace('FORBIDDEN', repr(forbidden))
    notebook.cells.insert(0, nbformat.v4.new_code_cell(guard_source))
    notebook.cells.append(nbformat.v4.new_code_cell('''
assert SELF_TEST_RESULTS['passed'] == 6
assert LAST_RUN is not None and RUN_MODE == 'smoke'
assert LAST_RUN['verification']['all_target_met']
assert len(LAST_RUN['rows']) == 2
assert all(row['iterations'] == 5 for row in LAST_RUN['rows'])
assert all(row['solution_ranks'] == [4] for row in LAST_RUN['rows'])
assert summary['whole_method_median_speedup'] is None
assert all(module.__file__.startswith('<single-notebook:')
           for name, module in sys.modules.items() if name in NOTEBOOK_MODULE_SOURCES)
print('SINGLE_NOTEBOOK_VALIDATION_PASSED')
'''))
    client = NotebookClient(notebook, timeout=180, kernel_name='python3',
                            resources={'metadata': {'path': str(isolated)}})
    client.execute()
    reports = sorted(isolated.glob('tt_dgmres_notebook_results/smoke_*/summary.json'))
    assert len(reports) == 1
    result = json.loads(reports[0].read_text(encoding='utf8'))
    report_dir = ROOT / 'output/sketched_dgmres_notebook_20261016'
    report_dir.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, report_dir / 'isolated_validation.ipynb')
    report = {
        'passed': True, 'source_notebook': str(NOTEBOOK),
        'code_cells_with_comments': len(code_cells),
        'fresh_kernel': True, 'working_directory': str(isolated),
        'external_project_access_blocked': forbidden,
        'six_math_tests_passed': True, 'tiny_comparison': result,
        'formal_12_to_the_6_run_started': False,
    }
    (report_dir / 'validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
