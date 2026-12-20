"""Add an explicit resume cell without changing the saved experiment cells."""
import hashlib
import json
from pathlib import Path
import textwrap

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / 'drazin_correctness' / 'Drazin_correctness_L4.ipynb'


def main():
    raw = NOTEBOOK.read_bytes()
    notebook = json.loads(raw)
    original = [c for c in notebook['cells']
                if c.get('metadata', {}).get('id') != 'scaling-resume']
    by_id = {c.get('metadata', {}).get('id'): c for c in original}
    source = '# @title 实验二：仅补跑未完成项（保留已保存结果）\n'
    source += (HERE / 'resume_missing.py').read_text(encoding='utf-8')
    source += '\n\n# 续跑结束后，生成图表并保存精简结果包。\n'
    source += "SCALING_WORK = Path('/content/storage_scaling')\nSCALING_GPU = 'L4'\n"
    source += 'try:\n' + textwrap.indent(''.join(by_id['scaling-figures']['source']), '    ')
    source += "\nexcept Exception as figure_error:\n    print('Figure generation failed; saving measured data:', repr(figure_error), flush=True)\n"
    source += ''.join(by_id['scaling-archive']['source'])
    compile(source, 'scaling-resume', 'exec')
    cell = dict(cell_type='code', execution_count=None, outputs=[],
                metadata=dict(id='scaling-resume', storage_scaling_prepared=True),
                source=source.splitlines(keepends=True))
    existing = next((c for c in notebook['cells']
                     if c.get('metadata', {}).get('id') == 'scaling-resume'), None)
    if existing is not None:
        if existing.get('outputs'):
            raise RuntimeError('The resume cell already has output; preserve it and inspect before editing.')
        existing['source'] = cell['source']
    else:
        index = next(i for i, c in enumerate(notebook['cells'])
                     if c.get('metadata', {}).get('id') == 'scaling-run')
        notebook['cells'].insert(index + 1, cell)
    encoded = json.dumps(notebook, ensure_ascii=False, indent=1).encode('utf-8')
    check = json.loads(encoded)
    assert [c for c in check['cells']
            if c.get('metadata', {}).get('id') != 'scaling-resume'] == original
    if NOTEBOOK.read_bytes() != raw:
        raise RuntimeError('The local notebook changed concurrently; no file was overwritten.')
    NOTEBOOK.write_bytes(encoded)
    print(json.dumps(dict(original_cells_preserved=len(original),
                          cell_count=len(check['cells']),
                          before_sha256=hashlib.sha256(raw).hexdigest(),
                          after_sha256=hashlib.sha256(encoded).hexdigest(),
                          execution_started=False)))


if __name__ == '__main__':
    main()
