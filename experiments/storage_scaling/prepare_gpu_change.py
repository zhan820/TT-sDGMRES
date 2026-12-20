"""Prepare the progress export step in the same notebook before a GPU change."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / 'drazin_correctness' / 'Drazin_correctness_L4.ipynb'


def main():
    raw = NOTEBOOK.read_bytes()
    notebook = json.loads(raw)
    cell = next(c for c in notebook['cells'] if c.get('metadata', {}).get('id') == 'scaling-resume')
    if cell.get('outputs'):
        raise RuntimeError('The resume cell has new output. Read it before replacing its source.')
    original = [c for c in notebook['cells'] if c is not cell]
    helper = (HERE / 'resume_missing.py').read_text(encoding='utf-8')
    source = '# @title 换 T4 前：保存全部 L4 进度（不启动实验）\n'
    source += "CHECKPOINT_HELPER = {'__name__': '_checkpoint_helpers'}\n"
    source += 'exec(compile(' + repr(helper) + ", 'checked_resume_helper', 'exec'), CHECKPOINT_HELPER)\n"
    source += (HERE / 'checkpoint_before_gpu_change.py').read_text(encoding='utf-8')
    compile(source, 'scaling-resume', 'exec')
    cell['source'] = source.splitlines(keepends=True)
    encoded = json.dumps(notebook, ensure_ascii=False, indent=1).encode('utf-8')
    check = json.loads(encoded)
    assert [c for c in check['cells'] if c.get('metadata', {}).get('id') != 'scaling-resume'] == original
    if NOTEBOOK.read_bytes() != raw:
        raise RuntimeError('Notebook changed concurrently.')
    NOTEBOOK.write_bytes(encoded)
    print(json.dumps(dict(before_sha256=hashlib.sha256(raw).hexdigest(),
                          after_sha256=hashlib.sha256(encoded).hexdigest(),
                          original_cells_preserved=len(original),
                          execution_started=False)))


if __name__ == '__main__':
    main()
