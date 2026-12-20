"""Restore the result archive embedded in the executed working notebook."""
from pathlib import Path
import base64
import hashlib
import io
import json
import re
import zipfile

HERE=Path(__file__).resolve().parent
notebook=HERE/'Experiments_3_5_L4.ipynb'
nb=json.loads(notebook.read_text(encoding='utf-8'))
cell=next(c for c in nb['cells'] if c.get('metadata',{}).get('id')=='ag-archive')
text=''.join(''.join(o.get('text',[])) for o in cell.get('outputs',[]) if o.get('output_type')=='stream')
match=re.search(r'ABLATION_GAP_ARCHIVE_BASE64_BEGIN\s+([A-Za-z0-9+/=\s]+?)\s+ABLATION_GAP_ARCHIVE_BASE64_END',text)
if not match:
    raise SystemExit('No completed archive output in saved notebook; no results were fabricated.')
metadata=next(json.loads(line) for line in text.splitlines() if line.startswith('{') and '"sha256"' in line)
data=base64.b64decode(re.sub(r'\s','',match.group(1)),validate=True)
if len(data)!=metadata['bytes'] or hashlib.sha256(data).hexdigest()!=metadata['sha256']:
    raise RuntimeError('Result archive checksum mismatch.')
root=HERE.parent.resolve()
with zipfile.ZipFile(io.BytesIO(data)) as z:
    for item in z.infolist():
        target=(root/item.filename).resolve()
        if target!=HERE.resolve() and HERE.resolve() not in target.parents:
            raise RuntimeError('Unsafe archive member: '+item.filename)
        if item.is_dir(): continue
        raw=z.read(item)
        if target.exists() and target.read_bytes()!=raw:
            # The generated JSON uses platform-specific newlines on Windows and Colab.
            if target == HERE/'experiment_plan.json' and json.loads(target.read_bytes()) == json.loads(raw):
                continue
            # Source snapshots are archived under results/source; working source must match.
            if 'results_L4' not in target.parts:
                raise RuntimeError('Working file differs; refusing to overwrite: '+str(target))
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(raw)
(HERE/'ablation_gap_results.zip').write_bytes(data)
print(json.dumps(dict(restored=True,bytes=len(data),sha256=metadata['sha256'])))

# The extra cell is independent of the scalar archive. Older notebooks can
# still be recovered when no solution archive was generated.
for extra in nb['cells']:
    if "print('AG_SOLUTIONS_END')" not in ''.join(extra.get('source',[])):
        continue
    stream=''.join(''.join(o.get('text',[])) for o in extra.get('outputs',[]) if o['output_type']=='stream')
    if 'AG_SOLUTIONS_END' not in stream:
        print('No completed TT solution archive yet.')
        continue
    info=next(json.loads(line) for line in stream.splitlines() if line.startswith('{') and '"sha256"' in line)
    block=bytearray()
    for line in stream.splitlines():
        if line.startswith('AG_SOLUTIONS_PART '):
            _,offset,encoded=line.split()
            if int(offset)!=len(block):
                raise ValueError('Missing or reordered TT solution chunk')
            block.extend(base64.b64decode(encoded,validate=True))
    if len(block)!=info['bytes'] or hashlib.sha256(block).hexdigest()!=info['sha256']:
        raise ValueError('TT solution archive checksum mismatch')
    results=HERE/'results_L4'
    with zipfile.ZipFile(io.BytesIO(block)) as z:
        paths=z.namelist()
        if len(paths)!=len(set(paths)) or len(paths)!=info['count'] or z.testzip():
            raise ValueError('Inconsistent TT solution archive')
        for name in paths:
            if not re.fullmatch(r'solutions/[0-9a-f]{16}\.npz',name):
                raise ValueError('Unexpected solution path: '+name)
            if not (results/'records'/(Path(name).stem+'.json')).is_file():
                raise ValueError('Solution lacks a run record: '+name)
            dest=results/name
            if dest.exists() and dest.read_bytes()!=z.read(name):
                raise ValueError('Different TT solution already present: '+name)
        (results/'solutions').mkdir(exist_ok=True)
        for name in paths:
            if not (results/name).exists():
                (results/name).write_bytes(z.read(name))
    print(json.dumps(dict(verified_solutions=len(paths),sha256=info['sha256'])))
