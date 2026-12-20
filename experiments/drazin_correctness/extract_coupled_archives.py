"""Recover verified Colab result archives from the saved working notebook."""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

HERE = Path(__file__).resolve().parent


def recover():
    notebook = json.loads((HERE/'Drazin_correctness_L4.ipynb').read_text(encoding='utf-8'))
    chunks, declared = {}, {}
    for cell in notebook['cells']:
        if '# Archive both formal passes' not in ''.join(cell.get('source', [])):
            continue
        for output in cell.get('outputs', []):
            raw = output.get('text', [])
            raw = ''.join(raw) if isinstance(raw, list) else raw
            for line in raw.splitlines():
                try:
                    item = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(item, dict) and ('archive' in item or 'file' in item):
                    declared[item.get('archive', item.get('file'))] = item
            html = output.get('data', {}).get('text/html', [])
            html = ''.join(html) if isinstance(html, list) else html
            for name, payload in re.findall(r'download="([^"]+)" href="data:application/octet-stream;base64,([A-Za-z0-9+/=]+)"', html):
                chunks[name] = base64.b64decode(payload, validate=True)
    recovered = []
    for name in ('coupled_analysis_a100.zip', 'coupled_full_a100.zip'):
        pieces = [key for key in sorted(chunks) if key == name or key.startswith(name+'.part')]
        if not pieces:
            raise RuntimeError('Missing archive output: '+name)
        for key in pieces:
            entry = declared[key]
            assert len(chunks[key]) == entry['bytes'], key
            assert hashlib.sha256(chunks[key]).hexdigest() == entry['sha256'], key
        content = b''.join(chunks[key] for key in pieces)
        entry = declared[name]
        assert len(content) == entry['bytes'], name
        assert hashlib.sha256(content).hexdigest() == entry['sha256'], name
        (HERE/name).write_bytes(content)
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            assert archive.testzip() is None
            for member in archive.infolist():
                target = (HERE/member.filename).resolve()
                if not target.is_relative_to(HERE.resolve()):
                    raise RuntimeError('Unsafe archive path: '+member.filename)
                if member.is_dir():
                    continue
                data = archive.read(member)
                if target.exists() and target.read_bytes() != data:
                    raise RuntimeError('Existing result differs: '+str(target))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        recovered.append(entry)
    print(json.dumps(recovered, indent=2))


if __name__ == '__main__':
    recover()
