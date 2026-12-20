"""Save all confirmed L4 records before changing the Colab runtime.

Run after loading the checked resume_missing helper as CHECKPOINT_HELPER.
This module does not start or stop any experiment process.
"""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile


def make_checkpoint(helper):
    helper['require_idle']()
    manifest, rows, _ = helper['validate_files']()
    root = helper['OUTPUT']
    if manifest['environment'].get('gpu') != 'NVIDIA L4':
        raise RuntimeError('The source manifest is not the recorded L4 experiment.')
    planned_keys = [key for key, _ in helper['expected_cases']()]
    ordered = [rows[key] for key in planned_keys if key in rows]
    # Reconcile derived logs with every saved record, including an orphan child
    # that may have completed after the notebook output reader was interrupted.
    summary = dict(planned_runs=30, recorded_cases=len(ordered),
                   completed_solves=sum('true_relative_residual' in row for row in ordered),
                   converged=sum(bool(row.get('residual_success')) for row in ordered),
                   all_cases_recorded=len(ordered) == 30,
                   environment=manifest['environment'])
    contents = {}
    for path in sorted(root.rglob('*')):
        if not path.is_file() or 'solutions' in path.relative_to(root).parts:
            continue
        if path.name == 'checkpoint_seal.json' or path.suffix not in ('.json', '.jsonl', '.py', '.csv', '.md'):
            continue
        contents[path.relative_to(root).as_posix()] = path.read_bytes()
    contents['results.jsonl'] = ''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                      for row in ordered).encode('utf-8')
    contents['summary.json'] = (json.dumps(summary, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    helper['require_idle']()
    _, rechecked, _ = helper['validate_files']()
    if rows != rechecked:
        raise RuntimeError('Records changed while capturing the checkpoint; rerun after the batch is idle.')
    seal = dict(format='storage_scaling_checkpoint_v1',
                records_complete_snapshot=True, no_active_runner=True,
                manifest_sha256=hashlib.sha256(contents['manifest.json']).hexdigest(),
                record_hashes={key: helper['semantic_hash'](row) for key, row in rows.items()},
                files={name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
                excluded_directories=['solutions'],
                scope='All records, full histories and frozen source; large solution arrays stay in the original runtime.')
    contents['checkpoint_seal.json'] = json.dumps(seal, ensure_ascii=False, indent=2).encode('utf-8')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(contents.items()):
            archive.writestr('results_L4/' + name, data)
    raw = buffer.getvalue()
    target = root.parent / 'storage_scaling_L4_checkpoint.zip'
    target.write_bytes(raw)
    print(json.dumps(dict(event='l4_checkpoint_saved', archive=target.name,
                          saved_records=len(rows), missing_cases=30-len(rows),
                          bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                          formal_run_started=False)), flush=True)
    print('SCALING_CHECKPOINT_BASE64_BEGIN', flush=True)
    print(base64.b64encode(raw).decode('ascii'), flush=True)
    print('SCALING_CHECKPOINT_BASE64_END', flush=True)
    print('Progress saved in notebook output. Save the notebook before changing hardware.', flush=True)
    return raw


if __name__ == '__main__':
    make_checkpoint(CHECKPOINT_HELPER)
