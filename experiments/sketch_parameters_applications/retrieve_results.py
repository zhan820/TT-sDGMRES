"""Verify and recover saved Colab archives for experiments 4, 6 and 7.

Run ``python retrieve_results.py`` after saving the cloud notebook locally at
its existing path.  Missing stages are reported and may be recovered later.
This tool does not connect to Colab or run experiments.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tempfile
import zipfile


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / 'Experiments_4_6_7_L4.ipynb'
PREFIX = 'sketch_parameters_applications'
NUMBERS = (4, 6, 7)
EXPERIMENTS = {'sketch': 4, 'parameters': 6, 'applications': 7}
IDENTITY_FIELDS = ('protocol', 'formal', 'requested_gpu', 'dtype', 'experiments',
                   'planned_counts', 'cases', 'source_sha256', 'environment')


def output_text(cell):
    chunks = []
    for output in cell.get('outputs', []):
        value = output.get('text')
        if value is None:
            value = output.get('data', {}).get('text/plain', '')
        chunks.append(''.join(value) if isinstance(value, list) else value)
    return ''.join(chunks)


def read_archive(cell, number):
    text = output_text(cell)
    start = f'EXPERIMENT_{number}_ARCHIVE_BASE64_BEGIN'
    end = f'EXPERIMENT_{number}_ARCHIVE_BASE64_END'
    if start not in text and end not in text:
        return None
    pattern = re.escape(start) + r'\s+([A-Za-z0-9+/=\s]+?)\s+' + re.escape(end)
    matches = list(re.finditer(pattern, text))
    if len(matches) != 1 or text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f'Experiment {number}: incomplete or repeated archive markers.')
    declarations = []
    for line in text[:matches[0].start()].splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and value.get('experiment') == number:
            if value.get('archive') == f'experiment_{number}_results.zip':
                declarations.append(value)
    if len(declarations) != 1:
        raise ValueError(f'Experiment {number}: expected one matching checksum declaration.')
    declaration = declarations[0]
    data = base64.b64decode(re.sub(r'\s', '', matches[0].group(1)), validate=True)
    if (declaration.get('bytes') != len(data)
            or declaration.get('sha256') != hashlib.sha256(data).hexdigest()):
        raise ValueError(f'Experiment {number}: archive checksum or size mismatch.')
    return declaration, data


def checked_relative(name):
    name = name.replace('\\', '/')
    path = PurePosixPath(name)
    if (path.is_absolute() or not path.parts or path.parts[0] != PREFIX
            or any(part in ('.', '..') or ':' in part or '\x00' in part
                   or part.rstrip(' .') != part for part in path.parts)):
        raise ValueError('Unsafe archive member: ' + name)
    if len(path.parts) < 2:
        raise ValueError('Archive member has no relative filename: ' + name)
    return Path(*path.parts[1:])


def checked_target(root, relative):
    target = (root / relative).resolve()
    if root not in target.parents:
        raise ValueError('Archive target escapes the destination: ' + str(relative))
    return target


def unpack(data):
    members = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            relative = checked_relative(info.filename)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('Archive symlink is not permitted: ' + info.filename)
            if relative in members:
                raise ValueError('Repeated archive member: ' + info.filename)
            members[relative] = archive.read(info)  # zipfile also checks member CRC.
    return members


def json_value(data, label):
    try:
        return json.loads(data.decode('utf-8'))
    except (UnicodeError, ValueError) as exc:
        raise ValueError('Invalid JSON in ' + str(label)) from exc


def formal_counts(members):
    manifest_path = Path('results_L4/manifest.json')
    if manifest_path not in members:
        return None, {number: 0 for number in NUMBERS}
    manifest = json_value(members[manifest_path], manifest_path)
    environment = manifest.get('environment', {})
    if (manifest.get('formal') is not True or environment.get('device') != 'cuda'
            or 'L4' not in environment.get('actual_gpu', '').split()):
        raise ValueError('The results_L4 manifest does not describe a formal L4 run.')
    counts = {number: 0 for number in NUMBERS}
    for relative, data in members.items():
        if relative.parent != Path('results_L4/records') or relative.suffix != '.json':
            continue
        record = json_value(data, relative)
        number = EXPERIMENTS.get(record.get('experiment'))
        allowed_phases = ('embedding',) if number == 4 else ('timing', 'trace')
        if number is None or record.get('phase') not in allowed_phases:
            raise ValueError('Non-formal or unknown record in results_L4: ' + str(relative))
        counts[number] += 1
    return manifest, counts


def same_content(relative, old, new):
    if old == new:
        return True
    if relative.suffix != '.json':
        return False
    try:
        old_value = json_value(old, relative)
        new_value = json_value(new, relative)
    except ValueError:
        return False
    # The compact archive deliberately omits model_history.  Preserve any
    # already-recovered full history when all retained fields agree.
    if relative.parent.name == 'records':
        if isinstance(old_value, dict) and isinstance(new_value, dict):
            if 'model_history' not in new_value:
                old_value.pop('model_history', None)
    return old_value == new_value


def may_update(relative, old, new):
    if relative == Path('results_L4/manifest.json'):
        old_value = json_value(old, relative)
        new_value = json_value(new, relative)
        if any(old_value.get(k) != new_value.get(k) for k in IDENTITY_FIELDS):
            raise ValueError('Existing formal results use different source, protocol or hardware.')
        return True
    # Only regenerated, top-level result reports may evolve between stages.
    # Source snapshots, fixed spaces and all individual records are immutable.
    return (relative.parent == Path('results_L4')
            and relative.suffix in ('.json', '.csv', '.md'))


def atomic_write(target, data):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.retrieve-',
                                         suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
        os.replace(str(temporary), str(target))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def recover_stage(root, number, declaration, data):
    members = unpack(data)
    manifest, counts = formal_counts(members)
    if manifest is None or counts[number] == 0:
        return dict(experiment=number, status='no_formal_results', record_count=0,
                    message='Archive contains no formal records for this stage; nothing extracted.')
    archived_records = {relative.name for relative in members
                        if relative.parent == Path('results_L4/records')}
    existing_records = {path.name for path in (root / 'results_L4/records').glob('*.json')}
    older_snapshot = not existing_records.issubset(archived_records)
    writes = []
    separate_smoke_checks = []
    for relative, content in members.items():
        target = checked_target(root, relative)
        old = target.read_bytes() if target.exists() else None
        if old is not None:
            if same_content(relative, old, content):
                continue
            # A fresh L4 session repeats the same small checks with new timings.
            # Their unmodified originals remain in each checksum-verified ZIP.
            # Never apply this exception to formal records or source snapshots.
            if (relative.parent == Path('gpu_checks/records') and relative.suffix == '.json'
                    and all(json_value(raw, relative).get('phase') == 'smoke'
                            for raw in (old, content))):
                separate_smoke_checks.append(relative.name)
                continue
            if not may_update(relative, old, content):
                raise ValueError('Existing raw record/source differs: ' + str(target))
            if older_snapshot:
                # Re-reading an earlier stage must not replace reports that
                # already summarize a later, more complete result set.
                continue
        writes.append((target, old, content))
    archive_path = checked_target(root, Path(declaration['archive']))
    old_archive = archive_path.read_bytes() if archive_path.exists() else None
    if old_archive != data:
        writes.append((archive_path, old_archive, data))
    # Preflight every conflict before replacing anything in this stage.
    for target, old, content in writes:
        current = target.read_bytes() if target.exists() else None
        if current != old:
            raise RuntimeError('File changed during recovery: ' + str(target))
        atomic_write(target, content)
    planned = manifest.get('planned_counts', {}).get(str(number))
    return dict(experiment=number, status='verified_and_recovered',
                record_count=counts[number], cumulative_counts=counts,
                planned_count=planned,
                all_planned_records_present=(counts[number] == planned),
                files_written=len(writes), sha256=declaration['sha256'],
                repeated_smoke_checks_kept_in_zip=separate_smoke_checks,
                excluded=declaration.get('excluded', []))


def recover(notebook_path=NOTEBOOK, output=HERE):
    notebook = json.loads(Path(notebook_path).read_text(encoding='utf-8'))
    root = Path(output).resolve()
    reports = []
    for number in NUMBERS:
        cells = [cell for cell in notebook.get('cells', [])
                 if cell.get('id', cell.get('metadata', {}).get('id')) == f'spa-archive{number}']
        if len(cells) > 1:
            raise ValueError(f'Experiment {number}: repeated archive cells.')
        archive = read_archive(cells[0], number) if cells else None
        if archive is None:
            reports.append(dict(experiment=number, status='archive_not_saved', record_count=0))
            continue
        reports.append(recover_stage(root, number, *archive))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, default=NOTEBOOK)
    parser.add_argument('--output', type=Path, default=HERE,
                        help='Project directory to restore into; defaults to this script directory.')
    args = parser.parse_args()
    try:
        reports = recover(args.notebook, args.output)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(json.dumps(dict(status='recovery_failed', error=str(exc)), ensure_ascii=False))
        return 1
    for report in reports:
        print(json.dumps(report, ensure_ascii=False))
    if not any(report['status'] == 'verified_and_recovered' for report in reports):
        print(json.dumps(dict(status='no_saved_formal_archive',
                              message='尚无已保存的正式结果包；未恢复正式实验数据。'), ensure_ascii=False))
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
