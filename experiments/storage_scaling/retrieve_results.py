"""Extract and verify the compact experiment-2 archive from the saved notebook."""
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
import zipfile

HERE=Path(__file__).resolve().parent
NOTEBOOK=HERE.parent/'drazin_correctness'/'Drazin_correctness_L4.ipynb'


def read_json(content):
    return json.loads(content.decode('utf-8-sig'))


def read_rows(content):
    rows=[json.loads(line) for line in content.decode('utf-8-sig').splitlines() if line.strip()]
    keys=[row.get('run_key') for row in rows]
    if any(not isinstance(key,str) or not key for key in keys) or len(set(keys))!=len(keys):
        raise RuntimeError('Result log contains missing or duplicate run keys.')
    return rows


def archive_members(data):
    members={}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            parts=info.filename.split('/')
            if (info.is_dir() or '\\' in info.filename or ':' in info.filename
                    or any(part in ('','.', '..') for part in parts)
                    or parts[0] not in ('results_A100','results_L4','results_T4')
                    or ((info.external_attr >> 16) & 0o170000)==0o120000):
                raise RuntimeError('Unsafe archive member: '+info.filename)
            if info.filename in members:
                raise RuntimeError('Duplicate archive member: '+info.filename)
            members[info.filename]=archive.read(info)
    roots={name.split('/')[0] for name in members}
    if len(roots)!=1:
        raise RuntimeError('Expected exactly one result directory in archive.')
    root=next(iter(roots))
    log=root+'/results.jsonl'
    if log not in members:
        raise RuntimeError('Archive has no result log.')
    rows=read_rows(members[log])
    for row in rows:
        record=root+'/records/'+row['run_key']+'.json'
        if record not in members or read_json(members[record])!=row:
            raise RuntimeError('Archive record/log mismatch: '+row['run_key'])
    record_names={name for name in members if name.startswith(root+'/records/')}
    if record_names!={root+'/records/'+row['run_key']+'.json' for row in rows}:
        raise RuntimeError('Archive contains records missing from its result log.')
    summary=read_json(members[root+'/summary.json'])
    expected=dict(recorded_cases=len(rows),
                  completed_solves=sum('true_relative_residual' in row for row in rows),
                  converged=sum(bool(row.get('residual_success')) for row in rows),
                  all_cases_recorded=len(rows)==summary['planned_runs'])
    if summary['planned_runs']<len(rows) or any(summary.get(k)!=v for k,v in expected.items()):
        raise RuntimeError('Archive summary does not agree with its result log.')
    return members,root,rows


def notebook_archive(notebook):
    candidates=[]
    for cell in notebook['cells']:
        if cell.get('metadata',{}).get('id') not in ('scaling-archive','scaling-resume'):
            continue
        text=''.join(''.join(out.get('text','')) for out in cell.get('outputs',[]))
        for match in re.finditer(r'SCALING_ARCHIVE_BASE64_BEGIN\s+([A-Za-z0-9+/=\s]+?)\s+SCALING_ARCHIVE_BASE64_END',text):
            declarations=[]
            for line in text[:match.start()].splitlines():
                if line.startswith('{'):
                    try:
                        item=json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get('archive')=='storage_scaling_results.zip':
                        declarations.append(item)
            if not declarations:
                raise RuntimeError('Archive declaration is missing.')
            declaration=declarations[-1]
            data=base64.b64decode(re.sub(r'\s','',match.group(1)),validate=True)
            if len(data)!=declaration['bytes'] or hashlib.sha256(data).hexdigest()!=declaration['sha256']:
                raise RuntimeError('Archive checksum or size mismatch.')
            members,root,rows=archive_members(data)
            candidates.append((data,declaration,members,root,rows))
    if not candidates:
        raise RuntimeError('Compact archive is not present in saved notebook outputs.')
    chosen=max(candidates,key=lambda item:len(item[4]))
    for candidate in candidates:
        if candidate[3]!=chosen[3] or candidate[4]!=chosen[4][:len(candidate[4])]:
            raise RuntimeError('Saved notebook archives contain conflicting records.')
    return chosen


def derived_file(relative):
    parts=relative.split('/')
    if len(parts)!=2:
        return False
    name=parts[-1]
    return (name in {'storage_scaling_all_runs.csv','storage_scaling_summary.csv',
                     'storage_scaling_tt_seed_summary.csv','storage_scaling_results.md',
                     'storage_scaling_plot_manifest.json'}
            or any(name==stem+suffix
                   for stem in ('storage_scaling_overview','storage_scaling_residual_checks')
                   for suffix in ('.axes_geometry.json','.alignment.json','.collision-audit.json','.qa.json')))


def extract_archive(data,members,root,rows,destination=HERE):
    destination=Path(destination).resolve()
    old_log=destination/root/'results.jsonl'
    old_rows=read_rows(old_log.read_bytes()) if old_log.exists() else []
    if old_rows!=rows[:len(old_rows)]:
        raise RuntimeError('Incoming result log does not extend the existing records unchanged.')
    # Validate every member before writing any files, including existing recovered records.
    snapshots={}
    writes={}
    for name,content in members.items():
        target=(destination/name).resolve()
        if destination not in target.parents:
            raise RuntimeError('Archive target escapes destination: '+name)
        previous=target.read_bytes() if target.exists() else None
        snapshots[target]=previous
        if previous==content:
            continue
        if previous is not None:
            if name.endswith('.json') and read_json(previous)==read_json(content):
                continue  # Preserve original bytes when only JSON formatting differs.
            if name==root+'/results.jsonl':
                pass  # Strict prefix equality was checked above.
            elif name==root+'/summary.json':
                old,new=read_json(previous),read_json(content)
                if (old.get('environment')!=new.get('environment')
                        or old.get('planned_runs')!=new.get('planned_runs')
                        or old.get('recorded_cases',0)>len(old_rows)):
                    raise RuntimeError('Existing summary conflicts with incoming observations.')
            elif not derived_file(name):
                raise RuntimeError('Existing raw file differs: '+str(target))
        writes[target]=content
    incoming_keys={row['run_key'] for row in rows}
    for target in (destination/root/'records').glob('*.json'):
        if target.stem not in incoming_keys:
            raise RuntimeError('Existing record is absent from incoming archive: '+target.name)
    archive_target=destination/'storage_scaling_results.zip'
    snapshots[archive_target]=archive_target.read_bytes() if archive_target.exists() else None
    writes[archive_target]=data
    destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.scaling-extract-',dir=destination) as temporary:
        staged=[]
        for index,(target,content) in enumerate(writes.items()):
            stage=Path(temporary)/str(index)
            stage.write_bytes(content)
            staged.append((stage,target))
        # A concurrent local change also aborts before the first replacement.
        for target,previous in snapshots.items():
            current=target.read_bytes() if target.exists() else None
            if current!=previous:
                raise RuntimeError('Local file changed during extraction: '+str(target))
        for stage,target in staged:
            target.parent.mkdir(parents=True,exist_ok=True)
            stage.replace(target)


def main():
    notebook=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    data,declaration,members,root,rows=notebook_archive(notebook)
    extract_archive(data,members,root,rows)
    print(json.dumps(dict(status='verified_and_extracted',recorded_cases=len(rows),**declaration)))


if __name__=='__main__':
    main()
