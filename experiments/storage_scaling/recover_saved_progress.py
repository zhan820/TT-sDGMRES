"""Preserve measured rows visible in saved Colab output after an interruption."""
import csv
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
NOTEBOOK=HERE.parent/'drazin_correctness'/'Drazin_correctness_L4.ipynb'


def main():
    nb=json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    cell=next(c for c in nb['cells'] if c.get('metadata',{}).get('id')=='scaling-run')
    text=''.join(''.join(o.get('text',[])) for o in cell.get('outputs',[]))
    events=[json.loads(line) for line in text.splitlines() if line.startswith('{')]
    rows={r['run_key']:{k:v for k,v in r.items() if k!='event'}
          for r in events if r.get('event')=='recorded'}
    rows=list(rows.values())
    last_started=next((r for r in reversed(events) if r.get('event')=='case_start'),None)
    errors=[dict(type=o.get('ename'),message=o.get('evalue')) for o in cell.get('outputs',[])
            if o.get('output_type')=='error']
    output=HERE/'results_L4'
    output.mkdir(exist_ok=True)
    records=output/'records'
    records.mkdir(exist_ok=True)
    for row in rows:
        target=records/(row['run_key']+'.json')
        if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=row:
            raise RuntimeError('Conflicting saved record: '+row['run_key'])
        target.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf-8')
    log=output/'results.jsonl'
    if log.exists():
        old=[json.loads(l) for l in log.read_text(encoding='utf-8').splitlines() if l.strip()]
        if old!=rows[:len(old)]:
            raise RuntimeError('Existing raw log is not a prefix of notebook records.')
    log.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    with (output/'recorded_results.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();writer.writerows(rows)
    status=dict(status='interrupted_not_complete',actual_gpu='NVIDIA L4',planned_cases=30,
                confirmed_saved_records=len(rows),confirmed_converged=sum(r.get('residual_success',False) for r in rows),
                last_started_case=last_started,notebook_errors=errors,
                source='Saved Colab scaling-run stream output; histories and solutions not retrieved',
                live_runtime_status='unverified after browser automation connection closed')
    (output/'retrieval_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(status,ensure_ascii=False))


if __name__=='__main__':
    main()
