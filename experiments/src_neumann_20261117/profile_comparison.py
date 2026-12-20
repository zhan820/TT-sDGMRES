"""Diagnostic profiling; these overhead-inflated timings are NOT benchmarks."""
import json
import pstats
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'output/experiments/src_neumann_20261117/profile_diagnosis'
OUT.mkdir(parents=True,exist_ok=True)

for arm in ('baseline','src'):
    dest=OUT/arm
    dest.mkdir(exist_ok=False)
    print('PROFILE START',arm,flush=True)
    with (dest/'run.log').open('w',encoding='utf-8') as log:
        subprocess.run([sys.executable,'-X','utf8','-m','cProfile','-o',str(dest/'profile.pstats'),
                        str(HERE/'run_benchmark.py'),'--arm',arm,'--out',str(dest),
                        '--seed','20261117'],stdout=log,stderr=subprocess.STDOUT,check=True)
    stats=pstats.Stats(str(dest/'profile.pstats'))
    rows=[]
    for (filename,line,name),(primitive,calls,self_time,cumulative,callers) in stats.stats.items():
        rows.append(dict(file=filename,line=line,function=name,primitive_calls=primitive,calls=calls,
                         self_seconds=self_time,cumulative_seconds=cumulative))
    rows.sort(key=lambda r:r['cumulative_seconds'],reverse=True)
    selected=[r for r in rows if any(part in r['file'] for part in ('src_round.py','random_round.py'))]
    selected += [r for r in rows if r['function'] in ('einsum','contract_path','einsum_path')]
    (dest/'functions.json').write_text(json.dumps(dict(note='Profiling overhead; not formal timings',
          selected=selected,top_cumulative=rows[:65]),ensure_ascii=False,indent=2),encoding='utf-8')
    print('PROFILE DONE',arm,json.loads((dest/'result.json').read_text())['status'],flush=True)
