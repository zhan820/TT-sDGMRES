# -*- coding: utf-8 -*-
"""Isolate Algorithm 3.2 in Fig. 5.1. No formal job is run by this builder.

  python -B history_width.py --check     # small CPU assertion tests only
  python -B history_width.py --prepare   # offline, self-contained notebook
"""
import argparse
import base64
import hashlib
import inspect
import json
from pathlib import Path
import zlib

from ttstack_study import ARCH, BASE, bundle

OUT = BASE / 'history_width'
ARCH_SHA = '0b32f35e5aef537552c457ce20eedeff153c48facfca49582bc51e0430c53daf'
ARMS = ('F32', 'F64', 'F96', 'F128', 'History')


def make_payload(smoke=False):
    if hashlib.sha256(ARCH.read_bytes()).hexdigest() != ARCH_SHA:
        raise ValueError('Fig. 5.1 source archive changed; review before regenerating.')
    raw, _ = bundle(smoke=smoke, only_solver=True)
    obj = json.loads(zlib.decompress(base64.b64decode(raw)))
    files = obj['files']
    cfg = obj['config']
    cfg.update(arms=list(ARMS), block_rank=8)
    # Never change the corresponding source files of past experiments.
    def patch(path, before, after):
        if files[path].count(before) != 1:
            raise ValueError('Unexpected source: ' + path + ' / ' + before[:90])
        files[path] = files[path].replace(before, after)

    w = 'suite_worker.py'
    s = 'suite_solver.py'
    rr = 'experiments/rounding_comparison_20261016/random_round.py'
    patch(w, """            tensor(warm,dict(base,strategy='krp16'),build_projection)
            for R in (2,4,8,16):
                tensor(warm,dict(base,strategy='two16',block_rank=R),build_projection)""",
          """            for width in (32,64,96,128,0):
                tensor(warm,dict(base,strategy='two16',fixed_width=width),build_projection)""")
    patch(w, """            name='krp16' if variant=='KRP' else 'two16'
            job['block_rank']=1 if variant=='KRP' else int(variant[1:])""",
          """            name='two16'
            job['fixed_width']=0 if variant=='History' else int(variant[1:])""")
    # Use the same factory for basis calls, reconstruction and offline audits.
    # In particular, a fixed initial width of 128 still increments by 32.
    patch(s, "    factory = make_factory(arm['rounding'], core, common.KRPRounder)",
          """    original_factory = make_factory(arm['rounding'], core, common.KRPRounder)
    def factory(round_seed, rank_cap):
        result = original_factory(round_seed, rank_cap)
        result.fixed_width = cfg['fixed_width']
        result.stats.update(initial_block=result.fixed_width or result.initial_block,
                            history_enabled=(result.fixed_width==0))
        result.split_log = []
        return result""")
    patch(rr, 'prev = self.previous.get(shape)',
          'prev = None if self.fixed_width else self.previous.get(shape)')
    patch(rr, 'guess = self.initial_block', 'guess = self.fixed_width or self.initial_block')
    # Only Python integers are recorded here. Do not synchronize CUDA per split.
    patch(rr, '            width = min(widths[k], cap)', """            width = min(widths[k], cap)
            initial_width, start_blocks = width, self.stats['basis_expansions']""")
    patch(rr, '            ranks.append(rank)', """            ranks.append(rank)
            self.split_log.append((self.stats['calls'], k+1, initial_width, width, rank,
                                   retries, self.stats['basis_expansions']-start_blocks,
                                   cap, int(k+1 in forced), -1 if prev is None else prev[k]))""")
    patch(s, "                rounding=arm['rounding'], rank_cap=cap,",
          """                split_log={'basis':local.split_log,'solution':final.split_log},
                rounding=arm['rounding'], rank_cap=cap,""")
    if smoke:
        # A full-rank internal split at 41 exercises the first expansion and
        # the retrieval of the previous rank, unlike the small PDE smoke test.
        patch(w, '    for case in job.pop(\'cases\'):', """    from engine import common
    torch.manual_seed(20261215)
    sizes=[1,8,41,8,1]
    u=core.TTN([torch.randn(l,8,r) for l,r in zip(sizes,sizes[1:])])
    for width,want in [(0,[32,41]),(32,[32,32]),(64,[41,41])]:
        test=common.KRPRounder(core, 20261114, max_rank=64)
        test.fixed_width=width
        test.split_log=[]
        for _ in range(2):
            v=test.round(u,1.e-8)
            assert float(torch.linalg.vector_norm(_dense(v)-_dense(u))/torch.linalg.vector_norm(_dense(u)))<1.e-9
        assert [t[2] for t in test.split_log if t[1]==2]==want, test.split_log
    print('CPU 8^4 / rank 41: first and subsequent widths OK')
    for case in job.pop('cases'):""")
    for name, code in files.items():
        compile(code, name, 'exec')
    blob = json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode()
    return base64.b64encode(zlib.compress(blob, 9)).decode(), hashlib.sha256(blob).hexdigest()


def run_batch(payload, digest, repeat, gpu, smoke=False):
    import base64, gc, hashlib, json, os, subprocess, sys, tempfile, zlib
    from pathlib import Path
    raw = zlib.decompress(base64.b64decode(payload))
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Source checksum failed')
    obj = json.loads(raw)
    cfg = obj['config']
    if not 0 <= repeat < 10:
        raise ValueError('Expected repeat 0 through 9')
    if smoke:
        assert cfg['device']=='cpu' and cfg['N']==512 and gpu=='CPU'
    else:
        if cfg['device']!='cuda' or cfg['N']!=12**7 or gpu not in ('A100','L4','T4'):
            raise ValueError('Set the requested GPU first (A100, L4, T4)')
        name = subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=name',
                                        '--format=csv,noheader'], text=True).strip()
        if gpu not in name:
            raise RuntimeError('Requested '+gpu+', allocated '+name+'. Solver not started.')
        print('GPU', name, 'batch', repeat+1, flush=True)
    order = cfg['arms'] if repeat<5 else cfg['arms'][::-1]
    pos = repeat % len(order)
    cfg.update(repeat=repeat, seed=20261114+1000*(repeat+1),
               arms=order[pos:]+order[:pos])
    cfg['seeds']=[cfg['seed']]
    records = []
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OMP_NUM_THREADS='1', PYTHONIOENCODING='utf-8',
               PYTORCH_ALLOC_CONF='expandable_segments:True')
    with tempfile.TemporaryDirectory(prefix='history_width_') as td:
        root=Path(td)
        for key, txt in obj['files'].items():
            target=root/key
            if root.resolve() not in target.resolve().parents:
                raise ValueError(key)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(txt, encoding='utf-8')
        (root/'config.json').write_text(json.dumps(cfg), encoding='utf-8')
        with subprocess.Popen([sys.executable,'-B','-u','suite_worker.py'], cwd=td, env=env,
                              text=True, encoding='utf-8', errors='replace',
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            for line in proc.stdout:
                if not line.startswith('SUITE_RECORD '):
                    print(line.rstrip(), flush=True)
                    continue
                h, data=line.split()[-2:]
                b=zlib.decompress(base64.b64decode(data))
                if hashlib.sha256(b).hexdigest()!=h:
                    raise ValueError('Record checksum failed')
                record=json.loads(b)
                record.update(source_hash=digest, position=len(records)+1)
                records.append(record)
        if proc.returncode or [r['variant'] for r in records]!=cfg['arms']:
            raise RuntimeError('Batch incomplete. Review failures; do not pool partial batches.')
    validate_batch(records, smoke)
    gc.collect()
    return records


def validate_batch(rows, smoke=False):
    import math
    assert len(rows)==5 and {r['variant'] for r in rows}==set(ARMS)
    ref=rows[0]
    for r in rows:
        cfg=r['config']
        assert cfg['N']==(512 if smoke else 12**7) and cfg['restart'] is None
        assert cfg['rank_cap']==(20 if smoke else 200) and r['block_rank']==8
        assert cfg['maxit']==(5 if smoke else 300) and cfg['seconds']==1000
        assert cfg['period']==(3 if smoke else 10) and cfg['sample_seed']==20261214
        assert cfg['round_eps']==cfg['solution_eps']==cfg['tol']==1e-8
        assert cfg['fixed_width']==(0 if r['variant']=='History' else int(r['variant'][1:]))
        assert r['candidate_size']==16 and r['main_rows']==r['aux_rows']==480
        assert r['env']==ref['env'] and r['env']['dtype']=='torch.float64'
        assert r['map_hashes']==ref['map_hashes'] and r['seed']==ref['seed']
        assert r['repeat']==ref['repeat'] and r['seed']==20261114+1000*(r['repeat']+1)
        for key in ['operator_hash','rhs_hash']:
            assert r['problem'][key]==ref['problem'][key]
        a,b=r['stats']['candidate_indices'],ref['stats']['candidate_indices']
        m=min(len(a),len(b))
        assert a[:m]==b[:m]
        assert r['steps']==len(r['points'])-1 and r['online']>0
        assert r['status'] in ('converged','time_limit','iteration_limit','basis_breakdown',
                               'verification_mismatch','tolerance_missed')
        assert all(math.isfinite(r[k]) for k in ('residual','dense_check','sketch_residual','online'))
        if r['status']=='converged':
            assert max(r['residual'],r['dense_check'],r['sketch_residual'])<=cfg['tol']
        for role, label in [('basis','local_round_stats'),('solution','final_round_stats')]:
            st=r['stats'][label]
            events=r['split_log'][role]
            assert st['initial_block']==(cfg['fixed_width'] or 32)
            assert st['history_enabled']==(r['variant']=='History')
            assert st['increment']==32 and st['probe_columns']==16
            assert sum(t[6] for t in events)==st['basis_expansions']
            assert sum(t[5] for t in events)==st['failed_validation_tests']
            assert sum(t[8] for t in events)==st['forced_splits']
            assert sum(t[9]>=0 for t in events)==st['predicted_splits']
            prev={}
            for call,mu,w0,w,rank,retries,adds,cap,forced,hist in events:
                assert hist==(-1 if cfg['fixed_width'] else prev.get(mu,-1))
                guess=cfg['fixed_width'] or max(32,16*((hist+31)//16))
                assert w0==min(cap,guess) and w==min(cap,w0+32*adds) and 1<=rank<=w
                assert 0<=adds<=retries and forced in (0,1)
                prev[mu]=rank



def export_results(batches, directory, digest, smoke=False):
    import csv, json, statistics, zipfile
    from pathlib import Path
    med=statistics.median
    out=Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    assert len(batches)==(1 if smoke else 10)
    for i,batch in enumerate(batches):
        validate_batch(batch, smoke)
        assert all(r['source_hash']==digest and r['repeat']==i for r in batch)
    all_runs=[r for batch in batches for r in batch]
    assert len({json.dumps(r['env'],sort_keys=True) for r in all_runs})==1
    assert len({tuple(r['map_hashes']) for r in all_runs})==len(batches)
    if not smoke:
        for v in ARMS:
            assert sorted(r['position'] for r in all_runs if r['variant']==v)==sorted([1,2,3,4,5]*2)
    def csvfile(name, rows):
        with (out/name).open('w', newline='', encoding='utf-8-sig') as f:
            it=iter(rows)
            first=next(it)
            writer=csv.DictWriter(f, fieldnames=list(first))
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(it)
    def split_rows():
        fields='call mu first_cols last_cols rank retries expansions cap forced history'.split()
        for r in all_runs:
            for role,events in r['split_log'].items():
                for e in events:
                    yield dict(repeat=r['repeat'],strategy=r['variant'],role=role,**dict(zip(fields,e)))
    csvfile('splits.csv',split_rows())
    runs=[]
    for r in all_runs:
        basis=r['split_log']['basis']
        sol=r['split_log']['solution']
        events=basis+sol
        t60=next((p['seconds'] for p in r['trace'] if p['step']==60),None)
        early=[e for e in basis if e[0]<60]
        row=dict(repeat=r['repeat'],strategy=r['variant'],position=r['position'],
                 gpu=r['env']['gpu'],seed=r['seed'],status=r['status'],steps=r['steps'],
                 online_s=r['online'],time60_s=t60,
                 basis_exp_to60=sum(e[6] for e in early) if t60 is not None else None,
                 basis_cols_to60=sum(e[3] for e in early) if t60 is not None else None,
                 splits=len(events),expansions=sum(e[6] for e in events),
                 expansions_per_100=100*sum(e[6] for e in events)/len(events),
                 final_cols_per_split=sum(e[3] for e in events)/len(events),
                 sketch_residual=r['sketch_residual'],true_residual=r['dense_check'],
                 tt_residual=r['residual'],rel_error=r['rel_error'],peak_rank=r['peak_rank'],
                 peak_basis_MiB=r['peak_basis_bytes']/2**20,peak_alloc_MiB=r['peak_allocated_bytes']/2**20,
                 reconstruction_s=r['stats']['reconstruction_s'],check_s=r['check_s'],
                 extra_audit_s=r['audit_s'],verification_s=r['verification_seconds'])
        for role,ev,key in [('basis',basis,'local_round_stats'),('solution',sol,'final_round_stats')]:
            stats=r['stats'][key]
            for name in ['calls','basis_expansions','qr_calls','at_limit_splits','forced_splits']:
                col='expansions' if name=='basis_expansions' else name
                row[role+'_'+col]=stats[name]
            row[role+'_first_pass_pct']=100*sum(e[5]==0 and e[8]==0 for e in ev)/len(ev) if ev else None
            row[role+'_initial_cols']=sum(e[2] for e in ev)
            row[role+'_sampled_cols']=sum(e[3] for e in ev)
        runs.append(row)
    csvfile('runs.csv',runs)
    groups={v:[x for x in runs if x['strategy']==v] for v in ARMS}
    summary=[]
    for v,group in groups.items():
        ok=[x for x in group if x['status']=='converged']
        complete=[x for x in group if x['time60_s'] is not None]
        # Compare ratios on the very same paired seeds. Retain nonconvergence counts.
        pairs=[(x,h) for x,h in zip(group,groups['History'])
               if x['status']==h['status']=='converged']
        speed=[x['online_s']/h['online_s'] for x,h in pairs]
        entry=dict(strategy=v,successes=len(ok),runs=len(group),paired_successes=len(pairs),
                   median_fixed_over_history=med(speed) if speed else None,
                   history_faster_pairs=sum(t>1 for t in speed) if v!='History' else None,
                   reached60=len(complete))
        for col in ['time60_s','basis_exp_to60','basis_cols_to60']:
            entry['median_'+col]=med(x[col] for x in complete) if complete else None
        for col in ['online_s','steps','true_residual','rel_error','expansions','expansions_per_100',
                    'basis_first_pass_pct','solution_first_pass_pct','final_cols_per_split',
                    'basis_qr_calls','solution_qr_calls','peak_rank','peak_basis_MiB','peak_alloc_MiB']:
            nums=[x[col] for x in ok if x[col] is not None]
            entry['median_'+col]=med(nums) if nums else None
            if col=='online_s':
                q=statistics.quantiles(nums,n=4,method='inclusive') if len(nums)>1 else [None]*3
                entry['online_q25_s'],entry['online_q75_s']=q[0],q[2]
        entry['runs_with_forced_splits']=sum(x['basis_forced_splits']+x['solution_forced_splits']>0 for x in group)
        summary.append(entry)
        if not smoke:
            print(v, 'converged',len(ok),'/',len(group),'median s',entry['median_online_s'],
                  'expansions/100 splits',entry['median_expansions_per_100'],
                  'paired time / History',entry['median_fixed_over_history'])
    csvfile('summary.csv',summary)
    (out/'records.json').write_text(json.dumps(all_runs,ensure_ascii=False,allow_nan=False),encoding='utf8')
    dest=out/'history_width.zip'
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in ['records.json','runs.csv','summary.csv','splits.csv']:
            z.write(out/name,arcname=name)
    return dest


PROTOCOL = """# 算法 3.2 的对照实验

**问题**　给定同一精度要求，按历史 TT 秩确定初始采样列数，能否减少重复扩列，并缩短达到目标精度所需的时间？固定初值取大时也可能减少扩列，因此要同时比较取样量和耗时。

## 实验设置

沿用图 5.1 的七维 Neumann–Poisson 算例，规模 12⁷ = 35,831,808，指标 a = 1。右端为中心高斯向量的张量积，零初值，双精度，不重启。主、辅助草图均为 480 行的正交 TTStack，块秩 8。从至多 16 个候选基向量中选至多 4 个方向。构基和解重构的相对截断容差均为 10⁻⁸，TT 秩上限均为 200。

| 策略 | 截断前各分割的初始列数建议值 |
|---|---|
| F32、F64、F96、F128 | 每次分别从 32、64、96、128 列开始，不读取历史 |
| History | 首次取 32 列。以后在上次该分割保留的秩上加 16，向上取整为 16 的倍数，且至少为 32 |

所有组都按输入秩、展开维数、当前左秩和秩上限限制初始列数。检验未通过时每次最多追加 32 列，选秩与检验各用 16 列。保持同一套 QR、随机数生成、截断检验、重试和达到秩上限时的处理。初始列数与最终 TT 秩各自记录。F32 是主要消融对照，其余三档用于检查直接增大初始列数能否达到相同效果。

## 配对和计时

共 10 轮，每轮 5 组。轮号 i 从 0 开始，种子为 20261114 + 1000(i+1)。主、辅助草图分别再加 31+i、59+i，解重构截断再加 1000003。候选方向种子固定为 20261214。每轮共用算子、右端、主辅草图、候选索引前缀及截断随机数初始种子。各策略重新建立构基和解重构的独立历史。初始列数会改变随机数消耗、范数估计和后续迭代轨迹，不假设逐列样本相同。前五轮循环轮换次序，后五轮反向轮换。每种策略在每个位置恰好出现两次。

每 10 步、草图残差达标或终止时重构检验。草图相对变换残差及真实相对变换残差 ‖A(b−Axₖ)‖₂/‖Ab‖₂ 同时不超过 10⁻⁸ 才判为收敛。最多 300 步或净求解时间 1000 秒。沿用图 5.1 的 online 计时，计入草图构造、构基、求解、必要的重构及残差检验。预热不计时，逐步补录和独立全向量终值核验单独计时。以独立核验的残差为终值，同时记录相对解误差。程序分别记录达到秩上限、检验失败后按上限强制保留的次数。

## 报告方法

1. 先看每种策略的收敛次数、终值残差、相对解误差与强制截断。未收敛的运行保留状态，不把截止时间算作达标耗时。
2. 固定工作量。比较达到第 60 步的组数和该步净时间。对生成第 2 至 60 个基向量的前 59 次构基截断，比较累计扩列次数与累计采样列数。列数按分割求和，仅含用于生成采样基的列，不含选秩、检验及重复 QR。
3. 端到端。对达标组报告耗时中位数与四分位数。每档固定宽度分别与同一轮的 History 计算时间比 T固定 / T历史，取配对中位数并列出有效对数和历史方法胜出轮数。比值大于 1 表示历史策略更快。同时列出四个固定组，避免只展示最慢一档。可将全部达标的固定组中耗时中位数最小者作为补充参照，标明为事后选取。
4. 机制。构基与解重构分开统计首次检验通过率、实际扩列次数、QR 次数及采样列数。首检通过要求第一次检验即满足阈值。未增加列数的重新检验不计作扩列。每 100 个分割的扩列次数允许大于 100。检查峰值 TT 秩、基存储和求解期峰值显存。只有精度及成功率相当且耗时降低时，才报告提速。若只减少了扩列，就仅报告这一项。

建议将结果排成一图一表。左图横轴为基向量编号，纵轴为构基时的累计扩列次数。右图用配对点展示各固定组与 History 的达标时间比，参考线取 1。表中报告达标次数、净时间、终值误差、采样列数、QR 次数和峰值存储。

## 运行与归档

在指定的同一型号 GPU 上运行 history_width.ipynb。先填写 GPU 型号，再运行初始化和各轮单元。程序核对实际卡型，卡型不符时停止。每轮将原始结果保存到当前工作目录的 history_results 文件夹，可在同一运行时跳过已完成的轮次。最后一个单元校验全部 50 组并打包 history_width.zip。保存压缩包后再释放运行时。所有计算代码已嵌入笔记本，不依赖本地磁盘。

- records.json 保留原始曲线、设备信息、终值核验、随机种子与各次截断记录。
- runs.csv 汇总每次运行，summary.csv 给出各策略的统计结果，splits.csv 保留逐分割的初始列数、扩列后列数、实际秩、重试和强制接受标志。
- 本地 pilot.pdf 和 pilot.csv 取自已有 TTStack 块秩实验 ttstack_study/solver.json 的五轮 R8，不计入本次 50 组比较。图 (a) 是前 80 个基向量的最大 TT 秩在五轮中的中位数和范围。图 (b) 对每轮所有已截断的基向量，按分割 μ = 2, 3, 4, 5 统计相邻秩差绝对值。1,812 次比较中有 1,645 次差值不超过 5。这些观测用于选档，同一轮内的观测有相关性。
"""


def prepare():
    blob,digest=make_payload()
    OUT.mkdir(parents=True, exist_ok=True)
    path=OUT/'history_width.ipynb'
    if path.exists() and any(c.get('outputs') for c in json.loads(path.read_bytes())['cells']):
        raise FileExistsError('Do not overwrite a notebook with outputs.')
    cells=[]
    def add(name,src,md=False):
        c=dict(cell_type='markdown' if md else 'code',metadata={'id':name},source=src.splitlines(True))
        if not md:
            compile(src,name,'exec')
            c.update(outputs=[],execution_count=None)
        cells.append(c)
    add('protocol',PROTOCOL,True)
    add('device',"""# 先指定本次正式运行的 GPU 型号。此处不会申请或切换运行时。
GPU = ''  # A100、L4 或 T4
""")
    setup="import json\nfrom pathlib import Path\n"+'ARMS = '+repr(ARMS)+'\n'
    setup+='\n\n'.join(inspect.getsource(f) for f in (validate_batch,run_batch,export_results))
    setup+="\nPAYLOAD=(\n"+''.join(repr(blob[j:j+108])+'\n' for j in range(0,len(blob),108))+")\n"
    setup+=f"DIGEST = {digest!r}\n"
    setup+="""
OUT = Path('history_results')
OUT.mkdir(exist_ok=True)
def get_batch(i, allow_run=False):
    path=OUT / f'batch_{i+1:02d}.json'
    if path.exists():
        rows=json.loads(path.read_bytes())
        validate_batch(rows)
        if not GPU or any(r['repeat']!=i or GPU not in r['env']['gpu'] or r['source_hash']!=DIGEST for r in rows):
            raise ValueError('现有结果的轮次、设备或实验代码不同，请核对。')
    elif allow_run:
        rows=run_batch(PAYLOAD,DIGEST,i,GPU)
        path.write_text(json.dumps(rows,allow_nan=False), encoding='utf8')
    else:
        raise FileNotFoundError(path)
    return rows
print('初始化完成', DIGEST)
"""
    add('setup',setup)
    for i in range(10):
        add(f'batch-{i+1}', f"# 第 {i+1} 轮\nbatch = get_batch({i}, allow_run=True)\n"
            "for r in batch: print(r['variant'],r['status'],r['online'],r['dense_check'])\n")
    add('export',"""dest=export_results([get_batch(i) for i in range(10)],OUT,DIGEST)
print(dest.resolve())
try:
    from google.colab import files
except ImportError:
    pass
else:
    files.download(str(dest))
""")
    nb=dict(nbformat=4, nbformat_minor=0, cells=cells,
            metadata=dict(kernelspec=dict(name='python3',display_name='Python 3')))
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')
    (OUT/'README.md').write_text(PROTOCOL, encoding='utf8')
    print(path,digest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check',action='store_true')
    group.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.check:
        import tempfile
        payload,sha=make_payload(smoke=True)
        result=run_batch(payload,sha,0,'CPU',smoke=True)
        with tempfile.TemporaryDirectory() as td:
            export_results([result],td,sha,smoke=True)
        print('Tiny CPU checks only: OK')
    else:
        prepare()
