"""实验四、五的独立补测。请在项目根目录执行，每条命令启动独立 Python 进程。

    python -B experiments/supplement_45.py --plan
    python -B experiments/supplement_45.py --run --experiment 4 --gpu A100
    python -B experiments/supplement_45.py --run --experiment 5 --gpu A100

默认只打印计划，不导入 PyTorch、不创建目录。正式运行前请在已选择的
Colab 运行时中保留 experiments 下的两套原始源码及 experiment_plan.json，
安装 PyTorch 和 NumPy。按实际获批的卡型指定 A100、L4 或 T4。设备不符
时退出，不自动换卡。两个实验分开执行，以免导入同名的求解器模块。

每次只运行一个实验。结果放在 experiments/supplement_45_results 下的
experiment4_A100 或对应实验与卡型目录。该目录必须尚不存在。manifest.json
保存配置、源码摘要和实测环境，records 下每个文件对应一次测量。实验四
另存固定空间信息，实验五保留逐步误差分解和解的 TT 核。异常时保存已完成
记录，不写回原批次。两项补测均为数值诊断，耗时不参与性能对比。
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import re
import sys

ROOT = Path(__file__).resolve().parent
SOURCES = {4: ROOT / 'sketch_parameters_applications', 5: ROOT / 'ablation_gap'}
SHARED = ('tt_ops.py', 'neumann_problem.py', 'solver.py', 'problems.py')
MODULES = {4: SHARED + ('experiment4.py', 'sketches.py'),
           5: SHARED + ('run_experiment.py', 'gap_diagnostics.py')}
WIDTHS = (256, 512, 1024)
LEVELS = (1e-4, 1e-3, 1e-2)
TIGHT = 1e-12


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, data):
    payload = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(payload + '\n')


def plan(number):
    """Reuse one frozen template per original case, changing only the scan variables."""
    folder = SOURCES[number]
    source = folder / 'experiment_plan.json'
    original = json.loads(source.read_text(encoding='utf-8'))
    hashes = {name: digest(folder / name) for name in MODULES[number]}
    if any(original['source_sha256'][name] != sha for name, sha in hashes.items()):
        raise ValueError(f'Experiment {number} sources differ from the frozen plan.')
    if number == 4:
        anchors = [c for c in original['cases']['4']
                   if c['order'] in (7, 9) and c['sketch_rows'] == 128]
        cases = [dict(c, sketch_rows=s) for d in (7, 9) for s in WIDTHS
                 for c in anchors if c['order'] == d]
        design = dict(orders=[7, 9], n=3, correction_dimension=12, problem_seed=1729,
                      sketch_rows=WIDTHS, TTStack_rank=8, sketches=['kr', 'ttstack'],
                      embedding_threshold=.5, seeds=list(range(20)))
        expected = {(d, s, kind, seed) for d in (7, 9) for s in WIDTHS
                    for kind in ('kr', 'ttstack') for seed in range(20)}
        measured = {(c['order'], c['sketch_rows'], c['sketch_kind'], c['seed']) for c in cases}
        valid = all(c['n'] == 3 and c['sketch_rows'] < c['N'] == 3**c['order']
                    and c['sketch_rank'] == (8 if c['sketch_kind'] == 'ttstack' else 1)
                    for c in cases)
    else:
        anchors = [c for c in original['cases'] if c['experiment'] == 'gap'
                   and c['config']['eps_basis'] == c['config']['eps_solution'] == 1e-10]
        pairs = [('control', TIGHT, TIGHT)]
        pairs += [('basis', v, TIGHT) for v in LEVELS]
        pairs += [('solution', TIGHT, v) for v in LEVELS]
        cases = [dict(c, supplement_scan=scan,
                      config=dict(c['config'], eps_basis=basis, eps_solution=solution))
                 for c in anchors for scan, basis, solution in pairs]
        ids = ['N8d3a1', 'J6d3a2', 'J6d3a3']
        methods = ['tt_dgmres', 'tt_sdgmres']
        design = dict(case_ids=ids, methods=methods, m=16, max_cycles=1, seed=0,
                      tolerance_pairs=[dict(scan=k, eps_basis=b, eps_solution=x)
                                       for k, b, x in pairs])
        expected = {(case, method, b, x) for case in ids for method in methods for _, b, x in pairs}
        measured = {(c['case_id'], c['method'], c['config']['eps_basis'], c['config']['eps_solution'])
                    for c in cases}
        valid = all(c['config']['m'] == 16 and c['config']['max_cycles'] == 1
                    and c['config']['seed'] == c['seed'] == 0 for c in cases)
    if not valid or len(cases) != len(expected) or measured != expected:
        raise ValueError(f'Unexpected or duplicate configurations in experiment {number}.')
    return dict(experiment=number, planned_runs=len(cases), design=design, cases=cases,
                source_sha256=hashes, original_plan_sha256=digest(source),
                supplement_sha256=digest(Path(__file__)), performance_timing_eligible=False)


def environment(gpu):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for a formal supplement.')
    name = torch.cuda.get_device_name(0)
    if not re.search(rf'\b{gpu}\b', name, flags=re.IGNORECASE):
        raise RuntimeError(f'Requested {gpu}, received {name}. No experiment started.')
    torch.cuda.set_device(0)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(requested_gpu=gpu, actual_gpu=name, device='cuda:0',
                gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                python=platform.python_version(), torch=str(torch.__version__),
                cuda=torch.version.cuda, dtype='float64', threads=2, tf32=False)


def sketch_runs(batch, folder):
    from experiment4 import fixed_residual_space, measure
    (folder / 'spaces').mkdir()
    space = None
    order = None
    for case in batch['cases']:
        if order != case['order']:
            order = case['order']
            space = fixed_residual_space(order, device='cuda', n=case['n'],
                                         m=batch['design']['correction_dimension'])
            write_new(folder / 'spaces' / (case['case_id'] + '.json'), space['metadata'])
        values = measure(space, case['sketch_kind'], case['sketch_rows'],
                         case['sketch_rank'], case['seed'], 'cuda')
        if values['embedding_threshold'] != batch['design']['embedding_threshold']:
            raise ValueError('The embedding criterion changed.')
        key = f"e4_d{order}_s{case['sketch_rows']}_{case['sketch_kind']}_{case['seed']:02d}"
        row = dict(case, **values, run_key=key, actual_gpu=batch['environment']['actual_gpu'],
                   space_rank=space['metadata']['space_rank'],
                   actual_correction_dimension=space['metadata']['actual_correction_dimension'],
                   space_independent_of_test_sketch=True,
                   unsketched_ls_relative_residual=space['reference_optimum'])
        write_new(folder / 'records' / (key + '.json'), row)
        yield row


def gap_runs(batch, folder):
    from run_experiment import run_one
    (folder / 'solutions').mkdir()
    for case in batch['cases']:
        row = run_one(dict(case, actual_gpu=batch['environment']['actual_gpu']), 'cuda', folder)
        if not row.get('gap_history'):
            raise RuntimeError(f"No diagnostic history for {row['run_key']}.")
        yield row


def run(batch, gpu):
    number = batch['experiment']
    if any(Path(name).stem in sys.modules for name in MODULES[number]):
        raise RuntimeError('Use a separate Python process for each experiment.')
    folder = ROOT / 'supplement_45_results' / f'experiment{number}_{gpu}'
    if folder.exists():
        raise FileExistsError(f'Existing supplement will not be overwritten: {folder}')
    batch['environment'] = environment(gpu)
    print(json.dumps(batch['environment']), flush=True)
    sys.path.insert(0, str(SOURCES[number]))
    sys.dont_write_bytecode = True
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'records').mkdir()
    write_new(folder / 'manifest.json', batch)
    counts = Counter()
    try:
        iterator = sketch_runs if number == 4 else gap_runs
        for index, row in enumerate(iterator(batch, folder), 1):
            counts[row['status']] += 1
            print(f"{index}/{batch['planned_runs']} {row['run_key']} {row['status']}", flush=True)
    except Exception as exc:
        write_new(folder / 'failure.json', dict(completed=sum(counts.values()),
                                                error_type=type(exc).__name__, error=str(exc)))
        raise
    write_new(folder / 'summary.json', dict(planned=batch['planned_runs'], recorded=sum(counts.values()),
                                            status_counts=counts, environment=batch['environment']))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--experiment', type=int, choices=(4, 5))
    parser.add_argument('--gpu', choices=('A100', 'L4', 'T4'))
    args = parser.parse_args()
    if args.run:
        if not args.experiment or not args.gpu:
            parser.error('--run requires both --experiment and --gpu.')
        run(plan(args.experiment), args.gpu)
    else:
        for n in ([args.experiment] if args.experiment else [4, 5]):
            batch = plan(n)
            print(json.dumps(dict(experiment=n, formal_started=False, planned_runs=batch['planned_runs'],
                                  design=batch['design']), indent=2))


if __name__ == '__main__':
    main()
