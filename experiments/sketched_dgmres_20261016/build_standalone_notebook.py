"""Build the readable, self-contained notebook from verified local sources.

This build helper is not required to run the generated notebook.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import textwrap

import nbformat

from notebook_baseline_extract import extract_baseline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')
TARGET = HERE / 'TT_DGMRES_standalone.ipynb'
CELLS = []


def markdown(source):
    CELLS.append(nbformat.v4.new_markdown_cell(textwrap.dedent(source).strip()))


def code(source):
    CELLS.append(nbformat.v4.new_code_cell(textwrap.dedent(source).strip() + '\n'))


def source_piece(source, node):
    start = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
    return '\n'.join(source.splitlines()[start - 1:node.end_lineno])


def selected(source, names):
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
             or getattr(node, 'name', None) in names]
    return '\n\n'.join(source_piece(source, node) for node in nodes) + '\n'


def no_path_bootstrap(source):
    tree = ast.parse(source)
    kept = []
    for node in tree.body:
        targets = [t.id for t in getattr(node, 'targets', []) if isinstance(t, ast.Name)]
        if set(targets) & {'ROOT', 'BACKEND', 'DEFAULT_BACKEND'}:
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            if ast.unparse(node.value.func) == 'sys.path.insert':
                continue
        if isinstance(node, ast.If) and 'BACKEND.is_dir' in ast.unparse(node.test):
            continue
        if isinstance(node, ast.If) and '__name__' in ast.unparse(node.test):
            continue
        if isinstance(node, ast.FunctionDef) and node.name == 'main':
            continue
        kept.append(source_piece(source, node))
    return '\n\n'.join(kept) + '\n'


def module_cells(name, source, title, purpose):
    """Split only between top-level statements: function bodies stay intact."""
    markdown(f'### {title}\n\n{purpose}')
    tree = ast.parse(source)
    groups, current, count = [], [], 0
    for node in tree.body:
        piece = source_piece(source, node)
        size = len(piece.splitlines())
        if current and count + size > 155:
            groups.append(current)
            current, count = [], 0
        current.append((node, piece))
        count += size
    if current:
        groups.append(current)
    for i, group in enumerate(groups):
        symbols = [getattr(node, 'name', None) for node, _ in group]
        symbols = [s for s in symbols if s]
        description = '、'.join(symbols) if symbols else '导入依赖并设置模块常量'
        body = '\n\n'.join(piece for _, piece in group)
        prefix = f'%%tt_module {name} ' + ('reset' if i == 0 else 'append')
        CELLS.append(nbformat.v4.new_code_cell(
            prefix + '\n# 本单元格用途：' + purpose + '\n'
            + f'# 第 {i + 1}/{len(groups)} 部分：{description}。\n'
            + '# 这里只定义函数/类，不运行正式实验；源码保存在本 Notebook 中。\n'
            + body + '\n'))


PARAMETERS = r'''
# 本单元格用途：集中设置所有实验参数；通常只需要修改这里。
# 改参数后，从本单元格向下重新运行；更换算法代码后建议先重启内核。
from pathlib import Path

RUN_MODE = 'smoke'             # 'smoke' 极小验证；'full' 正式实验；'off' 仅加载代码。
RUN_SELF_TESTS = True          # 是否运行六项独立数学正确性测试。
OUTPUT_ROOT = Path.cwd() / 'tt_dgmres_notebook_results'  # 输出位置，不覆盖旧结果。

PARAMS = {
    'threads': 4,              # 两种算法统一使用的 CPU 线程数。
    'target_eta': 1e-7,        # 真实变换后误差指标 eta_1 的达标阈值。
    'problem': {
        'n_mode': 12,          # 每个方向的网格数 n。
        'd': 6,               # 维数 d；总未知数 n**d，默认 12**6。
        'seed': 20260906,     # 固定右端项/参考解的随机种子。
        'max_mode': None,     # None 表示 n_mode-1；参考解的最大余弦模态。
        'cp_rank': 3,         # 构造参考解时叠加的 CP 项数。
        'null_ratio': 0.1,    # 右端项中零空间分量的相对强度；非零表示不相容。
    },
    'original': {
        'repeat_ids': [17],   # 原版重复计时的编号；不改变问题随机种子。
        'delta': 1e-5,        # 原版 TT 截断容差。
        'restart': 25,        # 重启长度。
        'max_corrections': 300, # 校正步数上限。
        'tt_combine_strategy': 'budgeted', # 保持已有优化的固定基线。
        'combine_budget_fraction': 0.1,    # 组合时中间截断的预算比例。
        'orth_round_every': 2,             # 每组正交投影后统一压缩的间隔。
        'tt_fast_kernels': True,           # 启用原来已经采用的快速 TT 核运算。
    },
    'sketched': {
        'seeds': [17, 29, 43], # 草图随机种子；分别运行，保留每次结果。
        'index': 1,            # 本 Neumann 系统的 Drazin 指数固定为 1。
        'maxit': 300,          # 草图版最多迭代步数。
        'sketch_rows': 600,    # 残差草图行数；必须至少为 maxit+1。
        'local_window': 1,     # 不完全正交窗口；0 表示完整 MGS 对照。
        'round_eps': 3e-8,     # TT-round 截断阈值。
        'projected_tol': 3e-6, # 触发真实残差检查的草图残差阈值，不是停止目标。
        'stta_rank': 50,       # STTA 目标内部秩；沿用原实现，不自动缩小边界秩。
        'oversampling': 20,    # STTA 过采样数。
        'max_seconds': 600.0,  # 草图版的安全时间预算；它不限制原版的计时。
        'check_every': 0,      # >0 时每隔指定步数额外检查真实残差。
    },
}

# 小验证的覆盖参数也集中在这里；不会修改上面的正式参数。
SMOKE_OVERRIDES = {
    'problem': {'n_mode': 3, 'd': 2, 'max_mode': None},
    'original': {'repeat_ids': [17], 'max_corrections': 20},
    'sketched': {'seeds': [17], 'maxit': 15, 'sketch_rows': 30,
                 'stta_rank': 5, 'max_seconds': 20.0},
}

# 独立验收会展开 N 维向量，但不会构造 N×N 矩阵；此上限防止误改成超大规模。
DENSE_VERIFY_MAX_N = 5_000_000
VERIFY_THREADS = 1           # 验收在求解计时结束后执行。

# 以下固定实现常数保留在源码中，不作为本次实验调参项：
# STTA 种子偏移 100000；投影达标后真残差检查最小间隔 5；
# 数值 breakdown 阈值 100*机器精度；每 20 步输出一次进度。
'''

BOOTSTRAP = r'''
# 本单元格用途：配置运行环境，并定义“内存模块”单元格。
# 后面的 %%tt_module 直接执行紧随其后的可见源码，不读取/解压外部脚本。
import os
import sys
import types
import hashlib
import __future__
from IPython.core.magic import register_cell_magic

if sys.platform == 'win32':
    os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')

NOTEBOOK_MODULE_SOURCES = {}

@register_cell_magic
def tt_module(line, cell):
    name, operation = line.split()
    if operation == 'reset':
        module = types.ModuleType(name)
        module.__file__ = '<single-notebook:' + name + '>'
        sys.modules[name] = module
        NOTEBOOK_MODULE_SOURCES[name] = []
    elif operation == 'append' and name in NOTEBOOK_MODULE_SOURCES:
        module = sys.modules[name]
    else:
        raise RuntimeError('请从头按顺序运行 Notebook，模块尚未初始化：' + name)
    # 每个模块有独立全局变量，避免不同源码中的同名函数互相覆盖。
    compiled = compile(cell, module.__file__, 'exec',
                       flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(compiled, module.__dict__)
    NOTEBOOK_MODULE_SOURCES[name].append(cell)

print('已准备独立内存模块；只依赖 Python、NumPy、SciPy、PyTorch、threadpoolctl 和 Jupyter。')
'''

CHECKS = r'''
# 本单元格用途：导入刚才在 Notebook 内定义的模块，检查参数与运行环境。
import copy
import csv
import json
import math
import platform
import random
import statistics
import tempfile
import time
import numpy as np
import scipy
import scipy.sparse
import torch
from threadpoolctl import threadpool_limits
import tt_core as core
import notebook_baseline as baseline
import solver
import notebook_tests

def active_parameters():
    if RUN_MODE not in ('smoke', 'full', 'off'):
        raise ValueError("RUN_MODE 只能是 'smoke'、'full' 或 'off'。")
    cfg = copy.deepcopy(PARAMS)
    if RUN_MODE == 'smoke':
        for section, updates in SMOKE_OVERRIDES.items():
            cfg[section].update(updates)
    if cfg['problem']['max_mode'] is None:
        cfg['problem']['max_mode'] = cfg['problem']['n_mode'] - 1
    if cfg['problem']['n_mode'] < 2 or cfg['problem']['d'] < 2:
        raise ValueError('此比较要求 n>=2 且 d>=2。')
    if cfg['threads'] < 1 or cfg['target_eta'] <= 0:
        raise ValueError('线程数和真实误差目标必须为正。')
    if cfg['sketched']['index'] != 1:
        raise ValueError('本算例为指数1的 Neumann 系统，不应在此修改 Drazin 指数。')
    for key in ('repeat_ids',):
        ids = cfg['original'][key]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError('原版重复编号不能为空或重复。')
    seeds = cfg['sketched']['seeds']
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('草图种子不能为空或重复。')
    make_sketch_config(cfg, seeds[0]).validate()
    return cfg

def make_sketch_config(cfg, seed):
    values = {k: v for k, v in cfg['sketched'].items() if k != 'seeds'}
    return solver.Config(**values, target_eta=cfg['target_eta'], seed=seed)

core.configure_tt(device='cpu', dtype=torch.float64)
cfg_preview = active_parameters()
torch.set_num_threads(cfg_preview['threads'])
print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__)
print('设备: CPU | 精度: float64 | 线程数:', cfg_preview['threads'])
print('运行模式:', RUN_MODE, '| 本次未知数:',
      cfg_preview['problem']['n_mode'] ** cfg_preview['problem']['d'])
'''

SELF_TESTS = r'''
# 本单元格用途：运行六项微型数学测试，不用它们的耗时声称加速。
# 覆盖不相容 Neumann、指数2非对称 Drazin、正确 Krylov 空间和未截断像的草图。
SELF_TEST_RESULTS = None
if RUN_SELF_TESTS:
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            checks = []
            for window in (0, 1):
                checks.append(notebook_tests.neumann_incompatible_test(window))
                checks.append(notebook_tests.index_two_drazin_test(window))
            checks.append(notebook_tests.fixed_budget_oracle_test())
            checks.append(notebook_tests.no_round_before_image_sketch_test())
            SELF_TEST_RESULTS = {'passed': len(checks), 'tests': checks}
        print('数学正确性测试通过：', len(checks), '/ 6')
    finally:
        torch.set_num_threads(PARAMS['threads'])
else:
    print('根据参数设置，跳过数学测试。')
'''

EXPERIMENT_HELPERS = r'''
# 本单元格用途：定义运行一组对比实验和保存原始结果的函数；本单元格不开始计时实验。
# 直接调用上方内嵌算法，不调用本地 .py 文件，也不依赖以前的结果。
def save_json(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)

def original_result(problem, cfg, repeat_id):
    settings = {k: v for k, v in cfg['original'].items() if k != 'repeat_ids'}
    result = baseline.figure4_solve(
        problem, method='tt_dgmres', epsilon=cfg['target_eta'],
        stop_on_tolerance=True, out=None, verbose=True, **settings)
    x, raw = result['final'], result['summary']
    start = time.perf_counter()
    action = lambda z: core.ttn_apply_A(z, problem, round_eps=None)
    residual = core.ttn_axpy(problem['b'], action(x), -1, eps=None)
    nz, nx = core.ttn_norm(action(residual)), core.ttn_norm(x)
    eta = nz / (nx + problem['Ab_norm'])
    forward = core.ttn_norm(core.ttn_axpy(x, problem['xstar'], -1, eps=None)) / core.ttn_norm(problem['xstar'])
    leakage = abs(core.ttn_inner(problem['q0'], x)) / max(nx, 1e-300)
    verification_seconds = time.perf_counter() - start
    ordinary = core.ttn_norm(residual) / problem['b_norm']
    summary = dict(
        method='original_TT_DGMRES', seed=repeat_id, status=raw['status'],
        iterations=raw['completed_corrections'], eta=eta,
        target_met=bool(np.isfinite(eta) and eta <= cfg['target_eta']),
        target_eta=cfg['target_eta'], forward_error=forward,
        transformed_relative_residual=nz / problem['Ab_norm'],
        ordinary_relative_residual=ordinary, relative_target_space_leakage=leakage,
        total_seconds=raw['wall_seconds_including_diagnostics'] + verification_seconds,
        independent_final_verification_seconds=verification_seconds,
        original_summary=raw, solution_ranks=list(x.ranks),
        peak_basis_bytes=raw.get('peak_basis_representation_bytes'),
        peak_basis_rank=max((row['last_basis_max_rank'] for row in result['history']
                             if 'last_basis_max_rank' in row), default=None))
    return {'solution': x, 'summary': summary, 'history': result['history']}

def save_case(folder, name, result, problem):
    result['summary']['problem'] = problem['metadata']
    save_json(folder / (name + '.json'),
              {'summary': result['summary'], 'history': result['history']})
    torch.save([c.detach().clone() for c in result['solution'].cores],
               folder / (name + '_solution.pt'))
    rows = result['history']
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (folder / (name + '_history.csv')).open('x', newline='', encoding='utf8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

def run_comparison_notebook(cfg):
    # 输出目录每次唯一；已有数据永远不覆盖。
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=RUN_MODE + '_', dir=OUTPUT_ROOT))
    save_json(folder / 'parameters.json', cfg)
    if SELF_TEST_RESULTS is not None:
        save_json(folder / 'self_tests.json', SELF_TEST_RESULTS)
    hashes = {name: hashlib.sha256('\n'.join(parts).encode('utf8')).hexdigest()
              for name, parts in NOTEBOOK_MODULE_SOURCES.items()}
    save_json(folder / 'environment.json',
              {'python': sys.version, 'platform': platform.platform(),
               'numpy': np.__version__, 'scipy': scipy.__version__, 'torch': torch.__version__,
               'threads': cfg['threads'], 'device': 'cpu', 'dtype': 'float64',
               'embedded_source_sha256': hashes})
    print('本次结果目录：', folder, flush=True)
    rows = []
    torch.set_num_threads(cfg['threads'])
    with threadpool_limits(limits=cfg['threads']):
        # 问题构造、基本内核预热不计入任一求解时间；两者使用同一个不相容右端项。
        problem = baseline.make_problem_nd(**cfg['problem'])
        action = lambda z: core.ttn_apply_A(z, problem, round_eps=None)
        project = lambda z: core.ttn_zero_mean_projection(z, problem['q0'])[0]
        torch.save({key: [c.detach().clone() for c in problem[key].cores]
                    for key in ('b', 'xstar', 'q0')}, folder / 'problem_tensors.pt')
        save_json(folder / 'problem_metadata.json', problem['metadata'])
        for _ in range(2):
            core.ttn_norm(core.ttn_round(action(problem['b']), 1e-8))
        cases = [('original', i) for i in cfg['original']['repeat_ids']]
        sketch_seeds = list(cfg['sketched']['seeds'])
        random.Random(20261016).shuffle(sketch_seeds)
        cases += [('sketched', seed) for seed in sketch_seeds]
        for method, seed in cases:
            name = method + '__seed' + str(seed)
            print('\nSTART', name, flush=True)
            if method == 'original':
                result = original_result(problem, cfg, seed)
            else:
                result = solver.solve(core, action, problem['b'], make_sketch_config(cfg, seed),
                                      project=project, reference=problem['xstar'])
            result['summary']['seed'] = seed
            save_case(folder, name, result, problem)
            rows.append({'name': name, **result['summary']})
            print('结束：', name, '| 秒:', round(result['summary']['total_seconds'], 4),
                  '| eta:', result['summary']['eta'], '| 达标:', result['summary']['target_met'],
                  '| 解秩:', result['summary']['solution_ranks'], flush=True)
            del result
    return folder, problem, rows
'''

VERIFY = r'''
# 本单元格用途：定义求解结束后的独立验收，不使用 TT 算子或 TT 范数计算残差。
# 只展开解和右端向量，用一维稀疏 Neumann 差分逐方向作用；不建立 N×N 矩阵。
def independent_verify(folder, problem, rows, cfg):
    n, d = cfg['problem']['n_mode'], cfg['problem']['d']
    if n ** d > DENSE_VERIFY_MAX_N:
        report = {'performed': False, 'all_target_met': False,
                  'reason': '超过参数单元格设置的独立稠密向量验收上限。', 'checks': []}
        save_json(folder / 'independent_verification.json', report)
        return report
    checks = []
    torch.set_num_threads(VERIFY_THREADS)
    try:
        with threadpool_limits(limits=VERIFY_THREADS):
            diagonal = np.full(n, 2.0)
            diagonal[[0, -1]] = 1.0
            laplacian = scipy.sparse.diags((-np.ones(n-1), diagonal, -np.ones(n-1)),
                                          offsets=(-1, 0, 1), format='csr')
            laplacian /= d * 2.0 * (1.0 + math.cos(math.pi/n))
            def apply_dense(tensor):
                answer = np.zeros(tensor.shape, dtype=np.float64)
                for axis in range(d):
                    leading = np.moveaxis(tensor, axis, 0)
                    product = laplacian @ leading.reshape(n, -1)
                    answer += np.moveaxis(product.reshape(leading.shape), 0, axis)
                return answer
            rhs = problem['b'].dense().detach().cpu().numpy()
            reference = problem['xstar'].dense().detach().cpu().numpy()
            rhs_norm = np.linalg.norm(rhs.reshape(-1))
            ab_norm = np.linalg.norm(apply_dense(rhs).reshape(-1))
            reference_norm = np.linalg.norm(reference.reshape(-1))
            for row in rows:
                cores = torch.load(folder / (row['name'] + '_solution.pt'),
                                   map_location='cpu', weights_only=True)
                x = core.TTN(cores).dense().detach().cpu().numpy()
                residual = rhs - apply_dense(x)
                transformed_norm = np.linalg.norm(apply_dense(residual).reshape(-1))
                nx = np.linalg.norm(x.reshape(-1))
                independent = dict(
                    eta=float(transformed_norm / (nx + ab_norm)),
                    transformed_relative_residual=float(transformed_norm / ab_norm),
                    ordinary_relative_residual=float(np.linalg.norm(residual.reshape(-1))/rhs_norm),
                    forward_error=float(np.linalg.norm((x-reference).reshape(-1))/reference_norm),
                    relative_target_space_leakage=abs(float(np.sum(x))) / (math.sqrt(x.size)*max(nx, 1e-300)))
                consistent = {}
                for field, actual in independent.items():
                    reported = float(row[field])
                    tolerance = (1e-11 if field == 'relative_target_space_leakage'
                                 else 1e-12 + 1e-6 * max(abs(actual), abs(reported)))
                    consistent[field] = bool(math.isfinite(actual) and abs(actual-reported) <= tolerance)
                target_met = bool(independent['eta'] <= cfg['target_eta'])
                checks.append({'name': row['name'], 'independent': independent,
                               'consistent': consistent, 'target_met': target_met,
                               'passed': all(consistent.values()) and target_met == bool(row['target_met'])})
    finally:
        torch.set_num_threads(cfg['threads'])
    report = {'performed': True, 'count': len(checks), 'checks': checks,
              'all_consistent': bool(checks and all(item['passed'] for item in checks)),
              'all_target_met': bool(checks and all(item['passed'] and item['target_met'] for item in checks)),
              'scope': '求解完成后的独立验收；验收时间和稠密向量存储不计入 TT 求解。'}
    save_json(folder / 'independent_verification.json', report)
    return report
'''

RUN = r'''
# 本单元格用途：执行参数单元格选定的实验，然后独立验收。
# 默认 RUN_MODE='smoke'，仅运行 3^2；改为 'full' 后才运行正式 12^6。
# 原版和草图版顺序运行，不并行争用 CPU；单次失败或未达标也保留原始数据。
LAST_RUN = None
if RUN_MODE == 'off':
    print('已加载全部代码；RUN_MODE=off，未启动对比实验。')
else:
    cfg = active_parameters()
    folder, problem, rows = run_comparison_notebook(cfg)
    verification = independent_verify(folder, problem, rows, cfg)
    LAST_RUN = {'mode': RUN_MODE, 'folder': folder, 'rows': rows,
                'verification': verification, 'parameters': cfg}
    print('\n独立验收全部达标：', verification['all_target_met'])
'''

SUMMARY = r'''
# 本单元格用途：汇总时间、误差和 TT 秩；保存 summary.json 与 summary.csv。
# 只有正式实验的所有运行都通过独立验收，才输出整体方法加速比。
# 草图版逐步基秩保存在 *_history.csv；原版保留其已有历史记录，两者均保存最终解秩。
# 原版未记录的基秩字段显示 None（不是0）；这里不将基存储等同于总内存。
if LAST_RUN is None:
    print('本次尚未运行对比实验。')
else:
    rows, folder = LAST_RUN['rows'], LAST_RUN['folder']
    expected = len(LAST_RUN['parameters']['original']['repeat_ids']) + len(LAST_RUN['parameters']['sketched']['seeds'])
    all_met = (len(rows) == expected and LAST_RUN['verification']['all_target_met']
               and all(row['target_met'] for row in rows))
    original_times = [row['total_seconds'] for row in rows if row['method'] == 'original_TT_DGMRES']
    sketched_times = [row['total_seconds'] for row in rows if row['method'] == 'sketched_TT_DGMRES']
    speedup = (statistics.median(original_times) / statistics.median(sketched_times)
               if LAST_RUN['mode'] == 'full' and all_met and original_times and sketched_times else None)
    compact = []
    for row in rows:
        compact.append({key: row.get(key) for key in ('method', 'seed', 'total_seconds',
                        'iterations', 'eta', 'target_met', 'solution_ranks', 'peak_basis_rank',
                        'peak_basis_bytes', 'peak_sketch_and_sample_bytes')})
        print(f"{row['name']}: {row['total_seconds']:.4f} 秒，{row['iterations']} 步，"
              f"eta={row['eta']:.3e}，最终解秩={row['solution_ranks']}，"
              f"基向量最大秩={row.get('peak_basis_rank')}")
    summary = {'mode': LAST_RUN['mode'], 'all_target_met': all_met, 'rows': compact,
               'whole_method_median_speedup': speedup,
               'note': '整体方法对比，非单因素消融；小算例仅用于正确性验证。'}
    # 汇总单元格可以重复查看：存在汇总时只显示，不覆盖已保存的记录。
    if not (folder / 'summary.json').exists():
        save_json(folder / 'summary.json', summary)
        with (folder / 'summary.csv').open('x', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(compact[0]))
            writer.writeheader()
            writer.writerows(compact)
    print('整体方法加速比：', speedup if speedup is not None else '本次不报告（小验证/未全部验收达标）')
    print('结果目录：', folder)
'''


def main():
    baseline = extract_baseline(BACKEND)
    markdown('''
    # TT-DGMRES 与随机草图 TT-DGMRES：完整独立 Notebook

    全部运行所需的自编代码都在下方，包含普通 TT-DGMRES、TT 运算、随机草图、
    STTA、不完全正交、六项测试、独立验收和结果保存。不读取原项目脚本或后端 JSON，
    不下载代码，不连接云端；只需安装常用 Python 科学计算库与 Jupyter。

    **使用方法：** VS Code 中选择本机 Python 内核，重启内核后从上到下运行。
    **第一个代码单元格集中放参数。** 默认 `RUN_MODE='smoke'`，只做 $3^2$ 验证；
    改为 `'full'` 后执行参数中设定的正式算例，默认 $12^6=2,985,984$。

    `%%tt_module` 仅将本单元格可见源码放进独立的内存命名空间，防止同名函数冲突。
    没有编码压缩包或隐藏算法。长函数保持完整，前面的中文注释解释每个单元格用途。

    本算例保留不相容右端项。搜索空间为 $\mathcal K_m(A,Ab)$，草图小问题使用
    $SA^2V$；不是在 $A^2$ 上运行普通 GMRES。停止标准为真实的
    $\eta_1=\|A(b-Ax)\|/(\|x\|+\|Ab\|)\le10^{-7}$（此处 $\|A\|_2=1$）。
    ''' )
    markdown('## 1. 参数：通常只修改这一个代码单元格')
    code(PARAMETERS)
    markdown('## 2. 运行环境与单文件模块支持')
    code(BOOTSTRAP)
    markdown('## 3. TT 基础运算与原版优化内核')
    descriptions = {
        'runtime_setup': ('环境初始化', '在导入数值库之前设置本进程的 Windows MKL 环境。'),
        'tt_core': ('TT 数据结构与基本代数', '定义 TT 核、内积、加法、算子作用、QR/SVD 截断和组合运算。'),
        'torch_runtime': ('线程和计时辅助', '提供原版使用的线程控制、运行信息和计时上下文。'),
        'tt_norm_cache': ('原版局部范数复用', '复用单次运算已知范数，保持原版快速核的行为。'),
        'tt_candidate': ('原版候选解组合', '按已有截断预算构造原版候选解，保留其保护与回退分支。'),
        'tt_orthogonalization': ('原版分组 MGS 正交化', '按原来的顺序做投影，并在每组结束后执行 TT-round。'),
        'tt_structured': ('原版可选结构化组合支持', '保留正交化函数已有的可选组合分支；默认实验不启用。'),
        'tt_randomized': ('原版可选随机组合支持', '保留候选组合函数已有的可选分支；默认实验不启用。'),
    }
    names = list(dict.fromkeys(baseline['modules'] + ['tt_structured', 'tt_randomized']))
    for name in names:
        title, purpose = descriptions[name]
        module_cells(name, (BACKEND / (name + '.py')).read_text(encoding='utf8'), title, purpose)
    markdown('## 4. Neumann 问题构造与普通 TT-DGMRES')
    module_cells('notebook_baseline', baseline['source'], '问题与普通 TT-DGMRES 完整循环',
                 '构造与原实验相同的不相容 Neumann 问题，并定义原版重启 TT-DGMRES 主循环。')
    markdown('## 5. 随机残差草图、STTA 和草图 TT-DGMRES')
    source = (ROOT / 'reproduce_tt_sgmres/tt_sgmres_pytorch.py').read_text(encoding='utf8')
    parts = selected(source, {'_gaussian_tt', 'KhatriRaoSketch', 'STTAContractions',
                              'STTASketch', '_small_least_squares'})
    module_cells('tt_sgmres_pytorch', parts, '随机草图与 STTA 基础',
                 '定义 Khatri–Rao 残差草图、STTA 采样以及小型最小二乘求解。')
    module_cells('source_stta', no_path_bootstrap((ROOT / 'experiments/sgmres_fourway_20261015/source_stta.py').read_text(encoding='utf8')),
                 '保持原论文乘法次序的 STTA 恢复', '恢复基向量线性组合；保持 (Psi@V) 后除奇异值再乘 U.T 的顺序。')
    module_cells('solver', no_path_bootstrap((HERE / 'solver.py').read_text(encoding='utf8')),
                 '草图 TT-DGMRES 完整主循环', '生成 K(A,Ab)，对未截断的 A²v 做草图，局部正交，再以真实残差验收。')
    markdown('## 6. 独立数学测试的全部代码')
    module_cells('notebook_tests', no_path_bootstrap((HERE / 'test_solver.py').read_text(encoding='utf8')),
                 '六项数学正确性测试', '用独立小矩阵核查 Drazin 目标、Krylov 空间和草图取值时机。')
    markdown('## 7. 检查参数并运行微型测试')
    code(CHECKS)
    code(SELF_TESTS)
    markdown('## 8. 实验组织、保存与独立验收函数')
    code(EXPERIMENT_HELPERS)
    code(VERIFY)
    markdown('## 9. 执行所选实验')
    code(RUN)
    markdown('## 10. 查看时间、误差和秩，导出结果')
    code(SUMMARY)
    markdown('''
    ## 代码来源与对比范围

    基线取自原实验经现有优化适配器处理后的实际函数；构建时提取，运行时无需适配器。
    TT 运算、STTA 恢复、草图 TT-DGMRES 的数值流程保持原样，仅删除路径加载与命令行入口。
    随机草图/STTA 部分源于本项目对 Bucci、Palitta、Robol 的 TT-sGMRES 方法的既有移植
    （论文 DOI：10.1137/24M1694999；作者代码版本：5a895b75682b375479012e719c159b649fa242e5），
    这里的 DGMRES 扩展保留独立的 Drazin 目标测试。

    时间比是两种**整体实现**的比较，不隔离草图、STTA、正交窗口各自的贡献。
    基向量占用与 STTA 采样占用应分别统计，不能用基存储代替进程总内存。
    参数可修改不代表任意修改都能更快或收敛；所有正式结论仍以真实验收为准。
    ''')
    notebook = nbformat.v4.new_notebook(cells=CELLS, metadata={
        'kernelspec': {'display_name': 'Python (Anaconda3)', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.9.13'},
        'tt_dgmres_single_file': {'schema': 1, 'external_project_source_dependencies': [],
                                 'baseline_extraction': {k: v for k, v in baseline.items() if k not in ('source',)}}})
    nbformat.validate(notebook)
    nbformat.write(notebook, TARGET)
    print(json.dumps({'notebook': str(TARGET), 'cells': len(CELLS),
                      'code_cells': sum(c.cell_type == 'code' for c in CELLS),
                      'bytes': TARGET.stat().st_size}, ensure_ascii=False))


if __name__ == '__main__':
    main()
