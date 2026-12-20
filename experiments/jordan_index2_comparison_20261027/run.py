"""Isolated, sequential Jordan--Neumann comparison with measured plots."""
from __future__ import annotations

import argparse
import ast
import base64
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHILD = None


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def materialize(destination):
    """Freeze the existing Notebook dependencies plus the new reviewed modules."""
    notebook = read_json(ROOT/"TT_DGMRES_三方法实验台.ipynb")
    sources, assets = {}, {}
    plot = None
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("%%benchmark_module "):
            header, body = source.split("\n", 1)
            sources[header.split(" ", 1)[1].strip()] = body
        elif "BUNDLED_ASSETS.update(" in source:
            tree = ast.parse(source)
            for statement in tree.body:
                if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                    call = statement.value
                    if (isinstance(call.func, ast.Attribute) and call.func.attr == "update"
                            and isinstance(call.func.value, ast.Name) and call.func.value.id == "BUNDLED_ASSETS"):
                        assets.update(ast.literal_eval(call.args[0]))
        elif "publication-plot" in cell.get("metadata", {}).get("tags", []):
            plot = source
    if len(sources) < 10 or not assets or plot is None:
        raise ValueError("The original self-contained Notebook is incomplete")
    for name in ("problem.py", "metrics.py", "full_solver.py", "sketched_solver.py", "dense_solver.py", "runtime.py"):
        relative = "experiments/jordan_index2_comparison_20261027/"+name
        sources[relative] = (HERE/name).read_text(encoding="utf-8")
    sources["notebook_benchmark_runtime.py"] = (HERE/"runtime.py").read_text(encoding="utf-8")
    # Both known cases start from zero and use the corresponding A^a metric.
    plot = plot.replace('if config.get("case") != "neumann":',
                        'if config.get("case") not in ("neumann", "jordan"):')
    plot = plot.replace('x0=0; eta_D(0)=||Ab||/||Ab||=1; ||Ab||>0',
                        'x0=0; eta_D(0)=||A^a b||/||A^a b||=1; ||A^a b||>0')
    sources["publication_plot.py"] = plot
    destination = destination.resolve()
    for relative, text in {**sources, **assets}.items():
        path = (destination/relative).resolve()
        if destination not in path.parents:
            raise ValueError("Embedded source path escapes snapshot")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return sources, assets, plot


def export_results(result, config, run_root, source_root):
    os.environ["MPLBACKEND"] = "Agg"
    plot = load_module("jordan_plot", source_root/"publication_plot.py")
    paths = {}
    if result["trajectory"]:
        fig = plot.make_comparison_figure(result["trajectory"], result["summary"], config)
        paths = plot.export_comparison(result["trajectory"], result["summary"], config, run_root/"figures", fig=fig)
        plot.plt.close(fig)
    outputs = []
    lines = []
    for row in result["summary"]:
        metrics = row.get("metrics", {})
        lines.append("%s: k=%s, time=%s s, eta=%s, status=%s" % (
            row["method"], row.get("returned_correction_dimension"),
            row.get("algorithm_seconds"), metrics.get("spectral_backward_error"), row["status"]))
    outputs.append(dict(output_type="stream", name="stdout", text="\n".join(lines)+"\n"))
    if "preview.png" in paths:
        outputs.append(dict(output_type="display_data", data={
            "image/png":base64.b64encode(Path(paths["preview.png"]).read_bytes()).decode("ascii")},
            metadata={"image/png":{"width":950}}))
    title = ("# Jordan–Neumann 三方法比较\n\n"
             f"规模 ${config['n']}^{config['d']}$，Drazin 指数 $a={config['index']}$，"
             "目标变换后向误差 $10^{-8}$。\n\n"
             "普通 DGMRES 使用磁盘保存完整基向量，全部读写时间计入；这是本机内存条件下的运行时间，"
             "不能将时间比直接解释为纯算术加速比。TT-sDGMRES 使用 $\\ell=1$。\n")
    nb = dict(nbformat=4, nbformat_minor=5,
        metadata={"kernelspec":{"display_name":"Python 3", "language":"python", "name":"python3"}},
        cells=[dict(cell_type="markdown", id="description", metadata={}, source=title),
               dict(cell_type="code", id="parameters", metadata={}, execution_count=None,
                    source="CONFIG = "+repr(config), outputs=[]),
               dict(cell_type="code", id="results", metadata={}, execution_count=None,
                    source="# 本次已保存结果；此格不运行求解器。", outputs=outputs)])
    write_json(run_root/"results.ipynb", nb)
    write_json(run_root/"figure_paths.json", paths)
    return paths


def stop_owned_child(signum=None, frame=None):
    global CHILD
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:
            CHILD.wait(timeout=5)
        except subprocess.TimeoutExpired:
            CHILD.kill()
            CHILD.wait(timeout=5)
    raise KeyboardInterrupt


def main():
    global CHILD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--max-seconds", type=float)
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    runtime = load_module("jordan_runtime", HERE/"runtime.py")
    config = dict(runtime.DEFAULT_CONFIG)
    if args.config:
        config.update(read_json(args.config))
    if args.smoke:
        config.update(n=4, d=3, maxit=40, rows=96, block_rank=4, rank_cap=16,
            max_seconds=60., workspace_mib=256., basis_mib=256.,
            checkpoints=[1,2,4,8,16,24,32,40])
    if args.max_seconds:
        config["max_seconds"] = args.max_seconds
    config = runtime.validate_config(config)
    suffix = "smoke" if args.smoke else "formal"
    name = args.run_name or dt.datetime.now().strftime("%Y%m%d_%H%M%S")+"_jordan_"+suffix+"_"+uuid.uuid4().hex[:6]
    if Path(name).name != name:
        raise ValueError("Use a simple run name")
    run_root = ROOT/"output/notebook_three_method_runs"/name
    run_root.mkdir(parents=True, exist_ok=False)
    source_root = run_root/"source"
    materialize(source_root)
    commands = runtime.build_commands(config, source_root, run_root)
    write_json(HERE/"latest_run.json", dict(run_root=str(run_root), pid=os.getpid(), config=config, smoke=args.smoke))
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    env.pop("PYTHONPATH", None)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop_owned_child)
    print(json.dumps(dict(event="run_created", run_root=str(run_root), config=config)), flush=True)
    interrupted, errors = False, []
    try:
        for position, command in enumerate(commands):
            method = command.get("method")
            print(json.dumps(dict(event="command_start", method=method)), flush=True)
            with (run_root/("%02d_%s.log" % (position, method or "prepare"))).open("w", encoding="utf-8") as log:
                CHILD = subprocess.Popen(command["cmd"], cwd=str(source_root), env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
                for line in CHILD.stdout:
                    log.write(line)
                    log.flush()
                    try:
                        event = json.loads(line)
                    except (ValueError, TypeError):
                        print(line.rstrip(), flush=True)
                        continue
                    if event.get("event") in ("prepared", "checkpoint", "finished", "skipped", "native_progress"):
                        keys = ("event", "method", "k", "eta", "seconds", "status", "error", "correction_dimension", "elapsed_seconds")
                        print(json.dumps({k:event[k] for k in keys if k in event}), flush=True)
                code = CHILD.wait()
                CHILD = None
            if code:
                errors.append(dict(method=method, returncode=code))
                if method is None:
                    break
    except KeyboardInterrupt:
        interrupted = True
    result = runtime.collect_results(config, run_root, cancelled=interrupted)
    result.update(run_root=str(run_root), config=config, worker_errors=errors)
    write_json(run_root/"result.json", result)
    paths = export_results(result, config, run_root, source_root)
    write_json(run_root/"launcher_completed.json", dict(completed=True, interrupted=interrupted,
        workers_without_process_errors=not errors, run_root=str(run_root), figure_paths=paths))
    print(json.dumps(dict(event="complete", run_root=str(run_root), completed=result["completed"])), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
