"""Local VS Code entry point; delegates all numerical work to existing scripts."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND = (Path(__file__).resolve().parents[1] / 'pytorch_version')


def run_command(arguments, log_path=None, python_executable=None):
    command = [str(python_executable or sys.executable), "-X", "utf8", "-u", *map(str, arguments)]
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    log = log_path.open("x", encoding="utf8") if log_path else None
    process = None
    try:
        if log:
            log.write(json.dumps(command, ensure_ascii=False) + "\n")
        process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf8", errors="replace")
        for line in process.stdout:
            print(line, end="", flush=True)
            if log:
                log.write(line)
                log.flush()
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    finally:
        if process is not None and process.poll() is None:
            if os.name == "nt":
                # Stop only the subprocess tree started by this invocation.
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if log:
            log.close()


def environment_check():
    required = ["numpy", "scipy", "torch", "threadpoolctl"]
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("缺少依赖：" + ", ".join(missing) +
                           "。请选用 python，不会自动安装或改动环境。")
    if not (BACKEND / "runtime_setup.py").is_file():
        raise FileNotFoundError("原论文后端未找到：" + str(BACKEND))
    code = (
        "import sys; sys.path.insert(0, " + repr(str(BACKEND)) + "); "
        "import runtime_setup; import numpy, scipy, torch; "
        "print('Python:', sys.executable); "
        "print('NumPy:', numpy.__version__, 'SciPy:', scipy.__version__, "
        "'PyTorch:', torch.__version__); "
        "print('实验使用 CPU float64；正式对比统一 4 线程。')"
    )
    run_command(["-c", code])


def collect_summary(folder, mode):
    verification = json.loads((folder / "verification.json").read_text(encoding="utf8"))
    files = sorted((folder / "original").glob("*__seed*.json"))
    files += sorted((folder / "sketched").glob("*__seed*.json"))
    rows = []
    for path in files:
        value = json.loads(path.read_text(encoding="utf8"))["summary"]
        rows.append(dict(
            method=value["method"], seed=value.get("seed", value.get("config", {}).get("seed")),
            seconds=value["total_seconds"],
            iterations=value["iterations"], eta=value["eta"],
            target_met=value["target_met"], solution_ranks=value["solution_ranks"],
            peak_basis_rank=value.get("peak_basis_rank"), source=str(path),
        ))
    expected = 4 if mode == "full" else 2
    verified = (len(rows) == expected and verification["passed"] and
                verification["count"] == expected)
    all_met = (verified and all(row["target_met"] for row in rows) and
               all(item["independent"]["target_met"] for item in verification["checks"]))
    original = [row["seconds"] for row in rows if row["method"] == "original_TT_DGMRES"]
    sketched = [row["seconds"] for row in rows if row["method"] != "original_TT_DGMRES"]
    speedup = (original[0] / statistics.median(sketched)
               if mode == "full" and all_met and len(original) == 1 and len(sketched) == 3
               else None)
    report = dict(mode=mode, verified=verified, all_target_met=all_met, rows=rows,
                  whole_method_speedup_vs_sketched_median=speedup,
                  scope="原版1次，草图版3个随机种子；整体方法比较，非单因素消融或统计显著性结论。"
                  if mode == "full" else "极小算例仅检查入口与正确性，不用于评价加速。")
    (folder / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print("\n方法 / 种子 / 秒 / 迭代 / eta / 达标 / 最终解 TT 秩")
    for row in rows:
        print(f"{row['method']} / {row['seed']} / {row['seconds']:.4f} / "
              f"{row['iterations']} / {row['eta']:.3e} / {row['target_met']} / "
              f"{row['solution_ranks']}")
    if speedup is not None:
        print(f"本次整体方法加速比（原版时间 / 草图版时间中位数）：{speedup:.3f}")
    elif mode == "full":
        print("未满足全部验收条件，不报告成功求解加速比。")
    print(report["scope"])
    print("结果保存于：" + str(folder))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "smoke", "full"], default="check")
    args = parser.parse_args()
    environment_check()
    if args.mode == "check":
        print("环境检查完成。--mode smoke 运行极小验证；--mode full 运行 12^6 正式对比。")
        return

    parent = ROOT / "results" / "sketched_dgmres_local"
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=args.mode + "_", dir=parent))
    (folder / "logs").mkdir()
    print("本次独立输出目录：" + str(folder), flush=True)
    run_command([HERE / "test_solver.py", "--output", folder / "unit_tests.json"],
                folder / "logs" / "tests.log")

    full = args.mode == "full"
    parameters = dict(n=12 if full else 3, d=6 if full else 2,
                      maxit=300 if full else 15, original_maxit=300 if full else 20,
                      stta_rank=50 if full else 5, max_seconds=600 if full else 20)
    configuration = dict(parameters=parameters, threads=4, target_eta=1e-7,
                         problem_seed=20260906, original_seeds=[17],
                         sketched_seeds=[17, 29, 43] if full else [17],
                         restart=25, round_eps=3e-8, projected_tol=3e-6,
                         sketch_rows=2 * parameters["maxit"], local_window=1,
                         stta_oversampling=20, preconditioner=False,
                         original_delta=1e-5, original_combine="budgeted",
                         original_orth_round_every=2, original_fast_kernels=True)
    (folder / "configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf8")
    common = [HERE / "run_comparison.py", "--backend", BACKEND,
              "--threads", "4", "--target", "1e-7", "--problem-seed", "20260906",
              "--restart", "25", "--round-eps", "3e-8", "--projected-tol", "3e-6"]
    for key, value in parameters.items():
        common.extend(["--" + key.replace("_", "-"), str(value)])
    for method, seeds in (("original", [17]), ("sketched", [17, 29, 43] if full else [17])):
        run_command(common + ["--output", folder / method, "--methods", method,
                              "--seeds", *map(str, seeds)],
                    folder / "logs" / (method + ".log"))

    run_command([HERE / "verify_dense.py", "--results", folder / "original",
                 folder / "sketched", "--backend", BACKEND, "--threads", "1",
                 "--output", folder / "verification.json"], folder / "logs" / "verify.log")
    report = collect_summary(folder, args.mode)
    if not report["verified"] or not report["all_target_met"]:
        raise SystemExit("结果未全部通过验收，已完整保留；请查看 summary.json。")


if __name__ == "__main__":
    main()
