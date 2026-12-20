"""Collect actual backward-error curves from independent capped solves.

The sketch always has the same row count across caps. Each plotted point
is a genuine returned solution with its full start-to-return algorithm time,
including final reconstruction. No observer reconstruction is subtracted
from the timing and no different native residual definitions are mixed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n",type=int,default=128)
    ap.add_argument("--d",type=int,default=5)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--methods",nargs="+",choices=["dca","tt_dgmres","sdgmres"],
                    default=["dca","tt_dgmres","sdgmres"])
    ap.add_argument("--dca-checkpoints",type=int,nargs="+",default=[100,200,400,800,1600,3200,6400])
    ap.add_argument("--krylov-checkpoints",type=int,nargs="+",default=[10,20,40,80,120,160,200])
    ap.add_argument("--sketch-rows",type=int,default=400)
    ap.add_argument("--max-seconds",type=float,default=1800.)
    ap.add_argument("--rank-cap",type=int,default=30)
    ap.add_argument("--dry-run",action="store_true")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if any(v<1 for v in args.dca_checkpoints+args.krylov_checkpoints):
        raise ValueError("Positive checkpoint budgets required")
    if any(len(set(v))!=len(v) for v in [args.dca_checkpoints,args.krylov_checkpoints]):
        raise ValueError("Checkpoint budgets must be unique")
    if args.sketch_rows%8 or args.sketch_rows<max(args.krylov_checkpoints):
        raise ValueError("Use one fixed TTStack row count, divisible by8 and >= every Krylov cap")
    jobs=[]
    for method in args.methods:
        caps=args.dca_checkpoints if method=="dca" else args.krylov_checkpoints
        for cap in sorted(caps):
            child=args.out/f"{method}_cap_{cap}"
            command=[sys.executable,str(HERE/"run.py"),"--n",str(args.n),"--d",str(args.d),
                "--methods",method,"--seed",str(args.seed),"--rank-cap",str(args.rank_cap),
                "--sketch-rows",str(args.sketch_rows),"--max-seconds",str(args.max_seconds),
                "--dca-maxit",str(cap),"--krylov-maxit",str(cap),"--out",str(child)]
            jobs.append(dict(method=method,requested_cap=cap,source_run=str(child),command=command))
    if args.dry_run:
        print(json.dumps(dict(jobs=jobs,planned_attempts=len(jobs)),ensure_ascii=False,indent=2))
        return
    if args.out.exists():
        raise FileExistsError("Use a new trajectory output directory")
    args.out.mkdir(parents=True)
    write(args.out/"trajectory.json",dict(n=args.n,d=args.d,seed=args.seed,methods=args.methods,
        fixed_sketch_rows=args.sketch_rows,rank_cap=min(args.rank_cap,1000),
        planned_attempts=len(jobs),jobs=jobs,
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        point_definition="independent capped solve; actual returned solution, actual algorithm time including reconstruction",
        primary_curve_metric="spectral_backward_error",
        backward_error_definition="||A(b-Ax)||/(||A||_2^2 ||x||+||Ab||)",
        acceptance_metric="constrained_relative_residual",acceptance_threshold=1e-8,
        backward_error_threshold=None,
        native_axis="DCA update count; GMRES correction dimension; different per-step costs",
        actual_input_fixed=True,diagnostics_after_return_only=True,
        setup_and_final_reconstruction_in_every_point=True,interpolation=False))
    rows=[]
    first_digest=None
    for job in jobs:
        child=Path(job["source_run"])
        with (args.out/(child.name+".log")).open("w",encoding="utf-8") as log:
            subprocess.run(job["command"],cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,check=True)
        completed=read(child/"completed.json")
        if not completed.get("completed") or not completed.get("sources_unchanged"):
            raise RuntimeError("Capped solve was incomplete or execution sources changed")
        summary=read(child/"summary.json")[0]
        h=read(child/f"n{args.n}_problem.json")["input_sha256"]
        first_digest=h if first_digest is None else first_digest
        if h!=first_digest:
            raise RuntimeError("Trajectory jobs changed input problem")
        count=(summary["returned_correction_dimension"] if job["method"]=="tt_dgmres"
               else summary["iterations"])
        rows.append(dict(summary,requested_cap=job["requested_cap"],source_run=str(child),
            source_record=str(child/f"n{args.n}_{job['method']}.json"),input_sha256=h,
            native_update_count=count,
            native_update_kind="DCA update" if job["method"]=="dca" else "correction dimension",
            arnoldi_steps=summary.get("completed_arnoldi_steps")))
        write(args.out/"records.json",rows)
        print(json.dumps(dict(method=job["method"],requested_cap=job["requested_cap"],
            native_update_count=count,status=summary["status"],
            algorithm_seconds=summary["algorithm_seconds"],target_met=summary["target_met"])),flush=True)
    write(args.out/"completed.json",dict(completed=True,attempts=len(rows),input_sha256=first_digest))


if __name__=="__main__":
    main()
