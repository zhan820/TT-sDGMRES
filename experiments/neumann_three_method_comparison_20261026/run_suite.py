"""Run independent three-method repetitions sequentially, without overlap."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n",type=int,nargs="+",default=[128,256,512,1024])
    ap.add_argument("--d",type=int,default=5)
    ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2,3,4])
    ap.add_argument("--max-seconds",type=float,default=1800.)
    ap.add_argument("--rank-cap",type=int,default=30)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new suite output directory")
    if len(set(args.seeds))!=len(args.seeds):
        raise ValueError("Repeated seeds would reuse output names")
    args.out.mkdir(parents=True)
    (args.out/"suite.json").write_text(json.dumps(dict(grid=args.n,d=args.d,
        seeds=args.seeds,max_seconds=args.max_seconds,rank_cap=min(args.rank_cap,1000),
        execution="sequential isolated processes; all three methods per seed",
        input_seed=2026,random_seed_changes_problem=False,
        statistics="report target success counts and runtime median/IQR; do not aggregate failed attempts as converged solve times"),
        ensure_ascii=False,indent=2),encoding="utf-8")
    for seed in args.seeds:
        command=[sys.executable,str(HERE/"run.py"),"--n",*map(str,args.n),
            "--d",str(args.d),"--seed",str(seed),"--rank-cap",str(args.rank_cap),
            "--max-seconds",str(args.max_seconds),"--out",str(args.out/f"seed_{seed}")]
        with (args.out/f"seed_{seed}.log").open("w",encoding="utf-8") as log:
            subprocess.run(command,cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT,check=True)
    (args.out/"completed.json").write_text(json.dumps(dict(completed=True,
        repetitions=len(args.seeds)),indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
