"""Prepare the exact shared RHS for a NumPy-only ordinary DGMRES worker.

This untimed input conversion runs in its own process and exits before
either timed worker. No reference vector is expanded or passed to a worker.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.neumann_papertruncation_20261024.shared import core, torch, np
from experiments.neumann_dense_pair_20261026.dense_problem import tt_to_dense
from threadpoolctl import threadpool_limits


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("source_run",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError("Preserve prepared inputs")
    args.out.mkdir(parents=True)
    with threadpool_limits(limits=1):
        stored=torch.load(args.source_run/"tt_inputs.pt",map_location="cpu",weights_only=True)
        b=tt_to_dense(core.TTN(stored["b"]))
        np.save(args.out/"b.npy",b,allow_pickle=False)
        metadata=json.loads((args.source_run/"problem.json").read_text(encoding="utf-8"))
        metadata.update(source_run=str(args.source_run.resolve()),
            dense_rhs_array_sha256=hashlib.sha256(b.tobytes()).hexdigest(),
            rhs_file_sha256=hashlib.sha256((args.out/"b.npy").read_bytes()).hexdigest(),
            source_tt_input_sha256=hashlib.sha256((args.source_run/"tt_inputs.pt").read_bytes()).hexdigest(),
            dense_reference_formed=False,global_matrix_formed=False)
        (args.out/"problem_metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(output=str(args.out.resolve()),N=int(b.size),bytes=int(b.nbytes),reference_expanded=False)))


if __name__=="__main__":
    main()
