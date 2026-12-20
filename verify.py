"""Verify the release using only Python's standard library. No experiments run."""
from pathlib import Path
import csv
import hashlib
import json
import re
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
D = ROOT / "output/experiments/tt_m7_comparison_20261114"


def require(condition, msg):
    if not condition:
        raise SystemExit(msg)


def main():
    files = set()
    for line in (ROOT / "SHA256SUMS").read_text("utf8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        require(ROOT in path.parents and path.is_file(), f"Missing file: {name}")
        require(path not in files, f"Duplicate entry: {name}")
        files.add(path)
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, f"Changed file: {name}")
        if path.suffix in {".json", ".ipynb"}:
            json.loads(raw)
        elif path.suffix == ".zip":
            with ZipFile(path) as archive:
                require(archive.testzip() is None, f"Damaged archive: {name}")
    with ZipFile(ROOT / "solver/tt_sdgmres.zip") as z:
        members = {"tt-sdgmres/" + p.relative_to(ROOT).as_posix()
                   for p in (ROOT / "tt_sdgmres").glob("*.py")}
        members.update("tt-sdgmres/" + f for f in
                       ("pyproject.toml", "LICENSE", "tt_sdgmres/README.md", "tests/test_tt_sdgmres.py"))
        require(sorted(z.namelist()) == sorted(members), "Unexpected standalone solver files.")
        for name in members:
            require(z.read(name) == (ROOT / name.split("/", 1)[1]).read_bytes(),
                    f"Outdated {name} in solver ZIP. Run python solver/package_solver.py.")
    for md in ["README.md", "EXPERIMENTS.md", "DATA_LICENSE.md", "tt_sdgmres/README.md", "solver/README.md"]:
        for link in re.findall(r"\]\(([^)]+)\)", (ROOT / md).read_text("utf8")):
            if ":" not in link:
                require(((ROOT / md).parent / link.partition("#")[0]).exists(), f"Missing link in {md}: {link}")
    print(f"Verified {len(files)} file hashes, JSON records, ZIP archives and index links.")
    for pattern, count in [
        ("paper_checks/local_cpu/run_*.json", 97),
        ("paper_checks/tt_baseline/formal/*.json", 18),
        ("direct_validation/measured/records/diag*.json", 50),
        ("direct_validation/measured/records/embed*.json", 200),
        ("highdim/a100/*.json", 40),
        ("highdim/preconditioned/*.json", 40),
        ("highdim/amen_equal/matched/repair_*.json", 54),
        ("highdim/amen_equal/gap/matched/*.json", 108),
    ]:
        require(len(list(D.glob(pattern))) == count, f"Check the number of files matching {pattern}")
    for name, count in [
        ("direct_validation/measured/diagnostics.csv", 1440),
        ("direct_validation/measured/embedding_trials.csv", 11000),
        ("history_width/runs.csv", 50),
    ]:
        with (D / name).open(encoding="utf-8-sig", newline="") as fp:
            require(sum(1 for _ in csv.DictReader(fp)) == count, f"Unexpected row count in {name}")
    control = D / "overflow_comparison"
    doc = json.loads((control / "arnoldi_unfolding.json").read_bytes())
    require(hashlib.sha256((control / "records.json").read_bytes()).hexdigest() == doc["source_sha256"],
            "Overflow reference and rank records differ.")
    rows = [[[r[i] for r in g["rows"]] for i in (1, 2)] for g in doc["groups"]]
    raw = json.dumps(rows, separators=(",", ":")).encode()
    require(hashlib.sha256(raw).hexdigest() == doc["rank_sha256"] ==
            (control / "rank_l4.txt").read_text("utf8").split()[-1], "Rank-control data mismatch.")
    require(len(list((ROOT / "figures").glob("*.pdf"))) == 16, "Expected 16 reference figures.")
    print("Verified study sizes, overflow rank diagnostics and the figure inventory.")


if __name__ == "__main__":
    main()
