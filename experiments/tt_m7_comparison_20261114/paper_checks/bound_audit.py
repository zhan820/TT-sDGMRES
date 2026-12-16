"""Pure-stdlib reanalysis of the archived direct construction diagnostics."""

import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3] / "output" / "experiments" / HERE.parents[1].name
SOURCE = ROOT / "direct_validation" / "measured" / "diagnostics.csv"
DEST = ROOT / "paper_checks" / "bound_audit"
CASES = {"poisson": 1, "jordan": 3}
LEVELS = (1e-12, 1e-10, 1e-8, 1e-6, 1e-4)
PAIRS = {(x, LEVELS[0]) for x in LEVELS} | {(LEVELS[0], x) for x in LEVELS}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def point(row):
    """Check the normalized post-reconstruction bound using archived raw inputs."""
    case = row["case"]
    k, run = int(row["step"]), int(row["repeat"])
    eps = (float(row["eps_b"]), float(row["eps_x"]))
    key = (case, k, run, eps)
    require(int(row["index"]) == CASES[case] and int(row["seed"]) == 20268111 + 1000*run,
            f"Index or seed mismatch at {key}")
    require([int(row[name]) for name in ("n", "d", "s", "R", "window")] == [8, 4, 480, 8, 2],
            f"Unexpected setup at {key}")
    require(row["eligible"] == row["check_412"] == "True" and
            int(row["space_dim"]) == k + 1 and int(row["image_rank"]) == int(row["ls_rank"]) == k,
            f"Rank or eligibility mismatch at {key}")
    tau, rho, delta, recon, actual, error, pre, gap, noise, reported, low, high = (
        float(row[n]) for n in ("tau", "rho", "delta", "recon_term", "true_residual",
                               "relative_error", "pre_residual", "gap", "noise",
                               "bound_412", "sigma_min", "sigma_max"))
    require(0 < tau <= 1 and tau > noise >= 0 and 0 < rho and 0 <= delta < 1 and
            0 < low <= high and 0 <= recon and 0 < actual and 0 <= error < math.inf,
            f"Invalid data at {key}")
    require(math.isclose(delta, max(abs(low**2-1), abs(high**2-1)), abs_tol=2e-15),
            f"Distortion mismatch at {key}")
    require(math.sqrt(1-delta)*tau <= rho <= math.sqrt(1+delta)*tau,
            f"The sketch norm is outside the embedding bounds at {key}")
    # All three comparators include the same (already normalized) reconstruction term.
    b_rho = rho / math.sqrt(1-delta) + recon
    b_tau = tau / math.sqrt(1-delta**2) + recon
    b_min = min(b_rho, b_tau)
    joint = math.sqrt((2*rho**2 - rho**4/tau**2) / (1-delta**2)) + recon
    require(math.isclose(joint, reported, rel_tol=2e-14), f"Bound (4.12) mismatch at {key}")
    require(abs(gap-recon) <= float(row["identity_defect"]) + 1e-15 and
            abs(actual-pre) <= gap + 1e-15, f"Residual gap mismatch at {key}")
    require(actual <= joint <= b_min and pre <= joint-recon, f"Bound ordering failed at {key}")
    return key, dict(case=case, step=k, repeat=run, eps_b=eps[0], eps_x=eps[1],
                     tau=tau, rho=rho, delta=delta, recon_term=recon, true_residual=actual,
                     relative_error=error, alpha=math.sqrt(1-tau**2),
                     b_rho=b_rho, b_tau=b_tau, b_min=b_min, b_joint=joint,
                     gain_rho_pct=100*(1-joint/b_rho), gain_min_pct=100*(1-joint/b_min),
                     excess_over_true_pct=100*(joint/actual-1))


def endpoint(case, k, points):
    rows = [r for r in points if r["step"] == k]
    tau = max(r["tau"] for r in rows)
    delta = max(r["delta"] for r in rows)
    recon = max(r["recon_term"] for r in rows)
    alpha = math.sqrt(1-tau**2)
    factor = tau / math.sqrt(1-delta**2)
    actual = max(r["true_residual"] for r in rows)
    require(len(rows) == 45 and delta < alpha and actual <= factor+recon,
            f"Endpoint check failed for {case}, step {k}")
    return dict(case=case, step=k, n_points=len(rows), min_alpha=alpha, max_tau=tau,
                max_delta=delta, max_recon=recon, factor=factor, coarse_bound=factor+recon,
                max_true_residual=actual, median_true_residual=median(r["true_residual"] for r in rows),
                median_relative_error=median(r["relative_error"] for r in rows))


def save(name, rows):
    with (DEST / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    data = {}
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key, result = point(row)
            require(key not in data, f"Duplicate point {key}")
            data[key] = result
    require(set(data) == set(product(CASES, range(1, 17), range(5), PAIRS)),
            "The input is not the expected 2 x 16 x 5 x 9 grid")
    summary, endpoints = [], []
    for case in CASES:
        rows = [r for r in data.values() if r["case"] == case]
        summary.append(dict(case=case, n_points=len(rows), **{
            "median_" + field: median(r[field] for r in rows)
            for field in ("gain_rho_pct", "gain_min_pct", "excess_over_true_pct")}))
        endpoints.extend(endpoint(case, k, rows) for k in (1, 16))
    DEST.mkdir(parents=True, exist_ok=True)
    save("summary.csv", summary)
    save("endpoints.csv", endpoints)
    save("points.csv", list(data.values()))
    meta = {"diagnostics_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "audit_sha256": hashlib.sha256(HERE.read_bytes()).hexdigest(),
            "points": len(data), "policy": "offline, first cycle only, normalized by ||A^a b||",
            "all_input_checks_passed": True, "strict_violations": 0}
    (DEST / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(DEST)


if __name__ == "__main__":
    main()
