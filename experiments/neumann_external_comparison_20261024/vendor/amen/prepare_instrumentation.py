"""Reproducibly instrument the pinned official TorchTT solver, leaving originals intact."""
from pathlib import Path
import hashlib
import json
import difflib

HERE = Path(__file__).resolve().parent
COMMIT = "68db99b55928f6a45e5db84c5dafdb8ad3025deb"
original = HERE / "upstream/torchtt/solvers.py"
source = original.read_text(encoding="utf-8")
patched = source

def replace_once(old, new):
    global patched
    if patched.count(old) != 1:
        raise RuntimeError(f"Pinned source anchor changed: {old[:90]!r}")
    patched = patched.replace(old, new, 1)

replace_once(
    "def _amen_solve_python(A, b, nswp=22, x0=None, eps=1e-10, rmax=1024, max_full=256, kickrank=4, kick2=0, trunc_norm='res', local_solver=1, local_iterations=40, resets=2, verbose=False, preconditioner=None, use_single_precision=False, band_diagonal=-1):",
    "def _amen_solve_python(A, b, nswp=22, x0=None, eps=1e-10, rmax=1024, max_full=256, kickrank=4, kick2=0, trunc_norm='res', local_solver=1, local_iterations=40, resets=2, verbose=False, preconditioner=None, use_single_precision=False, band_diagonal=-1, comparison_hook=None, comparison_guard=None):")
replace_once("        for k in range(d-1, 0, -1):\n\n            # update the z part", "        for k in range(d-1, 0, -1):\n            if comparison_guard is not None:\n                comparison_guard(swp, k, 'backward', x_cores, z_cores, Phis, Phis_b, Phiz, Phiz_b)\n\n            # update the z part")
replace_once("        for k in range(d):\n            if verbose:", "        for k in range(d):\n            if comparison_guard is not None:\n                comparison_guard(swp, k, 'forward', x_cores, z_cores, Phis, Phis_b, Phiz, Phiz_b)\n            if verbose:")
replace_once("                    u, Rmat = QR(\n                        tn.cat((u, tn.reshape(uk, [u.shape[0], -1])), 1))", "                    # Comparison hard cap: limit appended residual directions only.\n                    # The existing solution columns are retained exactly.\n                    available = max(0, int(rmax[k+1]) - int(u.shape[1]))\n                    uk = uk[:, :, :available]\n                    u, Rmat = QR(\n                        tn.cat((u, tn.reshape(uk, [u.shape[0], -1])), 1))")
replace_once("        if last:\n            break", "        if comparison_hook is not None:\n            comparison_hook(swp + 1, x_cores, normx, float(max_res), float(max_dx), bool(last))\n\n        if last:\n            break")
header = "# Instrumented copy of TorchTT solvers.py; MIT license is in upstream/LICENSE.\n# Upstream remains unchanged. See INSTRUMENTATION.diff and SOURCE_MANIFEST.json.\n"
patched = header + patched
target = HERE / "instrumented_solvers.py"
target.write_bytes(patched.encode("utf-8"))
(HERE / "INSTRUMENTATION.diff").write_bytes("".join(difflib.unified_diff(source.splitlines(True), patched.splitlines(True), fromfile="upstream/torchtt/solvers.py", tofile="instrumented_solvers.py")).encode("utf-8"))
files = {}
for path in sorted((HERE / "upstream").rglob("*")):
    if path.is_file() and "__pycache__" not in path.parts:
        files[path.relative_to(HERE).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest = dict(repository="https://github.com/ion-g-ion/torchTT", commit=COMMIT,
                archive=f"https://codeload.github.com/ion-g-ion/torchTT/tar.gz/{COMMIT}",
                commit_date="2026-10-01T12:21:02Z", license="MIT", backend="official pure Python / PyTorch float64 CPU",
                modifications=["per-sweep observational callback with original norm restoration", "per-core resource/time guard", "limit residual enrichment columns to the requested hard rank cap; no change to local solves or stopping rule"],
                dependency=dict(name="opt_einsum", version="3.4.0", install="isolated vendor/amen/dependencies, no dependencies or global installation"),
                files_sha256=files, instrumented_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
(HERE / "SOURCE_MANIFEST.json").write_bytes(json.dumps(manifest, indent=2).encode("utf-8"))
print(json.dumps({"source_sha256": files["upstream/torchtt/solvers.py"], "instrumented_sha256": manifest["instrumented_sha256"]}))
