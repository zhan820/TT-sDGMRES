"""Export additional self-contained Colab entry points without launching any job."""
from pathlib import Path
from zipfile import ZipFile
import base64
import inspect
import json
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "experiments/tt_m7_comparison_20261114"
DATA = ROOT / "output" / SRC.relative_to(ROOT)
OUT = ROOT / "generated/notebooks"


def save(name, description, cells):
    content = [dict(cell_type="markdown", source=description.splitlines(True), metadata={})]
    for code in cells:
        compile(code, name, "exec")
        content.append(dict(cell_type="code", source=code.splitlines(True), metadata={},
                            execution_count=None, outputs=[]))
    nb = dict(cells=content, nbformat=4, nbformat_minor=4,
              metadata={"kernelspec": dict(name="python3", display_name="Python 3", language="python")})
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / (name + ".ipynb")
    p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
    print(p.relative_to(ROOT))


def main():
    sys.path.insert(0, str(SRC))
    import overflow_weak as weak

    cells = []
    for path, variable in [("neumann_matched_12pow7/neumann_pair.zip", "pair_records"),
                           ("neumann_sketches_12pow7/neumann_sketches.zip", "sketch_records")]:
        with ZipFile(DATA / path) as z:
            name, = [k for k in z.namelist() if k.startswith("run_") and k.endswith(".py")]
            launch = z.read(name).decode("utf-8-sig")
        export = "\nimport json\nfrom pathlib import Path\n"
        export += f"Path('{variable}.json').write_text(json.dumps({variable}, allow_nan=False), encoding='utf8')\n"
        cells.append(launch + export)
    save("neumann_benchmark", "# Figure 5.4 and Table 5.4\nRun the two archived cells on one L4. "
         "Use the DGMRES record from the first and the three sketched methods from the second.", cells)
    save("tt_baseline", "# Table 5.6\nPaired GPU comparison. The original runs used a Tesla T4.",
         [(DATA / "paper_checks/tt_baseline/tt_baseline_cell.py").read_text(encoding="utf8")])
    save("overflow_rank", "# Figure 5.13(b)\nFull-vector Arnoldi control. Requires an L4.",
         [(SRC / "overflow_rank_l4.py").read_text(encoding="utf8")])
    b, digest = weak.make(theta=.05)
    base64.b64decode(b, validate=True)
    code = "import base64, hashlib, json, zlib\n"
    code += inspect.getsource(weak.check_row) + "\n" + inspect.getsource(weak.run)
    code += f"\nresults = run({b!r}, {digest!r})\n"
    code += "from pathlib import Path\nPath('overflow_005.json').write_text(json.dumps(results, allow_nan=False), encoding='utf8')\n"
    save("overflow_005", "# Figure 5.14\nSeven-state queues with routing probability 0.05. "
         "Run on an L4. The archived weak-coupling notebook covers 0.01 and 0.001.", [code])


if __name__ == "__main__":
    main()
