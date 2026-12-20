"""Refresh only this experiment's saved notebook figures after a restyle."""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(backup):
    backup = Path(backup).resolve()
    before = read(backup/"before.json")
    notebook, run = Path(before["notebook"]), Path(before["run"])
    for relative, expected in before["unchanged_files"].items():
        if sha(ROOT/relative) != expected:
            raise RuntimeError(f"Numerical data changed during restyling: {relative}")
    old = read(notebook)
    book = copy.deepcopy(old)
    changed = []
    files = {"saved-restart-reuse-figure": "restart_reuse_convergence.png",
             "saved-restart-reuse-ablation": "restart_reuse_ablation.png"}
    for index, cell in enumerate(book["cells"]):
        tags = cell.get("metadata", {}).get("tags", [])
        if "saved-restart-reuse-summary" in tags:
            cell["metadata"]["caption"] = (run/"figures/caption.txt").read_text(encoding="utf-8")
            cell["metadata"]["figure_manifest"] = read(run/"figures/figure_manifest.json")
            cell["metadata"]["style_revision"] = "Matched preceding serif, boxed-axis mathematical experiment figures"
            changed.append(index)
        for tag, name in files.items():
            if tag in tags:
                path = run/"figures"/name
                payload = path.read_bytes()
                # Preserve the cell's attachment name and Markdown reference.
                attachments = cell.get("attachments", {})
                if len(attachments) != 1:
                    raise RuntimeError("Expected exactly one saved figure attachment")
                attachment_name = next(iter(attachments))
                cell["attachments"] = {attachment_name: {"image/png": base64.b64encode(payload).decode("ascii")}}
                cell["metadata"]["png_sha256"] = hashlib.sha256(payload).hexdigest()
                changed.append(index)
    if len(changed) != 3 or len(set(changed)) != 3:
        raise RuntimeError(f"Expected one summary and two figure cells, got {changed}")
    for index, (a, b) in enumerate(zip(old["cells"], book["cells"])):
        if index not in changed and a != b:
            raise RuntimeError("Unrelated notebook cell changed")
        if a.get("source") != b.get("source"):
            raise RuntimeError("Notebook prose or executable source changed")
    nbformat.validate(nbformat.from_dict(book))
    last_code = max(i for i, c in enumerate(book["cells"]) if c["cell_type"] == "code")
    first_image = min(i for i, c in enumerate(book["cells"]) if c.get("attachments"))
    if last_code >= first_image:
        raise RuntimeError("Saved figures must remain after all executable code")
    temporary = notebook.with_suffix(".ipynb.partial")
    temporary.write_text(json.dumps(book, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(notebook)
    check = read(notebook)
    if check != book:
        raise RuntimeError("Written notebook verification failed")
    report = dict(notebook=str(notebook), changed_cells=changed, cells=len(book["cells"]),
                  unchanged_numerical_files=len(before["unchanged_files"]),
                  all_cell_sources_unchanged=True, unrelated_cells_unchanged=True,
                  last_code_index=last_code, first_image_index=first_image,
                  figure_sha256={name: sha(run/"figures"/name) for name in files.values()})
    (backup/"after.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("backup")
    main(parser.parse_args().backup)
