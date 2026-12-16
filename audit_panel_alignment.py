"""Check the rectangular grids used in the paper with Matplotlib axes alone."""

import json
from pathlib import Path


def require_matplotlib_panel_alignment(
    fig, *, json_out, axes=None, panel_ids=None, row_groups=None, column_groups=None,
    tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True,
):
    """Check edge alignment, panel size and spacing in printed points.

    The standard plots use one GridSpec. The AMEn comparison supplies its
    own rows and columns because its axes are positioned explicitly.
    """
    panels = list(fig.axes if axes is None else axes)
    ids = list(range(len(panels))) if panel_ids is None else list(panel_ids)
    if not panels or len(ids) != len(panels) or len(ids) != len(set(ids)):
        raise ValueError("Each panel needs a unique identifier")
    if row_groups is None:
        rows, cols = panels[0].get_subplotspec().get_gridspec().get_geometry()
        if rows * cols != len(panels):
            raise ValueError("Expected one panel per grid cell")
        row_groups = [ids[i:i+cols] for i in range(0, len(ids), cols)]
    if column_groups is None:
        column_groups = list(zip(*row_groups))

    width, height = fig.get_size_inches() * 72
    boxes = {}
    for key, ax in zip(ids, panels):
        x0, y0, x1, y1 = ax.get_position().extents
        boxes[key] = (x0 * width, y0 * height, x1 * width, y1 * height)
    problems = []

    def check_spread(label, values, tolerance):
        if values and max(values) - min(values) > tolerance:
            problems.append(f"{label} varies by {max(values) - min(values):.3f} pt")

    for label, groups, horizontal in (
        ("row", row_groups, True), ("column", column_groups, False)
    ):
        gaps = []
        for i, group in enumerate(groups):
            rects = [boxes[key] for key in group]
            for edge in ((1, 3) if horizontal else (0, 2)):
                check_spread(f"{label} {i+1} edge {edge}", [r[edge] for r in rects], tolerance_pt)
            for a, b in zip(rects, rects[1:]):
                gaps.append(b[0] - a[2] if horizontal else a[1] - b[3])
        if gaps and min(gaps) < 0:
            problems.append(f"Overlapping panels in {label}s")
        check_spread(f"Spacing within {label}s", gaps, gutter_tolerance_pt)
    check_spread("Width", [r[2] - r[0] for r in boxes.values()], tolerance_pt)
    check_spread("Height", [r[3] - r[1] for r in boxes.values()], tolerance_pt)
    report = {
        "verdict": "FAIL" if problems else "PASS",
        "boxes_xyxy_pt": boxes,
        "problems": problems,
    }
    Path(json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if strict and problems:
        raise ValueError(", ".join(problems))
    return report
