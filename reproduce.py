"""Rebuild the 16 figures of the English paper from the archived results.

Run python reproduce.py for all figures, or python reproduce.py --only 5.1 5.11
for a selection. The script writes to generated/ and never calls a solver.
"""

import argparse
import os

from plotting.draw_paper_figures import FIGURES, OUT, QA, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=FIGURES, help="Figure numbers in the English paper")
    parser.add_argument("--list", action="store_true", help="Print figure numbers and PDF filenames")
    args = parser.parse_args()
    if args.list:
        for number, (stem, _) in FIGURES.items():
            print(f"{number:>4}  {stem}.pdf")
        return
    if not __debug__:
        parser.error("Run without Python optimization (-O) to enable the data checks")
    for directory in (OUT, QA):
        directory.mkdir(parents=True, exist_ok=True)
    # The original AMEn plotter reads this setting to enable its panel checks.
    os.environ["FIGURE_QA_DIR"] = str(QA)
    numbers = args.only or FIGURES.keys()
    for number in numbers:
        sources.clear()
        _, draw = FIGURES[number]
        draw()
    print(f"Rebuilt {len(numbers)} figure(s) in {OUT}")


if __name__ == "__main__":
    main()
