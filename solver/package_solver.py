"""Build the small, solver-only ZIP from an explicit list of public files."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "solver" / "tt_sdgmres.zip"
FILES = (
    "LICENSE", "pyproject.toml", "tests/test_tt_sdgmres.py",
    "tt_sdgmres/README.md", "tt_sdgmres/__init__.py", "tt_sdgmres/example.py",
    "tt_sdgmres/_solver.py", "tt_sdgmres/_tt.py", "tt_sdgmres/_sketch.py",
    "tt_sdgmres/_select.py", "tt_sdgmres/_round.py",
)


def main():
    with ZipFile(ARCHIVE, "w") as z:
        for name in FILES:
            entry = ZipInfo("tt-sdgmres/" + name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, (ROOT / name).read_bytes(), compress_type=ZIP_DEFLATED)
    print(f"Packed {len(FILES)} files into {ARCHIVE.name}.")


if __name__ == "__main__":
    main()
