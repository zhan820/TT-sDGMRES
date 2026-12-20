"""Restore optional numerical arrays from downloaded GitHub release assets.

Run from any directory with Python 3.9 or newer. No experiment runs and no
tensor is deserialized. No network connection or third-party library is needed.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def digest(fp):
    h = hashlib.sha256()
    for block in iter(lambda: fp.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def verify(path, info):
    with path.open("rb") as fp:
        if path.stat().st_size != int(info["bytes"]) or digest(fp) != info["sha256"]:
            raise ValueError(f"Size or checksum mismatch for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="Directory containing any of the listed ZIPs")
    parser.add_argument("--dest", type=Path, default=ROOT, help="Output tree, default is this repository")
    parser.add_argument("--check-only", action="store_true", help="Verify downloaded archives without writing")
    parser.add_argument("--all", action="store_true", help="Require all listed archives")
    args = parser.parse_args()
    target = args.dest.resolve()
    archives = {r["archive"]: r for r in rows("archives.csv")}
    files = rows("arrays.csv")
    found = [k for k in archives if (args.archives / k).is_file()]
    if not found or (args.all and len(found) != len(archives)):
        parser.error(f"Found {len(found)} of {len(archives)} archives in {args.archives}")
    added = skipped = 0
    for name in found:
        path = args.archives / name
        verify(path, archives[name])
        records = [r for r in files if r["archive"] == name]
        with ZipFile(path) as z:
            if set(z.namelist()) != {r["member"] for r in records}:
                raise ValueError(f"Unexpected contents of {name}")
            if args.check_only:
                continue
            for r in records:
                dst = target / r["path"]
                if target not in dst.resolve().parents or dst.is_symlink():
                    raise ValueError(f"Invalid destination {dst}")
                if dst.exists():
                    verify(dst, r)
                    skipped += 1
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(r["member"]) as src, dst.open("xb") as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
                verify(dst, r)
                added += 1
    print(f"Verified {len(found)} archives. Restored {added} files. Matched {skipped} existing files.")


if __name__ == "__main__":
    main()
