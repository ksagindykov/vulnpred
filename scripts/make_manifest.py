#!/usr/bin/env python3
"""Write SHA-256 checksums of all files in the raw snapshot.

Usage: python scripts/make_manifest.py data/raw manifest_raw_2026-11-25.csv
"""
import csv
import hashlib
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "manifest_raw.csv")
    files = sorted(p for p in root.rglob("*") if p.is_file())
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "bytes", "sha256"])
        for p in files:
            w.writerow([p.relative_to(root).as_posix(), p.stat().st_size, sha256(p)])
    print(f"{len(files)} files -> {out}")


if __name__ == "__main__":
    main()
