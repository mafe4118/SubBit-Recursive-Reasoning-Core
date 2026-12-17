"""Package src/, scripts/, tests/, and pyproject.toml into littlebit_kaggle_bundle.zip."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_ZIP = ROOT / "littlebit_kaggle_bundle.zip"
INCLUDE_DIRS = ("src", "scripts", "tests", "benchmarks")
INCLUDE_FILES = ("pyproject.toml",)


def main() -> None:
    count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in INCLUDE_FILES:
            p = ROOT / fname
            if p.exists():
                zf.write(p, arcname=fname)
                count += 1
        for dname in INCLUDE_DIRS:
            dpath = ROOT / dname
            if not dpath.exists():
                continue
            for p in sorted(dpath.rglob("*")):
                if "__pycache__" in p.parts or p.suffix == ".pyc" or "results" in p.parts:
                    continue
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(ROOT)))
                    count += 1

    size_kb = OUT_ZIP.stat().st_size / 1024.0
    print(f"Created {OUT_ZIP} ({count} files, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
