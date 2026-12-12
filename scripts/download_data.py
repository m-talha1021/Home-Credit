"""Optional Kaggle download helper.

The competition rules require you to accept the terms on Kaggle first.  This
script only wraps the Kaggle CLI; it does not bypass authentication.

Usage
-----
    python scripts/download_data.py --dest data
    python scripts/download_data.py --dest data --competition home-credit-default-risk

Requires:
    pip install kaggle
    ~/.kaggle/kaggle.json  (Linux/macOS) or %USERPROFILE%\\.kaggle\\kaggle.json (Windows)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

RAW_FILES = (
    "application_train.csv",
    "application_test.csv",
    "HomeCredit_columns_description.csv",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Home Credit data from Kaggle")
    parser.add_argument("--dest", type=Path, default=Path("data"), help="Target folder")
    parser.add_argument("--competition", default="home-credit-default-risk")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / f).exists() for f in RAW_FILES) and not args.force:
        print(f"Data already present in {dest}; nothing to do.")
        return 0

    if shutil.which("kaggle") is None:
        print("Kaggle CLI not found. Install it with: python -m pip install kaggle", file=sys.stderr)
        return 1

    zip_path = dest / f"{args.competition}.zip"
    print(f"Downloading {args.competition} to {dest} ...")
    subprocess.run(
        ["kaggle", "competitions", "download", "-c", args.competition, "-p", str(dest)],
        check=True,
    )
    if not zip_path.exists():
        # The CLI may name the archive differently.
        candidates = list(dest.glob("*.zip"))
        if not candidates:
            print("Download finished but no zip was found.", file=sys.stderr)
            return 1
        zip_path = candidates[0]

    print(f"Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)

    # The competition zip contains many tables; keep the application files.
    for name in RAW_FILES:
        src = dest / name
        if not src.exists():
            matches = list(dest.rglob(name))
            if matches:
                shutil.copy2(matches[0], src)
    missing = [f for f in RAW_FILES if not (dest / f).exists()]
    if missing:
        print(f"Warning: missing expected files: {missing}", file=sys.stderr)
        return 1
    print(f"Ready: {dest} contains {', '.join(RAW_FILES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
