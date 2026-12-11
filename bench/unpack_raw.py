"""Unpack the committed bench/raw/*.jsonl.gz traces next to themselves, skipping any already present.

uv run python bench/unpack_raw.py
"""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

RAW = Path(__file__).resolve().parent / "raw"


def main() -> None:
    for gz in sorted(RAW.glob("*.jsonl.gz")):
        target = gz.with_suffix("")
        if target.exists():
            continue
        with gzip.open(gz, "rb") as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"unpacked {target.name}")


if __name__ == "__main__":
    main()
