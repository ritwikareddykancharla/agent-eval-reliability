"""Download the retail and airline domain data of tau2-bench at a pinned commit and verify checksums.

The pip package `tau2` (installed from the v2.0.0 tag, see pyproject.toml) does not ship its data
directory. This script fetches only the twelve files the two domains and the English language pack need into ./data/tau2-v2.0.0/
and refuses to continue if any SHA-256 differs from the value recorded here.

    uv run python bench/fetch_tau2_data.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

TAU2_TAG = "v2.0.0"
TAU2_COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
RAW = f"https://raw.githubusercontent.com/sierra-research/tau2-bench/{TAU2_COMMIT}/data/tau2"
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / f"tau2-{TAU2_TAG}"

FILES: dict[str, str] = {
    # English language pack: tau2 v2 resolves every run through a language pack, even in English.
    "multilingual/en/pack.yaml": "6453ef2c2f06ca34fb0a4f90841780913a2f7af28b680a08be402190876e6435",
    "multilingual/en/retail_metadata_en.json": "357c5ad5768b30a0bdf05a126d5588238034ad206ccb39c688b439e368ce2ac9",
    "multilingual/en/retail_tasks_en.json": "431d7c1ba3554bfcf687509b0bd0c6fab9b7c04edc745dae94d509658f7b5753",
    "multilingual/en/airline_metadata_en.json": "d40cb3ab048cb0818483da9721bbdfb365c193c9cf4b8771094a2c6db5062b2d",
    "domains/retail/db.json": "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    "domains/retail/policy.md": "2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467",
    "domains/retail/tasks.json": "8e03ebce7901bd6218e7a7dc3105faa9324091a68058f7fe61c65262868812e8",
    "domains/retail/split_tasks.json": "ed0580ec52575b63fbf76568af42490da6ee7783ecb4aa81af46961291358f20",
    "domains/airline/db.json": "1af9fea6e03ca7ca15a22bb3fcaf3e351393e3fc9070b6777947da8996f7531b",
    "domains/airline/policy.md": "10dc0525421521208be39cee235bba84a16e2bcba9899eb93d92cd81d2f62fc4",
    "domains/airline/tasks.json": "ccd8ba737b4cc371415af70151187788f728d6108d0916e73bb4317b40542052",
    "domains/airline/split_tasks.json": "b22ced4d9a9850ac9aea31c53bdcb6d6009058140bd9acc7db37c1d36222ba8b",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    for rel, expected in FILES.items():
        dest = DATA_DIR / "tau2" / rel
        if dest.exists() and sha256(dest) == expected:
            print(f"ok      {rel}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{RAW}/{rel}", timeout=120) as resp:  # noqa: S310 (fixed host)
            dest.write_bytes(resp.read())
        got = sha256(dest)
        if got != expected:
            dest.unlink()
            print(f"checksum mismatch for {rel}: {got} != {expected}", file=sys.stderr)
            return 1
        print(f"fetched {rel}")
    print(f"TAU2_DATA_DIR={DATA_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
