"""Fetch the original non-commercial evaluation photos referenced by labels.csv."""

import csv
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1] / "data" / "samples"
SOURCE = "https://huggingface.co/datasets/UniqueData/license_plates/resolve/5c1678c/"
COUNTRIES = {"Bahrain", "Ireland", "Norway", "USA"}


def main() -> None:
    """Download source images unchanged under data/samples/unidata."""
    with (ROOT / "labels.csv").open(encoding="utf-8-sig", newline="") as manifest:
        names = {row["file"] for row in csv.DictReader(manifest) if row["file"].startswith("unidata/")}
    for name in sorted(names):
        parts = PurePosixPath(name).parts
        if len(parts) != 3 or parts[1] not in COUNTRIES or not parts[2].removesuffix(".jpg").isdigit():
            raise ValueError(f"Nama sampel tidak valid ({name})")
        path = ROOT.joinpath(*parts)
        if path.is_file():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE + quote("/".join(parts[1:])), timeout=30) as response:
            content = response.read()
        path.write_bytes(content)
        print(name)


if __name__ == "__main__":
    main()
