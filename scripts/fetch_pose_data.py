"""Download the pinned, separate training inputs for the pose experiment."""

import argparse
import csv
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from random import Random
from urllib.request import urlopen
from zipfile import ZipFile

IR = "https://huggingface.co/datasets/mahdilotfi/IR-LPR-corners/resolve/3117d36/"
CCPD = "https://codeload.github.com/1gubigu/ccpd/zip/7a61f4ea777da73c96e125ddd72d063b77219b1a"


def fetch(url: str, destination: Path) -> None:
    """Write downloads atomically so a failed attempt can be retried."""
    if destination.is_file():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    with urlopen(url, timeout=45) as source, part.open("wb") as target:
        shutil.copyfileobj(source, target)
    part.replace(destination)


def fetch_iran(root: Path) -> None:
    """Download a seeded subset of day and night photos with annotations."""
    annotations = root / "ir.csv"
    fetch(IR + "annotations.csv", annotations)
    with annotations.open(encoding="utf-8-sig", newline="") as stream:
        names = [row["image"] for row in csv.DictReader(stream)]
    rng = Random(42)
    selected = rng.sample([name for name in names if name.startswith("day")], 50)
    selected += rng.sample([name for name in names if name.startswith("night")], 22)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda name: fetch(IR + "images/" + name, root / "ir" / name), selected))


def fetch_china(root: Path) -> None:
    """Copy only the image entries from the pinned CCPD subset archive."""
    archive = root / "ccpd.zip"
    fetch(CCPD, archive)
    with ZipFile(archive) as zip_file:
        for item in zip_file.infolist():
            parts = PurePosixPath(item.filename).parts
            if len(parts) != 3 or not parts[1].startswith("ccpd_") or not parts[2].endswith(".jpg"):
                continue
            destination = root / "ccpd-main" / parts[1] / parts[2]
            if destination.is_file():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(zip_file.read(item))


def main() -> None:
    """Fetch training photos and the initial Ultralytics checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/pose-sources"))
    args = parser.parse_args()
    fetch_iran(args.output)
    fetch_china(args.output)
    fetch(
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt",
        args.output / "yolo26n-pose.pt",
    )


if __name__ == "__main__":
    main()
