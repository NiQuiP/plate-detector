"""Evaluate plate detection and OCR against a labeled image manifest."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detector import Box, PlateDetector
from src.pipeline import PlateImages, process
from src.pose import PoseRectifier
from src.rectify import straighten
from src.rotation import iou
from src.visualize import load_image

BOX_FIELDS = ("x1", "y1", "x2", "y2")
GROUPS = ("color", "angle", "country")


@dataclass
class Label:
    box: Box | None
    text: str
    color: str
    angle: str
    country: str


def read_labels(path: Path) -> dict[str, list[Label]]:
    """Read one row per plate, or a boxless row for a negative image."""
    files = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"file", "text", *BOX_FIELDS, *GROUPS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Kolom CSV wajib: {', '.join(sorted(required))}")
        for row in reader:
            try:
                name = row["file"].strip()
                values = [row[field].strip() for field in BOX_FIELDS]
                box = tuple(map(int, values)) if any(values) else None
                if not name or (box and not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])):
                    raise ValueError("Nama file atau kotak tidak valid.")
                text = row["text"].strip()
                if box is None and text:
                    raise ValueError("Baris tanpa kotak harus memiliki teks kosong.")
                files[name].append(Label(box, text, *(row[group].strip() or "unknown" for group in GROUPS)))
            except (AttributeError, ValueError) as exc:
                raise ValueError(f"CSV baris {reader.line_num}: {exc}") from exc
    if not files:
        raise ValueError("CSV tidak berisi label.")
    for name, labels in files.items():
        if len(labels) > 1 and any(label.box is None for label in labels):
            raise ValueError(f"Baris tanpa plat harus menjadi satu-satunya baris untuk {name}.")
    return dict(files)


def edit_distance(expected: str, predicted: str) -> int:
    """Count character insertions, deletions, and substitutions."""
    previous = list(range(len(predicted) + 1))
    for i, left in enumerate(expected, start=1):
        current = [i]
        for j, right in enumerate(predicted, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def normalize(text: str) -> str:
    """Ignore whitespace, hyphens, and letter case for registration comparison."""
    return "".join(text.upper().replace("-", "").split())


def ratio(numerator: int, denominator: int) -> float | None:
    """Keep undefined metrics distinct from zero."""
    return numerator / denominator if denominator else None


@dataclass
class Score:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    readable: int = 0
    matched_readable: int = 0
    exact: int = 0
    errors: int = 0
    characters: int = 0

    def record_label(self, label: Label, prediction: dict | None) -> None:
        """Count a ground-truth plate and any matched prediction."""
        self.fn += prediction is None
        self.tp += prediction is not None
        expected = normalize(label.text)
        if not expected or not expected.isascii() or not expected.isalnum():
            return
        self.readable += 1
        if prediction is None:
            return
        self.matched_readable += 1
        predicted = normalize(prediction["text"])
        self.exact += predicted == expected
        self.errors += edit_distance(expected, predicted)
        self.characters += len(expected)

    def summary(self) -> dict:
        """Return metrics and their denominators."""
        return {
            **vars(self),
            "precision": ratio(self.tp, self.tp + self.fp),
            "recall": ratio(self.tp, self.tp + self.fn),
            "ocr_exact_match": ratio(self.exact, self.matched_readable),
            "ocr_character_accuracy": ratio(max(0, self.characters - self.errors), self.characters),
            "end_to_end_exact_match": ratio(self.exact, self.readable),
        }


def match(labels: list[Label], predictions: list[dict]) -> dict[int, int]:
    """Match each plate at most once, highest IoU first, with a 0.5 threshold."""
    edges = sorted(
        (iou(label.box, tuple(pred["bbox"])), i, j)
        for i, label in enumerate(labels) if label.box is not None
        for j, pred in enumerate(predictions)
    )
    links: dict[int, int] = {}
    used: set[int] = set()
    for overlap, i, j in reversed(edges):
        if overlap < 0.5:
            break
        if i not in links and j not in used:
            links[i] = j
            used.add(j)
    return links


def evaluate(
    files: dict[str, list[Label]], folder: Path, model: PlateDetector,
    rectify: Callable[[np.ndarray], np.ndarray] = straighten,
) -> dict:
    """Evaluate all labeled images and include individual failure cases."""
    total = Score()
    groups = {field: defaultdict(Score) for field in GROUPS}
    failures = []
    straight_times = []
    rectified_plates = 0
    first_image = next(iter(files))
    process(load_image(folder / first_image), first_image, model, rectify=rectify)
    for name, labels in files.items():
        image = load_image(folder / name)
        for label in labels:
            if label.box and (label.box[2] > image.shape[1] or label.box[3] > image.shape[0]):
                raise ValueError(f"Kotak label di luar gambar {name}: {label.box}")
        debug = {}
        previews: list[PlateImages] = []
        report = process(image, name, model, debug=debug, previews=previews, rectify=rectify)
        rectified_plates += sum(item.straight is not item.crop for item in previews)
        if "rotation_90" not in debug:
            straight_times.append(report["processing_ms"])
        predictions = report["plates"]
        links = match(labels, predictions)
        for index, label in enumerate(labels):
            if label.box is None:
                continue
            prediction = predictions[links[index]] if index in links else None
            total.record_label(label, prediction)
            for field in GROUPS:
                groups[field][getattr(label, field)].record_label(label, prediction)
            if prediction is None:
                failures.append(dict(file=name, kind="miss", bbox=label.box, expected=label.text))
            elif (expected := normalize(label.text)).isascii() and expected.isalnum() and (
                expected != normalize(prediction["text"])
            ):
                failures.append(dict(file=name, kind="ocr", expected=label.text, actual=prediction["text"]))
        for index, prediction in enumerate(predictions):
            if index in links.values():
                continue
            total.fp += 1
            groups["color"][prediction["color"]].fp += 1
            for field in ("angle", "country"):
                values = {getattr(label, field) for label in labels}
                groups[field][next(iter(values)) if len(values) == 1 else "unknown"].fp += 1
            failures.append(dict(file=name, kind="false_positive", bbox=prediction["bbox"], text=prediction["text"]))
    return {
        "images": len(files),
        "rectified_plates": rectified_plates,
        "overall": total.summary(),
        "by": {field: {name: score.summary() for name, score in entries.items()} for field, entries in groups.items()},
        "no_rotation_images": len(straight_times),
        "no_rotation_median_ms": median(straight_times) if straight_times else None,
        "no_rotation_max_ms": max(straight_times, default=None),
        "failures": failures,
    }


def main() -> int:
    """Print an evaluation report and optionally save it as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("data/samples/labels.csv"))
    parser.add_argument("--images", type=Path, help="Default: folder containing the CSV")
    parser.add_argument("--output", type=Path)
    parser.add_argument('--pose-weights', type=Path, help='Experimental four-corner YOLO checkpoint')
    args = parser.parse_args()
    try:
        files = read_labels(args.labels)
        rectify = PoseRectifier(args.pose_weights) if args.pose_weights else straighten
        result = evaluate(files, args.images or args.labels.parent, PlateDetector(), rectify)
        content = json.dumps(result, indent=2, ensure_ascii=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content + "\n", encoding="utf-8")
        print(content)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
