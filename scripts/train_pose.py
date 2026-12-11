"""Prepare an independently sourced plate dataset and fine-tune YOLO Pose."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

SIZE = 192
CCPD_GROUPS = ("base", "blur", "challenge", "db", "fn", "rotate", "tilt", "weather")


def load_annotations(source: Path) -> dict[str, list[tuple[Path, np.ndarray]]]:
    """Read Iranian normalized corners and Chinese filename corners."""
    iran = []
    with (source / "ir.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = source / "ir" / row["image"]
            if path.is_file():
                iran.append((path, np.array([[float(row[f"x{i}"]), float(row[f"y{i}"])]
                                             for i in range(1, 5)], dtype=np.float32)))
    china = []
    for group in CCPD_GROUPS:
        for path in sorted((source / "ccpd-main" / f"ccpd_{group}").glob("*.jpg")):
            fields = path.stem.split("-")
            if len(fields) != 7:
                continue
            corners = np.array([point.split("&") for point in fields[3].split("_")], dtype=np.float32)
            china.append((path, np.roll(corners, -2, axis=0)))
    if min(len(iran), len(china)) < 20:
        raise ValueError(f"Data latihan tidak lengkap (Iran {len(iran)}, Tiongkok {len(china)}).")
    return {"ir": iran, "cn": china}


def crop_example(path: Path, points: np.ndarray, normalized: bool, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Crop around the hand-annotated plate and letterbox it."""
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Gambar latihan rusak ({path}).")
    height, width = image.shape[:2]
    points = points * [width, height] if normalized else points
    lower, upper = points.min(axis=0), points.max(axis=0)
    padding = (upper - lower) * margin
    x1, y1 = np.maximum(0, np.floor(lower - padding)).astype(int)
    x2, y2 = np.minimum([width, height], np.ceil(upper + padding)).astype(int)
    crop = image[y1:y2, x1:x2]
    scale = (SIZE - 4) / max(crop.shape[:2])
    offset = (np.array([SIZE, SIZE]) - np.array(crop.shape[:2][::-1]) * scale) / 2
    matrix = np.float32([[scale, 0, offset[0]], [0, scale, offset[1]]])
    canvas = cv2.warpAffine(crop, matrix, (SIZE, SIZE), borderValue=(114, 114, 114))
    return canvas, (points - [x1, y1]) * scale + offset


def augment(image: np.ndarray, corners: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Apply rotation, perspective, light variation, rain, blur, and noise."""
    center = SIZE / 2
    affine = cv2.getRotationMatrix2D((center, center), float(rng.uniform(0, 360)), 0.78)
    geometry = np.vstack([affine, [0, 0, 1]])
    square = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
    jitter = rng.uniform(-9, 9, square.shape).astype(np.float32)
    transform = cv2.getPerspectiveTransform(square, square + jitter) @ geometry
    projected = cv2.perspectiveTransform(corners.astype(np.float32)[None], transform)[0]
    frame = cv2.warpPerspective(image, transform, (SIZE, SIZE), borderValue=(114, 114, 114))
    dimmed = frame.astype(np.float32) * rng.uniform(0.35, 1.2)
    frame = np.clip(dimmed + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        streaks = frame.copy()
        for x, y in rng.integers(0, SIZE, size=(50, 2)):
            cv2.line(streaks, (x, y), (x + 2, y + 7), (210, 210, 210), 1)
        frame = cv2.addWeighted(frame, 0.82, streaks, 0.18, 0)
    if rng.random() < 0.35:
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
    return frame, projected


def save_example(root: Path, split: str, name: str, image: np.ndarray, points: np.ndarray) -> bool:
    """Write a YOLO image and ordered pose labels if all corners fit."""
    points = points / SIZE
    if np.any(points < 0) or np.any(points > 1):
        return False
    lower, upper = points.min(axis=0), points.max(axis=0)
    if np.any(upper - lower < 0.02):
        return False
    keypoints = np.column_stack([points, np.full(4, 2)])
    center, extent = (lower + upper) / 2, upper - lower
    values = [*center, *extent, *keypoints.ravel()]
    image_path = root / "images" / split / f"{name}.jpg"
    cv2.imencode(".jpg", image)[1].tofile(image_path)
    (root / "labels" / split / f"{name}.txt").write_text(
        "0 " + " ".join(f"{value:.6f}" for value in values) + "\n", encoding="utf-8",
    )
    return True


def prepare(source: Path, root: Path) -> Path:
    """Split by original photo before augmenting and return the dataset file."""
    rng = np.random.default_rng(42)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (root / kind / split).mkdir(parents=True)
    counts = {}
    for country, entries in load_annotations(source).items():
        validation = set(rng.choice(len(entries), max(5, len(entries) // 5), replace=False))
        counts[country] = {"train_original": 0, "train_augmented": 0, "val": 0}
        for index, (path, points) in enumerate(entries):
            split = "val" if index in validation else "train"
            name = f"{country}_{index:04d}"
            image, corners = crop_example(path, points, country == "ir", float(rng.uniform(0.12, 0.35)))
            saved = save_example(root, split, name, image, corners)
            counts[country]["val" if split == "val" else "train_original"] += saved
            if split == "train":
                frame, projected = augment(image, corners, rng)
                counts[country]["train_augmented"] += save_example(
                    root, split, f"{name}_aug", frame, projected,
                )
    print(json.dumps(counts, indent=2))
    (root / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    dataset = root / "pose.yaml"
    dataset.write_text(
        "path: " + json.dumps(root.resolve().as_posix()) + "\ntrain: images/train\nval: images/val\n"
        "names: [plate]\nkpt_shape: [4, 3]\nflip_idx: [1, 0, 3, 2]\n", encoding="utf-8",
    )
    return dataset


def main() -> None:
    """Fine-tune the supplied checkpoint using the isolated training dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new output directory")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    dataset = prepare(args.source, args.output)
    model = YOLO(str(args.weights), task="pose")
    model.train(
        data=str(dataset.resolve()), epochs=args.epochs, imgsz=SIZE, batch=8, device="cpu", workers=0,
        project=str(args.output.resolve()), name="run", seed=42, freeze=10,
        mosaic=0.0, fliplr=0.0, translate=0.04, scale=0.12, degrees=0.0, plots=False,
    )


if __name__ == "__main__":
    main()
