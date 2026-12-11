"""Rotation recovery and duplicate suppression."""

from dataclasses import dataclass
from math import ceil, floor

import cv2
import numpy as np

from .detector import Box, Detection, PlateDetector

ANGLES = (90, 180, 270, 15, -15, 30, -30)


@dataclass(frozen=True)
class Candidate:
    detection: Detection
    frame: np.ndarray
    crop_box: Box


def rotate(image: np.ndarray, angle: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotate without clipping and return the forward transform for box edges."""
    height, width = image.shape[:2]
    center = np.array([width / 2, height / 2])
    transform = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
    bounds = np.abs(transform[:, :2]) @ [width, height]
    size = np.ceil(np.round(bounds, 10)).astype(int)
    transform[:, 2] += size / 2 - center
    pixels = transform.copy()
    pixels[:, 2] += transform[:, :2] @ [0.5, 0.5] - 0.5
    return cv2.warpAffine(image, pixels, tuple(size)), transform


def map_box(box: Box, transform: np.ndarray, shape: tuple[int, ...]) -> Box:
    """Return the clipped envelope of all four inverse-transformed corners."""
    x1, y1, x2, y2 = box
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)
    inverse = cv2.invertAffineTransform(transform)
    points = np.round(corners @ inverse[:, :2].T + inverse[:, 2], 9)
    lower = np.maximum(0, np.minimum(points.min(axis=0), [shape[1], shape[0]]))
    upper = np.maximum(0, np.minimum(points.max(axis=0), [shape[1], shape[0]]))
    return floor(lower[0]), floor(lower[1]), ceil(upper[0]), ceil(upper[1])


def iou(a: Box, b: Box) -> float:
    """Measure intersection over union for half-open boxes."""
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap *= max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union else 0.0


def nms(candidates: list[Candidate], threshold: float = 0.4) -> list[Candidate]:
    """Keep the strongest detection among overlapping candidates."""
    kept: list[Candidate] = []
    for candidate in sorted(candidates, key=lambda item: -item.detection.confidence):
        if all(iou(candidate.detection.bbox, item.detection.bbox) < threshold for item in kept):
            kept.append(candidate)
    return kept


def find_candidates(
    image: np.ndarray, model: PlateDetector, debug: dict[str, np.ndarray] | None = None,
) -> list[Candidate]:
    """Try alternate orientations when the initial detections are weak or absent."""
    candidates = [Candidate(item, image, item.bbox) for item in model.detect(image)]
    if not candidates or min(item.detection.confidence for item in candidates) < 0.65:
        for angle in ANGLES:
            frame, transform = rotate(image, angle)
            if debug is not None:
                debug[f"rotation_{angle}"] = frame
            for item in model.detect(frame):
                box = map_box(item.bbox, transform, image.shape)
                area = (box[2] - box[0]) * (box[3] - box[1])
                if 0 < area < 0.9 * image.shape[0] * image.shape[1]:
                    candidates.append(Candidate(Detection(box, item.confidence, angle), frame, item.bbox))
    return nms(candidates)
