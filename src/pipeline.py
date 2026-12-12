"""Plate detection pipeline."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .color import classify_color

from .detector import Box, PlateDetector
from .rectify import segmentation_views, straighten
from .rotation import find_candidates


@dataclass
class PlateImages:
    crop: np.ndarray
    straight: np.ndarray
    stages: dict[str, np.ndarray]


def crop_plate(image: np.ndarray, box: Box) -> np.ndarray:
    """Crop around the plate with 12% padding on each side."""
    x1, y1, x2, y2 = box
    dx, dy = round((x2 - x1) * 0.12), round((y2 - y1) * 0.12)
    return image[max(0, y1 - dy):y2 + dy, max(0, x1 - dx):x2 + dx]


def enhance(crop: np.ndarray) -> np.ndarray:
    """Enlarge short crops and apply CLAHE to the luminance channel."""
    height, width = crop.shape[:2]
    if height < 64:
        crop = cv2.resize(crop, (round(width * 64 / height), 64), interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def process(
    image: np.ndarray, name: str, model: PlateDetector,
    debug: dict[str, np.ndarray] | None = None,
    previews: list[PlateImages] | None = None,
    rectify: Callable[[np.ndarray], np.ndarray] = straighten,
) -> dict:
    """Detect and recognize plates in an EXIF-oriented image."""
    start = perf_counter()
    plates = []
    if debug is not None:
        debug["original"] = image
    for index, candidate in enumerate(find_candidates(image, model, debug), start=1):
        detection = candidate.detection
        crop = crop_plate(candidate.frame, candidate.crop_box)
        stages: dict[str, np.ndarray] = {}
        if rectify is straighten:
            straight = straighten(crop, stages=stages if previews is not None else None)
        else:
            straight = rectify(crop)
        x1, y1, x2, y2 = candidate.crop_box
        tight = candidate.frame[y1:y2, x1:x2]
        reference = tight if straight is crop else straight
        color = classify_color(reference)
        enhanced = enhance(reference)
        variants = {"tight": tight, "crop": crop, "enhanced": enhanced}
        if straight is not crop:
            variants["straight"] = straight
        if color == "black":
            variants["inverted"] = cv2.bitwise_not(enhanced)
        text, confidence = max((model.read(frame) for frame in variants.values()), key=lambda item: item[1])
        if previews is not None:
            if rectify is not straighten:
                stages = segmentation_views(crop)
            stages["Peningkatan kontras CLAHE"] = enhanced
            if "inverted" in variants:
                stages["Inversi untuk plat gelap"] = variants["inverted"]
            previews.append(PlateImages(crop, straight, stages))
        if debug is not None:
            for stage, frame in variants.items():
                debug[f"plate_{index}_{stage}"] = frame
            debug[f"plate_{index}_straight"] = straight
        plates.append(dict(
            bbox=list(detection.bbox), text=text,
            detection_confidence=detection.confidence, ocr_confidence=confidence,
            color=color, rotation_used=detection.angle,
        ))
    return dict(file=name, plates=plates, processing_ms=round((perf_counter() - start) * 1000, 2))
