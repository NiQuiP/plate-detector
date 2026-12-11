"""FastALPR model adapter."""

from dataclasses import dataclass
from statistics import mean

import numpy as np
from fast_alpr import ALPR

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Detection:
    bbox: Box
    confidence: float
    angle: int = 0


class PlateDetector:
    """Load and reuse the CPU detection and recognition models."""

    def __init__(self) -> None:
        self.model = ALPR(
            detector_model="yolo-v9-t-384-license-plate-end2end",
            detector_providers=["CPUExecutionProvider"],
            ocr_model="cct-xs-v2-global-model",
            ocr_device="cpu",
        )

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect plates in a BGR image."""
        height, width = image.shape[:2]
        detections = []
        for result in self.model.detector.predict(image):
            box = result.bounding_box
            x1, y1 = max(0, box.x1), max(0, box.y1)
            x2, y2 = min(width, box.x2), min(height, box.y2)
            if x1 < x2 and y1 < y2:
                detections.append(Detection((x1, y1, x2, y2), float(result.confidence)))
        return detections

    def read(self, crop: np.ndarray) -> tuple[str, float]:
        """Return text and mean character confidence."""
        result = self.model.ocr.predict(crop)
        if result is None or not result.text:
            return "", 0.0
        score = result.confidence
        if isinstance(score, list):
            characters = score[:len(result.text)]
            score = mean(characters) if characters else 0.0
        return result.text, float(score)
