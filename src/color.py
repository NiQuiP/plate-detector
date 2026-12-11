"""Estimate the plate background from the center of the crop."""

import cv2
import numpy as np


def classify_color(crop: np.ndarray) -> str:
    """Classify a BGR plate as white, black, or other using HSV medians."""
    height, width = crop.shape[:2]
    dx, dy = width // 5, height // 5
    center = crop[dy:height - dy, dx:width - dx]
    _, saturation, value = np.median(cv2.cvtColor(center, cv2.COLOR_BGR2HSV), axis=(0, 1))
    if saturation >= 70:
        return "other"
    if value <= 85:
        return "black"
    if value >= 155:
        return "white"
    return "other"
