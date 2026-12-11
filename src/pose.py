"""Experimental YOLO keypoint rectification."""

from pathlib import Path

import numpy as np

from .rectify import warp_quad


class PoseRectifier:
    """Warp a plate crop using four predicted corners."""

    def __init__(self, weights: Path) -> None:
        if not weights.is_file():
            raise FileNotFoundError(weights)
        import torch
        from ultralytics import YOLO

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.model = YOLO(str(weights), task="pose")

    def __call__(self, crop: np.ndarray) -> np.ndarray:
        """Use the strongest plausible pose or keep the input crop."""
        result = self.model.predict(
            crop, imgsz=192, rect=False, device="cpu", conf=0.3, max_det=1, verbose=False,
        )[0]
        keypoints = result.keypoints
        if keypoints is None or not len(keypoints):
            return crop
        if keypoints.conf is not None and float(keypoints.conf[0].min()) < 0.35:
            return crop
        points = keypoints.xy[0].cpu().numpy()
        if points.shape != (4, 2):
            return crop
        warped = warp_quad(crop, points, ordered=True)
        return crop if warped is None else warped
