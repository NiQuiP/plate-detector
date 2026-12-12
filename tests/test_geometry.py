"""Geometry tests for rotation and rectification."""

import numpy as np
import pytest

from src.detector import Detection
from src.rectify import segmentation_views, straighten
from src.rotation import Candidate, map_box, nms, rotate


@pytest.mark.parametrize("angle", [90, 180, 270])
def test_quarter_turn_maps_box_to_original(angle: int) -> None:
    image = np.zeros((60, 100, 3), dtype=np.uint8)
    image[10:20, 30:50] = 255
    turned, matrix = rotate(image, angle)
    ys, xs = np.where(turned[:, :, 0] == 255)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    assert turned.shape[:2] == ((60, 100) if angle == 180 else (100, 60))
    assert map_box(box, matrix, image.shape) == (30, 10, 50, 20)


def test_nms_prefers_strongest_overlapping_candidate() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    weak = Candidate(Detection((3, 0, 23, 10), 0.5), image, (3, 0, 23, 10))
    strong = Candidate(Detection((0, 0, 20, 10), 0.9), image, (0, 0, 20, 10))
    other = Candidate(Detection((30, 0, 50, 10), 0.7), image, (30, 0, 50, 10))
    assert nms([weak, strong, other]) == [strong, other]


def test_rectification_falls_back_on_uniform_input() -> None:
    image = np.zeros((40, 100, 3), dtype=np.uint8)
    assert straighten(image) is image


def test_rectification_exposes_the_maps_used_for_contours() -> None:
    image = np.zeros((40, 100, 3), dtype=np.uint8)
    image[6:35, 8:91] = 230
    stages = {}
    result = straighten(image, stages=stages)
    expected = segmentation_views(image)

    assert list(stages) == [
        "Grayscale", "Gaussian blur", "Threshold adaptif",
        "Tepi Canny gabungan", "Morphological closing",
    ]
    assert all(np.array_equal(stages[name], frame) for name, frame in expected.items())
    assert np.array_equal(result, straighten(image))


def test_small_crop_exposes_grayscale_without_thresholding() -> None:
    image = np.zeros((8, 20, 3), dtype=np.uint8)
    stages = {}
    assert straighten(image, stages=stages) is image
    assert list(stages) == ["Grayscale"]



def test_oblique_mapping_uses_all_corners_and_clips() -> None:
    cosine = np.sqrt(3) / 2
    forward = np.array([[cosine, 0.5, 0], [-0.5, cosine, 25]])
    assert map_box((10, 10, 20, 20), forward, (100, 100, 3)) == (11, 0, 25, 6)
