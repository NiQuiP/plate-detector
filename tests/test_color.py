"""Check color classification with controlled BGR inputs."""

import numpy as np
import pytest

from src.color import classify_color


@pytest.mark.parametrize(("bgr", "label"), [
    ((240, 240, 240), "white"),
    ((30, 30, 30), "black"),
    ((0, 240, 250), "other"),
    ((0, 0, 160), "other"),
])
def test_background_classification(bgr: tuple[int, int, int], label: str) -> None:
    crop = np.full((20, 40, 3), bgr, dtype=np.uint8)
    crop[10, 20] = (110, 110, 110)
    assert classify_color(crop) == label
