"""Perspective correction for a cropped plate."""

import cv2
import numpy as np


def segmentation_views(crop: np.ndarray) -> dict[str, np.ndarray]:
    """Build the intermediate maps used for plate contour detection."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    views = {"Grayscale": gray}
    size = min(gray.shape)
    if size < 12:
        return views
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    block = min(31, (size // 2) * 2 - 1)
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 5,
    )
    edges = cv2.bitwise_or(cv2.Canny(blurred, 50, 150), cv2.Canny(binary, 50, 150))
    views.update({
        "Gaussian blur": blurred,
        "Threshold adaptif": binary,
        "Tepi Canny gabungan": edges,
        "Morphological closing": cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)),
    })
    return views


def straighten(crop: np.ndarray, *, stages: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Warp a plausible plate quadrilateral and optionally return its preprocessing maps."""
    height, width = crop.shape[:2]
    views = segmentation_views(crop)
    if stages is not None:
        stages.update(views)
    edges = views.get("Morphological closing")
    if edges is None:
        return crop
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour) / (height * width)
        if area < 0.22:
            break
        quad = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if area > 0.95 or len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        warped = warp_quad(crop, quad.reshape(4, 2))
        if warped is not None:
            return warped
    return crop


def warp_quad(
    crop: np.ndarray, points: np.ndarray, *, ordered: bool = False,
) -> np.ndarray | None:
    """Order corners and warp only if the resulting dimensions are plausible."""
    if not ordered:
        by_height = points[np.argsort(points[:, 1])]
        tl, tr = sorted(by_height[:2], key=lambda p: p[0])
        bl, br = sorted(by_height[2:], key=lambda p: p[0])
        points = np.array([tl, tr, br, bl])
    source = points.astype(np.float32)
    tl, tr, br, bl = source
    if not cv2.isContourConvex(source):
        return None
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    width, height = round(max(top, bottom)), round(max(left, right))
    if min(top, bottom, left, right) < 6 or not 1.0 <= width / height <= 7.5:
        return None
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    transform = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(crop, transform, (width, height))
