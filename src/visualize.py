"""Load EXIF-oriented images and draw plate annotations."""

from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def load_image(source: Path | BinaryIO) -> np.ndarray:
    """Decode to BGR and apply EXIF orientation once."""
    try:
        with Image.open(source) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Format gambar tidak valid atau ukuran terlalu besar.") from exc


def annotate(image: np.ndarray, plates: list[dict]) -> np.ndarray:
    """Draw boxes and readable labels on a copy."""
    output = image.copy()
    for plate in plates:
        x1, y1, x2, y2 = plate["bbox"]
        cv2.rectangle(output, (x1, y1), (x2 - 1, y2 - 1), (60, 230, 70), 2)
        label = f'{plate["text"] or "Plat"} {plate["detection_confidence"]:.0%}'
        anchor = (x1, max(15, y1 - 5))
        cv2.putText(output, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(output, label, anchor, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return output


def save_image(path: Path, image: np.ndarray) -> None:
    """Encode before writing to support Unicode paths."""
    success, content = cv2.imencode(path.suffix, image)
    if not success:
        raise OSError(f"Gagal menulis gambar {path}")
    path.write_bytes(content.tobytes())
