"""HTTP entry point for the Vercel deployment."""

import base64
import logging
import os
from io import BytesIO
from pathlib import Path
from threading import Lock
from urllib.parse import unquote

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool

from src.detector import PlateDetector
from src.pipeline import PlateImages, process
from src.visualize import annotate, load_image

LIMIT = 4 * 1024 * 1024
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
model: PlateDetector | None = None
model_lock = Lock()


def get_model() -> PlateDetector:
    """Reuse the ONNX sessions and cache model downloads in writable storage."""
    global model
    with model_lock:
        if model is None:
            if os.environ.get("VERCEL"):
                from fast_plate_ocr.inference import hub as ocr_hub
                from open_image_models.detection.core import hub as detection_hub

                ocr_hub.MODEL_CACHE_DIR = Path("/tmp/plate-detector/ocr")
                detection_hub.MODEL_CACHE_DIR = Path("/tmp/plate-detector/detector")
            model = PlateDetector()
        return model


def preview(image: np.ndarray, max_side: int) -> str:
    """Return a compact image suitable for the response budget."""
    height, width = image.shape[:2]
    if max(height, width) > max_side:
        scale = max_side / max(height, width)
        image = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    success, buffer = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 82])
    if not success:
        raise RuntimeError("Gagal membuat preview.")
    return "data:image/webp;base64," + base64.b64encode(buffer).decode("ascii")


def recognize(content: bytes, name: str) -> dict:
    """Decode and process the uploaded photo without persisting it."""
    try:
        with Image.open(BytesIO(content)) as image:
            if image.width * image.height > 20_000_000:
                raise ValueError("Resolusi foto melebihi 20 megapiksel.")
        image = load_image(BytesIO(content))
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Foto tidak valid atau melebihi 20 megapiksel.") from exc
    try:
        crops: list[PlateImages] = []
        report = process(image, name, get_model(), previews=crops)
        images = [
            {
                "crop": preview(item.crop, 350),
                "straight": preview(item.straight, 350),
                "stages": [{"label": label, "src": preview(frame, 192)}
                           for label, frame in item.stages.items()],
            }
            for item in crops[:12]
        ]
        return {"report": report, "annotated": preview(annotate(image, report["plates"]), 1280),
                "previews": images}
    except Exception as exc:
        logging.exception("Plate recognition failed")
        raise HTTPException(503, "Deteksi gagal diproses. Coba lagi.") from exc


@app.get("/")
def home() -> FileResponse:
    """Serve the upload page."""
    directory = Path(__file__).resolve().parent
    page = directory / "web" / "index.html"
    if not page.is_file():
        page = directory.parent / "web" / "index.html"
    return FileResponse(page)


@app.get("/health")
def health() -> dict:
    """Report that the HTTP app has loaded."""
    return {"status": "ok"}


@app.post("/detect")
async def detect(request: Request) -> dict:
    """Validate the body size and run inference outside the async event loop."""
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > LIMIT:
            raise HTTPException(413, "Ukuran foto maksimal 4 MB.")
        content.extend(chunk)
    if not content:
        raise HTTPException(400, "Pilih foto terlebih dahulu.")
    name = unquote(request.headers.get("x-filename", "foto"))[:180]
    return await run_in_threadpool(recognize, bytes(content), name)
