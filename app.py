"""Interactive plate recognition."""

import hashlib
import json

import streamlit as st

from src.detector import PlateDetector
from src.pipeline import PlateImages, process
from src.visualize import IMAGE_TYPES, annotate, load_image


@st.cache_resource
def get_model() -> PlateDetector:
    """Reuse the CPU models across uploads."""
    return PlateDetector()


def main() -> None:
    """Render the upload form and detection results."""
    st.set_page_config(page_title="Deteksi Plat Nomor", layout="wide")
    st.title("Deteksi Plat Nomor")
    upload = st.file_uploader("Unggah foto kendaraan", type=sorted(ext[1:] for ext in IMAGE_TYPES))
    if upload is None:
        return
    key = (upload.name, hashlib.sha256(upload.getbuffer()).hexdigest())
    cached = st.session_state.get("plate_result")
    if cached is None or cached[0] != key:
        try:
            with st.spinner("Mendeteksi dan membaca plat..."):
                image = load_image(upload)
                previews: list[PlateImages] = []
                report = process(image, upload.name, get_model(), previews=previews)
                cached = (key, annotate(image, report["plates"]), report, previews)
                st.session_state["plate_result"] = cached
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(f"Gagal memproses foto. {exc}")
            return
    _, annotated, report, previews = cached
    st.image(annotated, channels="BGR")
    st.caption(f'{len(previews)} plat terdeteksi dalam {report["processing_ms"]:.0f} ms')
    if not previews:
        st.info("Tidak ada plat terdeteksi pada foto ini.")
    for number, (plate, preview) in enumerate(zip(report["plates"], previews), start=1):
        st.subheader(plate["text"] or f"Plat {number} tidak terbaca")
        st.caption(
            f'Warna {plate["color"]} · Deteksi {plate["detection_confidence"]:.1%} · '
            f'OCR {plate["ocr_confidence"]:.1%} · Rotasi {plate["rotation_used"]}°'
        )
        original, straight = st.columns(2)
        original.image(preview.crop, channels="BGR", caption="Crop")
        straight.image(preview.straight, channels="BGR", caption="Koreksi perspektif")
        with st.expander("Tahapan segmentasi dan OCR", expanded=True):
            columns = st.columns(3)
            for index, (label, frame) in enumerate(preview.stages.items()):
                if frame.ndim == 2:
                    columns[index % 3].image(frame, caption=label)
                else:
                    columns[index % 3].image(frame, channels="BGR", caption=label)
    st.download_button(
        "Unduh JSON", json.dumps(report, indent=2, ensure_ascii=False),
        file_name=f"{upload.name}.json", mime="application/json",
    )


if __name__ == "__main__":
    main()
