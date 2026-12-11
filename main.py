"""Run plate recognition on a photograph or folder."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import mkdtemp

from src.detector import PlateDetector
from src.pipeline import process
from src.pose import PoseRectifier
from src.rectify import straighten
from src.visualize import IMAGE_TYPES, annotate, load_image, save_image


def main() -> int:
    """Run inference and save per-image output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--pose-weights', type=Path, help='Experimental four-corner YOLO checkpoint')
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"Input tidak ditemukan ({args.input})")
    files = (
        sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
        if args.input.is_dir() else [args.input]
    )
    if not files:
        parser.error("Folder tidak berisi gambar yang didukung.")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        rectify = PoseRectifier(args.pose_weights) if args.pose_weights else straighten
    except (OSError, ValueError, ImportError) as exc:
        parser.error(f"Gagal memuat model pose ({exc})")
    model = None
    failed = False
    for path in files:
        try:
            image = load_image(path)
            if model is None:
                model = PlateDetector()
            debug = {} if args.debug else None
            report = process(image, path.name, model, debug=debug, rectify=rectify)
            if debug is not None:
                directory = args.output / "debug" / path.name
                directory.mkdir(parents=True, exist_ok=True)
                run_directory = Path(mkdtemp(prefix='run-', dir=directory))
                for stage, frame in debug.items():
                    save_image(run_directory / f"{stage}.png", frame)
            save_image(args.output / f"{path.name}.annotated.jpg", annotate(image, report["plates"]))
            (args.output / f"{path.name}.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8",
            )
            print(f'{path.name} | {len(report["plates"])} plat | {report["processing_ms"]} ms')
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"{path.name} | {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
