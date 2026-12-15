"""Prepare an isolated Vercel upload containing only runtime files."""

from pathlib import Path
from shutil import copy2

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "outputs" / "vercel"


def main() -> None:
    """Copy the HTTP app and the shared inference pipeline."""
    (TARGET / "src").mkdir(parents=True, exist_ok=True)
    (TARGET / "web").mkdir(parents=True, exist_ok=True)
    copy2(ROOT / "web" / "index.html", TARGET / "web" / "index.html")
    for path in (ROOT / "deployment").iterdir():
        if path.is_file():
            copy2(path, TARGET / path.name)
    for name in ("detector", "pipeline", "rectify", "rotation", "color", "visualize"):
        path = ROOT / "src" / f"{name}.py"
        copy2(path, TARGET / "src" / path.name)
    print(TARGET)


if __name__ == "__main__":
    main()
