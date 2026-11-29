"""Render the operator shell (--ui v2) from synthetic state into docs/img/shell_*.png.

    .venv\\Scripts\\python scripts\\render_ui_snapshots.py

No camera, robot or simulator needed: the state comes from src/ui/demo.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from ui.demo import demo  # noqa: E402

SHOTS = (
    ("shell_operate", "ok", "OPERATE"),
    ("shell_operate_halted", "halted", "OPERATE"),
    ("shell_operate_lost", "lost", "OPERATE"),
    ("shell_telemetry", "ok", "TELEMETRY"),
    ("shell_analytics", "ok", "ANALYTICS"),
    ("shell_log", "halted", "LOG"),
    ("shell_connections", "ok", "CONNECTIONS"),
)


def main(out=ROOT / "docs" / "img"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, state, view in SHOTS:
        shell, image, live = demo(state, view)
        cv2.imwrite(str(out / f"{name}.png"), shell.render(image, live))
        print(out / f"{name}.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
