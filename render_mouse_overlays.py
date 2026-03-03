#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw


def _to_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def render_overlays(
    screenshots_dir: Path,
    mouse_dir: Path,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    screenshot_paths = sorted(screenshots_dir.glob("*.png"))
    summary = {
        "screenshots_total": len(screenshot_paths),
        "rendered": 0,
        "missing_mouse_csv": 0,
        "empty_paths": 0,
    }

    for image_path in screenshot_paths:
        record_id = image_path.stem
        csv_path = mouse_dir / f"{record_id}.csv"
        if not csv_path.exists():
            summary["missing_mouse_csv"] += 1
            continue

        with image_path.open("rb") as f:
            base = Image.open(f).convert("RGBA")

        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay, "RGBA")

        moves: list[tuple[float, float]] = []
        clicks: list[tuple[float, float]] = []

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                event = (row.get("event") or "").strip().lower()
                x = _to_float(row.get("xpos", ""))
                y = _to_float(row.get("ypos", ""))
                if x is None or y is None:
                    continue
                x = _clamp(x, 0, base.width - 1)
                y = _clamp(y, 0, base.height - 1)
                if event == "mousemove":
                    moves.append((x, y))
                elif event == "click":
                    clicks.append((x, y))

        if len(moves) < 2 and not clicks:
            summary["empty_paths"] += 1
            continue

        if len(moves) >= 2:
            draw.line(moves, fill=(69, 131, 255, 120), width=2, joint="curve")
            sx, sy = moves[0]
            ex, ey = moves[-1]
            draw.ellipse((sx - 3, sy - 3, sx + 3, sy + 3), fill=(0, 200, 110, 230))
            draw.ellipse((ex - 3, ey - 3, ex + 3, ey + 3), fill=(235, 80, 80, 230))

        for cx, cy in clicks:
            draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), outline=(255, 40, 40, 255), width=2)

        composed = Image.alpha_composite(base, overlay).convert("RGB")
        composed.save(out_dir / image_path.name, format="PNG", optimize=True)
        summary["rendered"] += 1

    return summary


def main() -> None:
    root = Path("/home/faria-ahmed/BadUI/AdSERP")
    screenshots_dir = root / "extracted" / "full-page-screenshots" / "full-page-screenshots"
    mouse_dir = root / "extracted" / "mouse-movement-data" / "mouse-movement-data"
    out_dir = root / "mouse_overlays"

    summary = render_overlays(screenshots_dir, mouse_dir, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
