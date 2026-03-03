#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _colormap(v: np.ndarray) -> np.ndarray:
    """Map normalized [0,1] array to RGB (blue->cyan->yellow->red)."""
    x = np.clip(v, 0.0, 1.0)
    rgb = np.zeros((*x.shape, 3), dtype=np.uint8)

    m1 = x < (1.0 / 3.0)
    m2 = (x >= (1.0 / 3.0)) & (x < (2.0 / 3.0))
    m3 = x >= (2.0 / 3.0)

    if np.any(m1):
        u = (x[m1] * 3.0)
        c0 = np.array([40, 80, 210], dtype=np.float32)
        c1 = np.array([40, 200, 230], dtype=np.float32)
        rgb[m1] = ((1 - u)[:, None] * c0 + u[:, None] * c1).astype(np.uint8)
    if np.any(m2):
        u = ((x[m2] - 1.0 / 3.0) * 3.0)
        c0 = np.array([40, 200, 230], dtype=np.float32)
        c1 = np.array([255, 220, 70], dtype=np.float32)
        rgb[m2] = ((1 - u)[:, None] * c0 + u[:, None] * c1).astype(np.uint8)
    if np.any(m3):
        u = ((x[m3] - 2.0 / 3.0) * 3.0)
        c0 = np.array([255, 220, 70], dtype=np.float32)
        c1 = np.array([235, 50, 50], dtype=np.float32)
        rgb[m3] = ((1 - u)[:, None] * c0 + u[:, None] * c1).astype(np.uint8)
    return rgb


def _load_fixation_points(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["x", "y", "w"])
    df = pd.read_csv(path, usecols=["FPOGX", "FPOGY", "FPOGD"]).dropna()
    if df.empty:
        return pd.DataFrame(columns=["x", "y", "w"])
    dur = df["FPOGD"].astype(float).clip(lower=1.0)
    w = (dur / dur.median()).clip(lower=0.25, upper=3.0)
    return pd.DataFrame({"x": df["FPOGX"].astype(float), "y": df["FPOGY"].astype(float), "w": w})


def _load_mouse_points(path: Path, sample_stride: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not path.exists():
        empty = pd.DataFrame(columns=["x", "y", "w"])
        return empty, empty
    df = pd.read_csv(path, usecols=["xpos", "ypos", "event"]).dropna()
    if df.empty:
        empty = pd.DataFrame(columns=["x", "y", "w"])
        return empty, empty

    events = df["event"].astype(str).str.lower()
    move = df[events == "mousemove"].iloc[::sample_stride].copy()
    click = df[events == "click"].copy()

    move_df = pd.DataFrame({"x": move["xpos"].astype(float), "y": move["ypos"].astype(float), "w": 0.25})
    click_df = pd.DataFrame({"x": click["xpos"].astype(float), "y": click["ypos"].astype(float), "w": 1.0})
    return move_df, click_df


def _paint_points(canvas: Image.Image, points: pd.DataFrame, radius: int) -> None:
    if points.empty:
        return
    draw = ImageDraw.Draw(canvas, "L")
    w, h = canvas.size
    for _, row in points.iterrows():
        x = _clamp(float(row["x"]), 0.0, float(w - 1))
        y = _clamp(float(row["y"]), 0.0, float(h - 1))
        weight = float(row["w"])
        alpha = int(_clamp(255.0 * weight, 10.0, 255.0))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=alpha)


def generate(record_id: str, root: Path, out_dir: Path, blur_radius: float) -> None:
    screenshot = root / "extracted" / "full-page-screenshots" / "full-page-screenshots" / f"{record_id}.png"
    fixation_csv = root / "extracted" / "fixation-data" / "fixation-data" / f"{record_id}.csv"
    mouse_csv = root / "extracted" / "mouse-movement-data" / "mouse-movement-data" / f"{record_id}.csv"

    if not screenshot.exists():
        raise FileNotFoundError(f"Missing screenshot: {screenshot}")

    out_dir.mkdir(parents=True, exist_ok=True)
    base = Image.open(screenshot).convert("RGB")
    w, h = base.size

    gaze = _load_fixation_points(fixation_csv)
    mouse_move, mouse_click = _load_mouse_points(mouse_csv)

    density = Image.new("L", (w, h), 0)
    _paint_points(density, gaze, radius=18)
    _paint_points(density, mouse_move, radius=10)
    _paint_points(density, mouse_click, radius=14)
    density = density.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    arr = np.asarray(density, dtype=np.float32)
    p99 = float(np.percentile(arr, 99.5)) if arr.size else 1.0
    p99 = max(p99, 1e-6)
    norm = np.clip(arr / p99, 0.0, 1.0)

    rgb = _colormap(norm)
    heat_img = Image.fromarray(rgb, mode="RGB")

    alpha = (norm * 190.0).astype(np.uint8)
    overlay_rgba = np.dstack([rgb, alpha])
    overlay = Image.fromarray(overlay_rgba, mode="RGBA")
    composed = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")

    base_out = out_dir / f"{record_id}_webpage.png"
    heat_out = out_dir / f"{record_id}_gaussian_heatmap.png"
    overlay_out = out_dir / f"{record_id}_gaussian_heatmap_overlay.png"

    base.save(base_out, format="PNG", optimize=True)
    heat_img.save(heat_out, format="PNG", optimize=True)
    composed.save(overlay_out, format="PNG", optimize=True)

    print(f"Generated:\n- {base_out}\n- {heat_out}\n- {overlay_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Gaussian-distribution heatmap over webpage screenshot.")
    parser.add_argument("--root", default="/home/faria-ahmed/BadUI/AdSERP")
    parser.add_argument("--record-id", default="p004-b1-t1")
    parser.add_argument("--out-dir", default="/home/faria-ahmed/BadUI/AdSERP/demo_output_gaussian")
    parser.add_argument("--blur-radius", type=float, default=28.0)
    args = parser.parse_args()

    generate(args.record_id, Path(args.root), Path(args.out_dir), args.blur_radius)


if __name__ == "__main__":
    main()

