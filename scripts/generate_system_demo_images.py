#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _color_from_value(t: float) -> tuple[int, int, int]:
    """Blue -> cyan -> yellow -> red."""
    t = _clamp(t, 0.0, 1.0)
    if t < 1 / 3:
        u = t * 3
        c0, c1 = (40, 80, 210), (40, 200, 230)
    elif t < 2 / 3:
        u = (t - 1 / 3) * 3
        c0, c1 = (40, 200, 230), (255, 220, 70)
    else:
        u = (t - 2 / 3) * 3
        c0, c1 = (255, 220, 70), (235, 50, 50)
    return tuple(int((1 - u) * a + u * b) for a, b in zip(c0, c1))


def _load_fixations(record_id: str, root: Path) -> pd.DataFrame:
    path = root / "extracted" / "fixation-data" / "fixation-data" / f"{record_id}.csv"
    if not path.exists():
        return pd.DataFrame(columns=["FPOGX", "FPOGY", "FPOGD"])
    df = pd.read_csv(path, usecols=["FPOGX", "FPOGY", "FPOGD"])
    return df.dropna()


def _render_behavior_layer(base: Image.Image, record_id: str, root: Path) -> Image.Image:
    out = base.convert("RGBA")
    draw = ImageDraw.Draw(out, "RGBA")
    fix_df = _load_fixations(record_id, root)
    if fix_df.empty:
        return out.convert("RGB")

    # Draw a subset for readability.
    sample = fix_df.head(250)
    for _, row in sample.iterrows():
        x = float(row["FPOGX"])
        y = float(row["FPOGY"])
        dur = float(row.get("FPOGD", 120.0))
        r = int(_clamp(2.0 + dur / 200.0, 2.0, 10.0))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 210, 40, 120), outline=(255, 120, 0, 180))
    return out.convert("RGB")


def _load_patch_scores(record_id: str, root: Path) -> pd.DataFrame:
    grid = pd.read_csv(root / "processed" / "patch_grid.csv")
    agg = pd.read_csv(root / "processed" / "patch_events_agg.csv")

    grid = grid[grid["record_id"] == record_id].copy()
    agg = agg[agg["record_id"] == record_id].copy()
    if grid.empty:
        raise ValueError(f"No patch grid rows for record_id={record_id}")

    piv = (
        agg.pivot_table(index="patch_id", columns="modality", values="hits", aggfunc="sum", fill_value=0)
        .reset_index()
    )
    if "gaze" not in piv.columns:
        piv["gaze"] = 0.0
    if "mouse" not in piv.columns:
        piv["mouse"] = 0.0

    merged = grid.merge(piv[["patch_id", "gaze", "mouse"]], on="patch_id", how="left").fillna(0)
    merged["raw_score"] = 0.6 * np.log1p(merged["gaze"]) + 0.4 * np.log1p(merged["mouse"])
    lo = float(merged["raw_score"].min())
    hi = float(merged["raw_score"].max())
    if hi > lo:
        merged["score_0_1"] = (merged["raw_score"] - lo) / (hi - lo)
    else:
        merged["score_0_1"] = 0.0
    return merged


def _render_patch_layer(base: Image.Image, patch_df: pd.DataFrame, top_n: int = 8) -> Image.Image:
    out = base.convert("RGBA")
    draw = ImageDraw.Draw(out, "RGBA")
    font = ImageFont.load_default()

    for _, row in patch_df.iterrows():
        x0, y0, x1, y1 = float(row["x0_px"]), float(row["y0_px"]), float(row["x1_px"]), float(row["y1_px"])
        t = float(row["score_0_1"])
        color = _color_from_value(t)
        draw.rectangle((x0, y0, x1, y1), fill=(color[0], color[1], color[2], 55), outline=(255, 255, 255, 35), width=1)

    top = patch_df.sort_values("score_0_1", ascending=False).head(top_n)
    for _, row in top.iterrows():
        x0, y0, x1, y1 = float(row["x0_px"]), float(row["y0_px"]), float(row["x1_px"]), float(row["y1_px"])
        txt = f"p{int(row['patch_id'])}:{row['score_0_1']:.2f}"
        draw.rectangle((x0, y0, min(x0 + 78, x1), min(y0 + 14, y1)), fill=(0, 0, 0, 180))
        draw.text((x0 + 2, y0 + 1), txt, fill=(255, 255, 255, 255), font=font)
    return out.convert("RGB")


def _render_final_heatmap(base: Image.Image, patch_df: pd.DataFrame) -> Image.Image:
    out = base.convert("RGBA")
    draw = ImageDraw.Draw(out, "RGBA")
    for _, row in patch_df.iterrows():
        x0, y0, x1, y1 = float(row["x0_px"]), float(row["y0_px"]), float(row["x1_px"]), float(row["y1_px"])
        t = float(row["score_0_1"])
        color = _color_from_value(t)
        alpha = int(20 + 165 * t)
        draw.rectangle((x0, y0, x1, y1), fill=(color[0], color[1], color[2], alpha))
    return out.convert("RGB")


def _add_title(img: Image.Image, title: str) -> Image.Image:
    bar_h = 30
    out = Image.new("RGB", (img.width, img.height + bar_h), (18, 22, 30))
    out.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(out)
    draw.text((10, 8), title, fill=(240, 240, 240), font=ImageFont.load_default())
    return out


def _make_storyboard(images: list[Image.Image], titles: list[str], out_path: Path) -> None:
    titled = [_add_title(img, t) for img, t in zip(images, titles)]
    w, h = titled[0].size
    canvas = Image.new("RGB", (w * 2, h * 2), (10, 12, 16))
    canvas.paste(titled[0], (0, 0))
    canvas.paste(titled[1], (w, 0))
    canvas.paste(titled[2], (0, h))
    canvas.paste(titled[3], (w, h))
    canvas.save(out_path, format="PNG", optimize=True)


def _make_pipeline_diagram(out_path: Path) -> None:
    W, H = 1440, 420
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    boxes = [
        (40, 110, 300, 300, "1) Web UI Screenshot\nInput Layer"),
        (340, 110, 620, 300, "2) Patch Assignment\n+ Gaze/Mouse Mapping"),
        (660, 110, 940, 300, "3) Pattern Features\nx_i per patch"),
        (980, 110, 1260, 300, "4) Learned Scoring\nload_patch, global"),
    ]
    final_box = (1280, 110, 1400, 300, "5) Heatmap\nOutput")

    for x0, y0, x1, y1, text in boxes:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(255, 255, 255), outline=(25, 90, 180), width=3)
        draw.multiline_text((x0 + 14, y0 + 80), text, fill=(28, 35, 45), font=font, spacing=4)
    x0, y0, x1, y1, text = final_box
    draw.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(255, 245, 230), outline=(210, 80, 40), width=3)
    draw.multiline_text((x0 + 10, y0 + 80), text, fill=(40, 40, 40), font=font, spacing=4)

    for sx in [300, 620, 940, 1260]:
        draw.line((sx + 8, 205, sx + 32, 205), fill=(65, 75, 90), width=3)
        draw.polygon([(sx + 32, 205), (sx + 24, 200), (sx + 24, 210)], fill=(65, 75, 90))

    draw.text((40, 35), "AdSERP End-to-End Demo: Web UI -> Behavior Mapping -> Patch Scoring -> Heatmap", fill=(20, 30, 40), font=font)
    draw.text((40, 370), "Global friction score = mean(top 20% patch scores) x 100", fill=(55, 65, 75), font=font)
    img.save(out_path, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demo images for the full WebUI-to-heatmap pipeline.")
    parser.add_argument("--root", default="/home/faria-ahmed/BadUI/AdSERP")
    parser.add_argument("--record-id", default="p004-b1-t1")
    parser.add_argument("--out-dir", default="/home/faria-ahmed/BadUI/AdSERP/demo_output")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    screenshot_path = root / "extracted" / "full-page-screenshots" / "full-page-screenshots" / f"{args.record_id}.png"
    if not screenshot_path.exists():
        raise FileNotFoundError(f"Missing screenshot: {screenshot_path}")
    base = Image.open(screenshot_path).convert("RGB")

    behavior = _render_behavior_layer(base, args.record_id, root)
    patch_df = _load_patch_scores(args.record_id, root)
    patch_layer = _render_patch_layer(base, patch_df)
    final_heatmap = _render_final_heatmap(base, patch_df)

    p1 = out_dir / f"{args.record_id}_01_input_ui.png"
    p2 = out_dir / f"{args.record_id}_02_behavior_layer.png"
    p3 = out_dir / f"{args.record_id}_03_patch_scoring_layer.png"
    p4 = out_dir / f"{args.record_id}_04_final_heatmap.png"
    p5 = out_dir / f"{args.record_id}_storyboard.png"
    p6 = out_dir / "system_pipeline_diagram.png"

    base.save(p1, format="PNG", optimize=True)
    behavior.save(p2, format="PNG", optimize=True)
    patch_layer.save(p3, format="PNG", optimize=True)
    final_heatmap.save(p4, format="PNG", optimize=True)
    _make_storyboard(
        [base, behavior, patch_layer, final_heatmap],
        ["Input Web UI", "Behavior Layer (Fixation Overlay)", "Patch Scoring Layer", "Final Heatmap Output"],
        p5,
    )
    _make_pipeline_diagram(p6)

    print(f"Generated demo files in: {out_dir}")
    print(f"- {p1.name}")
    print(f"- {p2.name}")
    print(f"- {p3.name}")
    print(f"- {p4.name}")
    print(f"- {p5.name}")
    print(f"- {p6.name}")


if __name__ == "__main__":
    main()

