#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _color_from_value(t: float) -> tuple[int, int, int]:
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


def _zscore(s: pd.Series) -> pd.Series:
    sd = float(s.std())
    if sd <= 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - float(s.mean())) / sd


def _compute_features(record_id: str, root: Path) -> pd.DataFrame:
    grid = pd.read_csv(root / "processed" / "patch_grid.csv")
    agg = pd.read_csv(root / "processed" / "patch_events_agg.csv")
    long_df = pd.read_csv(root / "processed" / "patch_events_long.csv", usecols=["record_id", "modality", "timestamp", "patch_id"])

    grid = grid[grid["record_id"] == record_id].copy()
    if grid.empty:
        raise ValueError(f"No grid rows for {record_id}")

    agg = agg[agg["record_id"] == record_id].copy()
    long_df = long_df[long_df["record_id"] == record_id].copy()

    features = grid[["record_id", "patch_id", "x0_px", "y0_px", "x1_px", "y1_px", "patch_row", "patch_col"]].copy()

    piv = agg.pivot_table(index="patch_id", columns="modality", values="hits", aggfunc="sum", fill_value=0).reset_index()
    if "gaze" not in piv.columns:
        piv["gaze"] = 0.0
    if "mouse" not in piv.columns:
        piv["mouse"] = 0.0
    features = features.merge(piv[["patch_id", "gaze", "mouse"]], on="patch_id", how="left").fillna(0.0)

    # Proxy feature: fixation dwell outlier load from gaze hits.
    features["fixation_dwell_outlier_load"] = np.log1p(features["gaze"])
    # Proxy feature: mouse hesitation/submovement density from mouse hits.
    features["mouse_hesitation_submovement_density"] = np.log1p(features["mouse"])
    # Proxy feature: local inefficiency as combined dispersion of gaze+mouse traffic.
    features["local_path_inefficiency"] = np.log1p(0.65 * features["gaze"] + 0.35 * features["mouse"])
    # Proxy feature: early distractor capture unavailable from this table -> set 0 (will stay neutral).
    features["early_distractor_capture"] = 0.0
    # Proxy feature: pupil unavailable in processed table -> neutral.
    features["pupil_workload_elevation"] = 0.0

    # Transition-derived features from gaze sequence.
    trans_src = {}
    trans_out = {}
    revisit = {}
    split_load = {}

    centers = features.set_index("patch_id")[["patch_row", "patch_col"]].to_dict("index")
    gaze_seq = long_df[long_df["modality"] == "gaze"].sort_values("timestamp")
    patches = gaze_seq["patch_id"].astype(int).tolist()

    seen = set()
    prev = None
    for p in patches:
        if p in seen:
            revisit[p] = revisit.get(p, 0) + 1
        else:
            seen.add(p)
        if prev is not None and prev != p:
            trans_src[(prev, p)] = trans_src.get((prev, p), 0) + 1
            trans_out[prev] = trans_out.get(prev, 0) + 1
            a = centers.get(prev)
            b = centers.get(p)
            if a and b:
                dist = float(np.hypot(a["patch_row"] - b["patch_row"], a["patch_col"] - b["patch_col"]))
                split_load[prev] = split_load.get(prev, 0.0) + dist
                split_load[p] = split_load.get(p, 0.0) + dist
        prev = p

    # regression/revisit
    features["gaze_regression_revisit_pressure"] = features["patch_id"].map(lambda p: float(revisit.get(int(p), 0.0)))
    # split-attention
    features["split_attention_transition_load"] = features["patch_id"].map(lambda p: float(split_load.get(int(p), 0.0)))
    # transition entropy (outgoing)
    out_entropy = {}
    by_src: dict[int, list[int]] = {}
    for (s, _t), c in trans_src.items():
        by_src.setdefault(int(s), []).append(int(c))
    for s, counts in by_src.items():
        arr = np.array(counts, dtype=float)
        probs = arr / arr.sum()
        e = -np.sum(probs * np.log2(probs + 1e-12))
        out_entropy[s] = float(e)
    features["transition_entropy"] = features["patch_id"].map(lambda p: float(out_entropy.get(int(p), 0.0)))

    return features


def _score(features: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    feature_cols = [x["id"] for x in config["features"]]
    weights = {x["id"]: float(x["weight"]) for x in config["features"]}

    for col in feature_cols:
        if col not in features.columns:
            features[col] = 0.0

    for col in feature_cols:
        features[f"{col}_z"] = _zscore(features[col].astype(float))

    features["load_patch_raw"] = 0.0
    for col in feature_cols:
        features["load_patch_raw"] += weights[col] * features[f"{col}_z"]

    lo, hi = float(features["load_patch_raw"].min()), float(features["load_patch_raw"].max())
    if hi > lo:
        features["load_patch_0_1"] = (features["load_patch_raw"] - lo) / (hi - lo)
    else:
        features["load_patch_0_1"] = 0.0

    n = len(features)
    k = max(1, int(np.ceil(0.20 * n)))
    top = features.nlargest(k, "load_patch_0_1")
    friction = float(top["load_patch_0_1"].mean() * 100.0)

    contrib = {}
    total = 0.0
    for col in feature_cols:
        c = float((weights[col] * top[f"{col}_z"].clip(lower=0.0)).sum())
        contrib[col] = c
        total += c
    if total > 1e-12:
        contrib_pct = {k: 100.0 * v / total for k, v in contrib.items()}
    else:
        contrib_pct = {k: 0.0 for k in contrib}

    meta = {
        "global_friction_score_0_100": friction,
        "top_patch_count_used": k,
        "pattern_contribution_percent": contrib_pct,
    }
    return features, meta


def _render(record_id: str, screenshot: Path, scored: pd.DataFrame, meta: dict, out_path: Path) -> None:
    base = Image.open(screenshot).convert("RGBA")
    draw = ImageDraw.Draw(base, "RGBA")
    font = ImageFont.load_default()

    # Build continuous Gaussian heat surface from patch scores (no visible patch blocks).
    density = Image.new("L", base.size, 0)
    ddraw = ImageDraw.Draw(density, "L")
    for _, r in scored.iterrows():
        x0, y0, x1, y1 = float(r["x0_px"]), float(r["y0_px"]), float(r["x1_px"]), float(r["y1_px"])
        t = float(r["load_patch_0_1"])
        val = int(_clamp(255.0 * t, 0.0, 255.0))
        ddraw.rectangle((x0, y0, x1, y1), fill=val)
    density = density.filter(ImageFilter.GaussianBlur(radius=30.0))

    arr = np.asarray(density, dtype=np.float32)
    p99 = float(np.percentile(arr, 99.5)) if arr.size else 1.0
    p99 = max(p99, 1e-6)
    norm = np.clip(arr / p99, 0.0, 1.0)

    rgb = np.zeros((norm.shape[0], norm.shape[1], 3), dtype=np.uint8)
    flat = norm.reshape(-1)
    cols = np.array([_color_from_value(float(v)) for v in flat], dtype=np.uint8)
    rgb[:, :, :] = cols.reshape(norm.shape[0], norm.shape[1], 3)
    alpha = (norm * 190.0).astype(np.uint8)
    overlay = Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")
    base = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(base, "RGBA")

    # Top risky regions with center markers + labels (no patch outlines).
    top5 = scored.nlargest(5, "load_patch_0_1")
    for i, (_, r) in enumerate(top5.iterrows(), start=1):
        x0, y0, x1, y1 = float(r["x0_px"]), float(r["y0_px"]), float(r["x1_px"]), float(r["y1_px"])
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        draw.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=(255, 255, 255, 230), outline=(15, 20, 28, 255), width=1)
        label = f"R{i}: p{int(r['patch_id'])} {r['load_patch_0_1']:.2f}"
        lx, ly = cx + 8, cy - 8
        draw.rectangle((lx, ly, lx + 116, ly + 14), fill=(10, 15, 20, 210))
        draw.text((lx + 2, ly + 1), label, fill=(255, 255, 255, 255), font=font)

    # Report panel on top-right (single image, no collage)
    panel_w, panel_h = 360, 165
    px0 = base.width - panel_w - 16
    py0 = 16
    px1 = base.width - 16
    py1 = py0 + panel_h
    draw.rounded_rectangle((px0, py0, px1, py1), radius=10, fill=(12, 18, 24, 220), outline=(255, 255, 255, 80), width=1)

    friction = meta["global_friction_score_0_100"]
    draw.text((px0 + 10, py0 + 8), f"Predicted Friction: {friction:.1f}/100", fill=(255, 240, 180, 255), font=font)
    draw.text((px0 + 10, py0 + 24), f"record_id: {record_id}", fill=(180, 210, 240, 255), font=font)

    contrib = meta["pattern_contribution_percent"]
    top_patterns = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)[:4]
    y = py0 + 44
    draw.text((px0 + 10, y), "Top Pattern Drivers:", fill=(220, 230, 240, 255), font=font)
    y += 14
    for name, pct in top_patterns:
        short = name.replace("_", " ")
        draw.text((px0 + 10, y), f"- {short[:33]}: {pct:.1f}%", fill=(235, 235, 235, 255), font=font)
        y += 13

    base.convert("RGB").save(out_path, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate single-image prediction-style demo with pattern diagnostics.")
    parser.add_argument("--root", default="/home/faria-ahmed/BadUI/AdSERP")
    parser.add_argument("--record-id", default="p004-b1-t1")
    parser.add_argument("--config", default="/home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json")
    parser.add_argument("--out-dir", default="/home/faria-ahmed/BadUI/AdSERP/demo_output_prediction_style")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    screenshot = root / "extracted" / "full-page-screenshots" / "full-page-screenshots" / f"{args.record_id}.png"
    if not screenshot.exists():
        raise FileNotFoundError(f"Screenshot not found: {screenshot}")

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    feats = _compute_features(args.record_id, root)
    scored, meta = _score(feats, config)

    png_out = out_dir / f"{args.record_id}_prediction_style_overlay.png"
    json_out = out_dir / f"{args.record_id}_prediction_style_report.json"

    _render(args.record_id, screenshot, scored, meta, png_out)
    json_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Generated:\n- {png_out}\n- {json_out}")


if __name__ == "__main__":
    main()
