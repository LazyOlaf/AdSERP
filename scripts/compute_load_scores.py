#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _zscore_within_record(df: pd.DataFrame, record_col: str, feature_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in feature_cols:
        grp = out.groupby(record_col)[col]
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0, np.nan)
        out[col] = ((out[col] - mean) / std).fillna(0.0)
    return out


def _minmax_within_record(series: pd.Series, record_index: pd.Series) -> pd.Series:
    grouped = series.groupby(record_index)
    min_v = grouped.transform("min")
    max_v = grouped.transform("max")
    denom = (max_v - min_v).replace(0, np.nan)
    return ((series - min_v) / denom).fillna(0.0)


def _topk_mean(values: np.ndarray, topk_percent: float) -> float:
    if values.size == 0:
        return 0.0
    k = max(1, int(np.ceil(values.size * topk_percent / 100.0)))
    topk = np.partition(values, -k)[-k:]
    return float(np.mean(topk))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute patch heatmap load and global friction score.")
    parser.add_argument("--features-csv", required=True, help="CSV with record_id, patch_id, and feature columns")
    parser.add_argument("--config", required=True, help="Pattern config JSON")
    parser.add_argument("--weights-json", required=True, help="Learned weights JSON output from learn_load_weights.py")
    parser.add_argument("--record-col", default="record_id")
    parser.add_argument("--patch-col", default="patch_id")
    parser.add_argument("--topk-percent", type=float, default=20.0)
    parser.add_argument("--out-patch-csv", required=True)
    parser.add_argument("--out-global-csv", required=True)
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    learned = json.loads(Path(args.weights_json).read_text(encoding="utf-8"))

    feature_cols = [f["id"] for f in config["features"]]
    weights = learned.get("weights", {})
    missing_w = [c for c in feature_cols if c not in weights]
    if missing_w:
        raise ValueError(f"Weights missing for features: {missing_w}")

    df = pd.read_csv(args.features_csv)
    missing_cols = [c for c in [args.record_col, args.patch_col, *feature_cols] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = _zscore_within_record(df, args.record_col, feature_cols)

    w = np.array([weights[c] for c in feature_cols], dtype=float)
    X = df[feature_cols].to_numpy(dtype=float)
    df["load_patch_raw"] = X @ w
    df["load_patch_0_1"] = _minmax_within_record(df["load_patch_raw"], df[args.record_col])

    global_rows = []
    for record_id, grp in df.groupby(args.record_col, sort=False):
        raw = _topk_mean(grp["load_patch_0_1"].to_numpy(dtype=float), args.topk_percent)
        global_rows.append(
            {
                args.record_col: record_id,
                "friction_global_raw": raw,
                "friction_score_0_100": float(100.0 * raw),
                "topk_percent": float(args.topk_percent),
            }
        )

    patch_out = Path(args.out_patch_csv)
    patch_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(patch_out, index=False)

    global_out = Path(args.out_global_csv)
    global_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(global_rows).to_csv(global_out, index=False)

    print(f"Saved patch scores to {patch_out}")
    print(f"Saved global scores to {global_out}")


if __name__ == "__main__":
    main()
