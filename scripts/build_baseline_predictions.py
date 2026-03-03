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
    grp = series.groupby(record_index)
    mn = grp.transform("min")
    mx = grp.transform("max")
    return ((series - mn) / (mx - mn).replace(0, np.nan)).fillna(0.0)


def _global_from_patch(df: pd.DataFrame, patch_col: str) -> pd.DataFrame:
    rows = []
    for rid, g in df.groupby("record_id", sort=False):
        vals = g[patch_col].to_numpy(dtype=float)
        k = max(1, int(np.ceil(0.2 * vals.size)))
        idx = np.argpartition(vals, -k)[-k:]
        rows.append({"record_id": rid, "friction_score_0_100": float(np.mean(vals[idx]) * 100.0)})
    return pd.DataFrame(rows)


def _emit_method(df: pd.DataFrame, out_dir: Path, name: str, split: str) -> tuple[str, str]:
    patch_path = out_dir / f"{name}_patch.{split}.csv"
    global_path = out_dir / f"{name}_global.{split}.csv"
    df.to_csv(patch_path, index=False)
    _global_from_patch(df, "load_patch_0_1").to_csv(global_path, index=False)
    return str(patch_path), str(global_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build baseline predictions (equal-weight, learned-linear, center-bias).")
    parser.add_argument("--features-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv")
    parser.add_argument("--config", default="/home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json")
    parser.add_argument("--learned-weights", default="/home/faria-ahmed/BadUI/AdSERP/processed/learned_load_weights.json")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--out-dir", default="/home/faria-ahmed/BadUI/AdSERP/processed/baselines")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.features_csv)
    if args.split != "all" and "split" in df.columns:
        df = df[df["split"] == args.split].copy()
    if df.empty:
        raise ValueError("No rows after split filtering.")

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    feats = [f["id"] for f in cfg["features"]]
    miss = [f for f in feats if f not in df.columns]
    if miss:
        raise ValueError(f"Missing feature columns: {miss}")

    z = _zscore_within_record(df[["record_id", *feats]].copy(), "record_id", feats)

    outputs = []

    # 1) equal-weight
    eq = df[["record_id", "patch_id", "patch_row", "patch_col"]].copy()
    eq["load_patch_0_1"] = _minmax_within_record(z[feats].mean(axis=1), df["record_id"])
    outputs.extend(_emit_method(eq, out_dir, "equal_weight", args.split))

    # 2) learned-linear
    learned_path = Path(args.learned_weights)
    if learned_path.exists():
        lw = json.loads(learned_path.read_text(encoding="utf-8"))
        weights = lw.get("weights", {})
    else:
        weights = {f["id"]: float(f.get("weight", 1.0 / len(feats))) for f in cfg["features"]}
    miss_w = [f for f in feats if f not in weights]
    if miss_w:
        raise ValueError(f"Weights missing features: {miss_w}")
    w = np.array([weights[f] for f in feats], dtype=float)
    ll = df[["record_id", "patch_id", "patch_row", "patch_col"]].copy()
    ll_raw = z[feats].to_numpy(dtype=float) @ w
    ll["load_patch_0_1"] = _minmax_within_record(pd.Series(ll_raw, index=df.index), df["record_id"])
    outputs.extend(_emit_method(ll, out_dir, "learned_linear", args.split))

    # 3) saliency-only baseline (center bias in patch space)
    cb = df[["record_id", "patch_id", "patch_row", "patch_col"]].copy()
    per_rec = []
    for rid, g in cb.groupby("record_id", sort=False):
        rr = g["patch_row"].to_numpy(dtype=float)
        cc = g["patch_col"].to_numpy(dtype=float)
        r0 = float(rr.max()) / 2.0
        c0 = float(cc.max()) / 2.0
        sig_r = max(1.0, float(rr.max()) / 4.0)
        sig_c = max(1.0, float(cc.max()) / 4.0)
        d = ((rr - r0) ** 2) / (2 * sig_r * sig_r) + ((cc - c0) ** 2) / (2 * sig_c * sig_c)
        s = np.exp(-d)
        s = (s - s.min()) / max(1e-12, (s.max() - s.min()))
        tmp = g.copy()
        tmp["load_patch_0_1"] = s
        per_rec.append(tmp)
    cb = pd.concat(per_rec, ignore_index=True)
    outputs.extend(_emit_method(cb, out_dir, "saliency_only", args.split))
    # Backward-compatible alias used by existing methods files.
    outputs.extend(_emit_method(cb, out_dir, "center_bias", args.split))

    # 4) click-density-only baseline (uses raw mouse patch hit density when available).
    click_src = "mouse_hits" if "mouse_hits" in df.columns else "mouse_hesitation_submovement_density"
    click = df[["record_id", "patch_id", "patch_row", "patch_col"]].copy()
    click_vals = _zscore_within_record(df[["record_id", click_src]].copy(), "record_id", [click_src])[click_src]
    click["load_patch_0_1"] = _minmax_within_record(click_vals, df["record_id"])
    outputs.extend(_emit_method(click, out_dir, "click_density_only", args.split))

    # 5) single-best-feature baselines (protocol required).
    single_feature = {
        "split_attention_only": "split_attention_transition_load",
        "pupil_only": "pupil_workload_elevation",
        "mouse_only": "mouse_hesitation_submovement_density",
    }
    for name, feat in single_feature.items():
        one = df[["record_id", "patch_id", "patch_row", "patch_col"]].copy()
        one_vals = _zscore_within_record(df[["record_id", feat]].copy(), "record_id", [feat])[feat]
        one["load_patch_0_1"] = _minmax_within_record(one_vals, df["record_id"])
        outputs.extend(_emit_method(one, out_dir, name, args.split))

    summary = {
        "split": args.split,
        "rows": int(len(df)),
        "records": int(df["record_id"].nunique()),
        "click_density_source": click_src,
        "outputs": outputs,
    }
    (out_dir / f"baseline_summary.{args.split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
