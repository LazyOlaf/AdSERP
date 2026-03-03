#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0:
        return 0.0
    ra = pd.Series(a).rank(method="average").to_numpy(dtype=float)
    rb = pd.Series(b).rank(method="average").to_numpy(dtype=float)
    sa = ra.std()
    sb = rb.std()
    if sa <= 1e-12 or sb <= 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_mean = float(np.mean(y_true))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _ece_regression(y_true_0_100: np.ndarray, y_pred_0_100: np.ndarray, bins: int = 10) -> float:
    # Score calibration error in [0,1] space
    y_true = np.clip(y_true_0_100 / 100.0, 0.0, 1.0)
    y_pred = np.clip(y_pred_0_100 / 100.0, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if i < bins - 1:
            m = (y_pred >= lo) & (y_pred < hi)
        else:
            m = (y_pred >= lo) & (y_pred <= hi)
        k = int(m.sum())
        if k == 0:
            continue
        pred_mean = float(y_pred[m].mean())
        true_mean = float(y_true[m].mean())
        ece += (k / n) * abs(true_mean - pred_mean)
    return float(ece)


def _topk_overlap_per_record(df_true: pd.DataFrame, df_pred: pd.DataFrame, k_pct: float) -> float:
    vals = []
    for rid, gt in df_true.groupby("record_id", sort=False):
        pr = df_pred[df_pred["record_id"] == rid]
        if pr.empty:
            continue
        gtv = gt["load_patch_0_1_true"].to_numpy(dtype=float)
        prv = pr["load_patch_0_1_pred"].to_numpy(dtype=float)
        if gtv.size != prv.size:
            m = gt[["patch_id", "load_patch_0_1_true"]].merge(pr[["patch_id", "load_patch_0_1_pred"]], on="patch_id", how="inner")
            if m.empty:
                continue
            gtv = m["load_patch_0_1_true"].to_numpy(dtype=float)
            prv = m["load_patch_0_1_pred"].to_numpy(dtype=float)
        n = gtv.size
        k = max(1, int(np.ceil(n * k_pct / 100.0)))
        g_idx = set(np.argpartition(gtv, -k)[-k:].tolist())
        p_idx = set(np.argpartition(prv, -k)[-k:].tolist())
        vals.append(len(g_idx & p_idx) / k)
    return float(np.mean(vals)) if vals else 0.0


def _evaluate_method(name: str, gt_patch: pd.DataFrame, gt_global: pd.DataFrame, pred_patch_path: Path, pred_global_path: Path) -> dict:
    pred_patch = pd.read_csv(pred_patch_path)
    pred_global = pd.read_csv(pred_global_path)

    m_patch = gt_patch.merge(pred_patch[["record_id", "patch_id", "load_patch_0_1"]], on=["record_id", "patch_id"], how="inner", suffixes=("_true", "_pred"))
    if "load_patch_0_1_true" not in m_patch.columns:
        # when suffix behavior differs
        m_patch = m_patch.rename(columns={"load_patch_0_1_x": "load_patch_0_1_true", "load_patch_0_1_y": "load_patch_0_1_pred"})
    if "load_patch_0_1_pred" not in m_patch.columns:
        if "load_patch_0_1" in m_patch.columns:
            m_patch = m_patch.rename(columns={"load_patch_0_1": "load_patch_0_1_pred"})
        else:
            raise ValueError("Predicted patch column missing after merge.")

    m_global = gt_global.merge(pred_global[["record_id", "friction_score_0_100"]], on="record_id", how="inner")
    if "friction_score_0_100_true" not in m_global.columns:
        if "friction_score_0_100_x" in m_global.columns and "friction_score_0_100_y" in m_global.columns:
            m_global = m_global.rename(columns={"friction_score_0_100_x": "friction_score_0_100_true", "friction_score_0_100_y": "friction_score_0_100_pred"})
        else:
            raise ValueError("Ground-truth global column missing after merge.")
    if "friction_score_0_100_pred" not in m_global.columns:
        if "friction_score_0_100" in m_global.columns:
            m_global = m_global.rename(columns={"friction_score_0_100": "friction_score_0_100_pred"})
        else:
            raise ValueError("Predicted global column missing after merge.")

    # force numeric and drop any invalid rows defensively
    m_global["friction_score_0_100_true"] = pd.to_numeric(m_global["friction_score_0_100_true"], errors="coerce")
    m_global["friction_score_0_100_pred"] = pd.to_numeric(m_global["friction_score_0_100_pred"], errors="coerce")
    m_global = m_global.dropna(subset=["friction_score_0_100_true", "friction_score_0_100_pred"])

    m_patch["load_patch_0_1_true"] = pd.to_numeric(m_patch["load_patch_0_1_true"], errors="coerce")
    m_patch["load_patch_0_1_pred"] = pd.to_numeric(m_patch["load_patch_0_1_pred"], errors="coerce")
    m_patch = m_patch.dropna(subset=["load_patch_0_1_true", "load_patch_0_1_pred"])

    y_true_g = m_global["friction_score_0_100_true"].to_numpy(dtype=float)
    y_pred_g = m_global["friction_score_0_100_pred"].to_numpy(dtype=float)

    y_true_p = m_patch["load_patch_0_1_true"].to_numpy(dtype=float)
    y_pred_p = m_patch["load_patch_0_1_pred"].to_numpy(dtype=float)

    return {
        "method": name,
        "n_records_global": int(m_global["record_id"].nunique()),
        "n_rows_patch": int(len(m_patch)),
        "global_mae": _mae(y_true_g, y_pred_g),
        "global_r2": _r2(y_true_g, y_pred_g),
        "global_ece": _ece_regression(y_true_g, y_pred_g, bins=10),
        "patch_mae": _mae(y_true_p, y_pred_p),
        "patch_spearman": _spearman(y_true_p, y_pred_p),
        "top5_overlap": _topk_overlap_per_record(
            m_patch[["record_id", "patch_id", "load_patch_0_1_true"]],
            m_patch[["record_id", "patch_id", "load_patch_0_1_pred"]],
            5.0,
        ),
        "top10_overlap": _topk_overlap_per_record(
            m_patch[["record_id", "patch_id", "load_patch_0_1_true"]],
            m_patch[["record_id", "patch_id", "load_patch_0_1_pred"]],
            10.0,
        ),
        "top20_overlap": _topk_overlap_per_record(
            m_patch[["record_id", "patch_id", "load_patch_0_1_true"]],
            m_patch[["record_id", "patch_id", "load_patch_0_1_pred"]],
            20.0,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate load prediction methods on held-out split.")
    parser.add_argument("--features-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv")
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--methods-json", required=True, help="JSON list of methods with patch_csv/global_csv.")
    parser.add_argument("--out-json", default="/home/faria-ahmed/BadUI/AdSERP/processed/evaluation_report.json")
    parser.add_argument("--out-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/evaluation_report.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.features_csv)
    if args.split != "all" and "split" in df.columns:
        df = df[df["split"] == args.split].copy()
    if df.empty:
        raise ValueError("No rows available for selected split.")

    if "load_patch_0_1" in df.columns:
        gt_patch = df[["record_id", "patch_id", "load_patch_0_1"]].copy()
        gt_patch = gt_patch.rename(columns={"load_patch_0_1": "load_patch_0_1_true"})
    elif "empirical_load" in df.columns:
        gt_patch = df[["record_id", "patch_id", "empirical_load"]].copy()
        gt_patch = gt_patch.rename(columns={"empirical_load": "load_patch_0_1_true"})
    else:
        raise ValueError("Ground-truth patch column not found: expected load_patch_0_1 or empirical_load")
    # ground truth global from top-20 patch empirical load
    gt_global_rows = []
    for rid, g in df.groupby("record_id", sort=False):
        vals = g["empirical_load"].to_numpy(dtype=float)
        k = max(1, int(np.ceil(0.2 * vals.size)))
        idx = np.argpartition(vals, -k)[-k:]
        gt_global_rows.append({"record_id": rid, "friction_score_0_100_true": float(np.mean(vals[idx]) * 100.0)})
    gt_global = pd.DataFrame(gt_global_rows)

    methods = json.loads(Path(args.methods_json).read_text(encoding="utf-8"))
    results = []
    for m in methods:
        results.append(
            _evaluate_method(
                name=m["name"],
                gt_patch=gt_patch,
                gt_global=gt_global,
                pred_patch_path=Path(m["patch_csv"]),
                pred_global_path=Path(m["global_csv"]),
            )
        )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"split": args.split, "results": results}, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(args.out_csv, index=False)
    print(json.dumps({"split": args.split, "results_count": len(results), "out_json": str(out_json), "out_csv": args.out_csv}, indent=2))


if __name__ == "__main__":
    main()
