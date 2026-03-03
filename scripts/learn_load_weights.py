#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Project vector to probability simplex: w_i >= 0, sum(w_i)=1."""
    if v.ndim != 1:
        raise ValueError("expected 1D vector")
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u - (cssv - 1) / (np.arange(n) + 1) > 0)[0]
    if rho.size == 0:
        return np.full(n, 1.0 / n)
    rho = rho[-1]
    theta = (cssv[rho] - 1) / (rho + 1)
    w = np.maximum(v - theta, 0)
    return w


def _zscore_within_record(df: pd.DataFrame, record_col: str, feature_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in feature_cols:
        grp = out.groupby(record_col)[col]
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0, np.nan)
        out[col] = ((out[col] - mean) / std).fillna(0.0)
    return out


def _fit_weights_projected_gd(
    X: np.ndarray,
    y: np.ndarray,
    steps: int,
    lr: float,
) -> np.ndarray:
    n_features = X.shape[1]
    w = np.full(n_features, 1.0 / n_features)
    n = float(X.shape[0])

    for _ in range(steps):
        residual = X @ w - y
        grad = (2.0 / n) * (X.T @ residual)
        w = _project_to_simplex(w - lr * grad)
    return w


def _mse(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    residual = X @ w - y
    return float(np.mean(np.square(residual)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Learn constrained load-feature weights from patch-level training labels.")
    parser.add_argument("--features-csv", required=True, help="CSV with record_id, patch_id, feature columns, and target column")
    parser.add_argument("--config", required=True, help="Pattern config JSON (feature ids are used as columns)")
    parser.add_argument("--target-col", default="empirical_load", help="Target column to fit")
    parser.add_argument("--record-col", default="record_id", help="Record/group column for within-record z-scoring")
    parser.add_argument("--split-col", default="split", help="Optional split column")
    parser.add_argument("--train-value", default="train", help="Value in split column used for training")
    parser.add_argument("--val-value", default="val", help="Value in split column used for validation")
    parser.add_argument("--steps", type=int, default=2000, help="Projected gradient descent steps")
    parser.add_argument("--lr", type=float, default=0.05, help="Learning rate")
    parser.add_argument("--out-json", required=True, help="Output JSON path for learned weights + metrics")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    feature_cols = [f["id"] for f in config["features"]]

    df = pd.read_csv(args.features_csv)

    missing = [c for c in [args.record_col, args.target_col, *feature_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = _zscore_within_record(df, args.record_col, feature_cols)

    if args.split_col in df.columns:
        train_df = df[df[args.split_col] == args.train_value]
        val_df = df[df[args.split_col] == args.val_value]
        if train_df.empty:
            raise ValueError(f"No training rows where {args.split_col}={args.train_value!r}")
    else:
        train_df = df
        val_df = pd.DataFrame(columns=df.columns)

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df[args.target_col].to_numpy(dtype=float)

    w = _fit_weights_projected_gd(X_train, y_train, steps=args.steps, lr=args.lr)

    train_mse = _mse(X_train, y_train, w)
    val_mse = None
    if not val_df.empty:
        X_val = val_df[feature_cols].to_numpy(dtype=float)
        y_val = val_df[args.target_col].to_numpy(dtype=float)
        val_mse = _mse(X_val, y_val, w)

    out = {
        "weight_mode": "learned_from_data",
        "constraints": ["w_i>=0", "sum(w_i)=1"],
        "feature_order": feature_cols,
        "weights": {name: float(val) for name, val in zip(feature_cols, w)},
        "metrics": {
            "train_mse": train_mse,
            "val_mse": val_mse,
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
        },
        "optimizer": {
            "method": "projected_gradient_descent_simplex",
            "steps": args.steps,
            "learning_rate": args.lr,
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved learned weights to {out_path}")


if __name__ == "__main__":
    main()
