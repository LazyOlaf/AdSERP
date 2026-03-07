#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


RECORD_RE = re.compile(r"^p(?P<pid>\d+)-")
FAMILY_RE = re.compile(r"-b(?P<block>\d+)-t(?P<trial>\d+)$")


def _parse_pid(record_id: str) -> int:
    m = RECORD_RE.match(record_id)
    if not m:
        return abs(hash(record_id)) % 10_000
    return int(m.group("pid"))


def _split_from_pid(pid: int) -> str:
    bucket = pid % 20
    if bucket < 14:
        return "train"
    if bucket < 17:
        return "val"
    return "test"


def _template_family(record_id: str) -> str:
    m = FAMILY_RE.search(record_id)
    if m:
        return f"b{int(m.group('block')):02d}_t{int(m.group('trial')):02d}"
    return f"rid_{record_id}"


def _split_from_family(family: str) -> str:
    # Stable hash bucket assignment for 70/15/15 family holdout.
    h = hashlib.sha256(family.encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) % 20
    if bucket < 14:
        return "train"
    if bucket < 17:
        return "val"
    return "test"


def _zscore_within_record(df: pd.DataFrame, record_col: str, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        grp = out.groupby(record_col)[c]
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0, np.nan)
        out[c] = ((out[c] - mean) / std).fillna(0.0)
    return out


def _minmax_within_record(series: pd.Series, record_index: pd.Series) -> pd.Series:
    grp = series.groupby(record_index)
    mn = grp.transform("min")
    mx = grp.transform("max")
    return ((series - mn) / (mx - mn).replace(0, np.nan)).fillna(0.0)


def _load_record_meta(patch_grid: pd.DataFrame, split_mode: str) -> pd.DataFrame:
    meta = (
        patch_grid.groupby("record_id", as_index=False)
        .agg(
            patch_cols=("patch_cols", "max"),
            patch_rows=("patch_rows", "max"),
            width_px=("x1_px", "max"),
            height_px=("y1_px", "max"),
        )
        .copy()
    )
    meta["pid"] = meta["record_id"].map(_parse_pid)
    meta["template_family"] = meta["record_id"].map(_template_family)
    if split_mode == "pid":
        meta["split"] = meta["pid"].map(_split_from_pid)
    else:
        meta["split"] = meta["template_family"].map(_split_from_family)
    return meta


def _behavior_related_pairs_from_seq(seq: np.ndarray) -> set[tuple[int, int]]:
    trans_counts: dict[tuple[int, int], int] = {}
    for a, b in zip(seq[:-1], seq[1:]):
        a_i = int(a)
        b_i = int(b)
        if a_i == b_i:
            continue
        key = (a_i, b_i)
        trans_counts[key] = trans_counts.get(key, 0) + 1
    related_pairs: set[tuple[int, int]] = set()
    for (a_i, b_i), c_ab in trans_counts.items():
        c_ba = trans_counts.get((b_i, a_i), 0)
        if c_ab > 0 and c_ba > 0:
            related_pairs.add((a_i, b_i))
            related_pairs.add((b_i, a_i))
    return related_pairs


def _load_content_related_pairs(path: Path) -> dict[str, set[tuple[int, int]]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    need = {"record_id", "patch_a", "patch_b"}
    if not need.issubset(set(df.columns)):
        raise ValueError(f"Content relations CSV missing required columns: {sorted(need)}")
    out: dict[str, set[tuple[int, int]]] = {}
    for row in df.itertuples(index=False):
        rid = str(getattr(row, "record_id"))
        a = int(getattr(row, "patch_a"))
        b = int(getattr(row, "patch_b"))
        out.setdefault(rid, set()).add((a, b))
        out.setdefault(rid, set()).add((b, a))
    return out


def _compute_transition_features(
    long_gaze: pd.DataFrame,
    patch_centers: pd.DataFrame,
    relation_source: str,
    content_related_pairs: dict[str, set[tuple[int, int]]] | None = None,
) -> pd.DataFrame:
    """From gaze sequences, compute split-attention, non-related-loop revisits, and transition entropy."""
    center_map = patch_centers.set_index(["record_id", "patch_id"])[["patch_row", "patch_col"]]
    rows = []

    for rid, grp in long_gaze.groupby("record_id", sort=False):
        g = grp.sort_values("timestamp")
        seq = g["patch_id"].astype(int).to_numpy()
        if seq.size == 0:
            continue

        if relation_source == "content":
            related_pairs = (content_related_pairs or {}).get(str(rid), set())
        else:
            related_pairs = _behavior_related_pairs_from_seq(seq)

        seen = set()
        revisit = {}
        out_counts: dict[int, dict[int, int]] = {}
        split_load = {}
        history: list[int] = []

        prev = None
        for p in seq:
            jump_dist = 0.0
            if prev is not None and prev != p:
                try:
                    a = center_map.loc[(rid, prev)]
                    b = center_map.loc[(rid, p)]
                    jump_dist = float(
                        np.hypot(float(a["patch_row"]) - float(b["patch_row"]), float(a["patch_col"]) - float(b["patch_col"]))
                    )
                except KeyError:
                    jump_dist = 0.0

            if p in seen:
                # Exclude short closed loops only when the loop is over related patches:
                # A-B-A or A-B-C-A with bidirectional transition evidence.
                looped_revisit = False
                if len(history) >= 2 and history[-2] == p:
                    b = int(history[-1])
                    a = int(p)
                    looped_revisit = (a, b) in related_pairs
                elif len(history) >= 3 and history[-3] == p:
                    a = int(p)
                    b = int(history[-2])
                    c = int(history[-1])
                    looped_revisit = ((a, b) in related_pairs and (b, c) in related_pairs) or (
                        (a, c) in related_pairs and (c, b) in related_pairs
                    )
                if not looped_revisit:
                    revisit[p] = revisit.get(p, 0) + 1
            else:
                seen.add(p)
            if prev is not None and prev != p:
                d = out_counts.setdefault(prev, {})
                d[p] = d.get(p, 0) + 1
                split_load[prev] = split_load.get(prev, 0.0) + jump_dist
                split_load[p] = split_load.get(p, 0.0) + jump_dist
            prev = p
            history.append(int(p))

        # outgoing entropy per source patch
        out_entropy = {}
        for src, dst_counts in out_counts.items():
            arr = np.array(list(dst_counts.values()), dtype=float)
            probs = arr / arr.sum()
            out_entropy[src] = float(-np.sum(probs * np.log2(probs + 1e-12)))

        patch_ids = pd.unique(seq)
        for p in patch_ids:
            rows.append(
                {
                    "record_id": rid,
                    "patch_id": int(p),
                    "split_attention_transition_load": float(split_load.get(int(p), 0.0)),
                    "gaze_regression_revisit_pressure": float(revisit.get(int(p), 0.0)),
                    "transition_entropy": float(out_entropy.get(int(p), 0.0)),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["record_id", "patch_id", "split_attention_transition_load", "gaze_regression_revisit_pressure", "transition_entropy"])
    return pd.DataFrame(rows)


def _compute_early_distractor(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rid, grp in long_df.groupby("record_id", sort=False):
        g = grp.sort_values("timestamp")
        if g.empty:
            continue
        t0 = float(g["timestamp"].iloc[0])
        t1 = float(g["timestamp"].iloc[-1])
        cutoff = t0 + 0.15 * (t1 - t0) if t1 > t0 else t0
        early = g[g["timestamp"] <= cutoff]
        if early.empty:
            continue
        cnt = early.groupby("patch_id").size()
        top_q = cnt.quantile(0.85)
        # proxy: patches heavily occupied early are more likely early-capture candidates
        signal = (cnt >= top_q).astype(float) * cnt.astype(float)
        for patch_id, val in signal.items():
            rows.append({"record_id": rid, "patch_id": int(patch_id), "early_distractor_capture": float(val)})
    if not rows:
        return pd.DataFrame(columns=["record_id", "patch_id", "early_distractor_capture"])
    return pd.DataFrame(rows)


def _compute_mouse_features(long_mouse: pd.DataFrame, patch_centers: pd.DataFrame) -> pd.DataFrame:
    center_map = patch_centers.set_index(["record_id", "patch_id"])[["patch_row", "patch_col"]]
    rows = []
    for rid, grp in long_mouse.groupby("record_id", sort=False):
        g = grp.sort_values("timestamp")
        seq = g["patch_id"].astype(int).to_numpy()
        if seq.size == 0:
            continue
        counts = g.groupby("patch_id").size().astype(float)
        rev = {}
        path = {}
        prev = None
        first_ts = float(g["timestamp"].iloc[0])
        first_seen_ts = {}
        for ts, p in zip(g["timestamp"].to_numpy(dtype=float), seq):
            if p not in first_seen_ts:
                first_seen_ts[p] = ts
            if prev is not None and prev == p:
                rev[p] = rev.get(p, 0) + 1
            if prev is not None and prev != p:
                dist = 0.0
                try:
                    a = center_map.loc[(rid, prev)]
                    b = center_map.loc[(rid, p)]
                    dist = float(np.hypot(float(a["patch_row"]) - float(b["patch_row"]), float(a["patch_col"]) - float(b["patch_col"])))
                except KeyError:
                    dist = 0.0
                path[p] = path.get(p, 0.0) + dist
                path[prev] = path.get(prev, 0.0) + dist
            prev = p

        for p in pd.unique(seq):
            p = int(p)
            hesitation = max(0.0, float(first_seen_ts.get(p, first_ts)) - first_ts)
            rows.append(
                {
                    "record_id": rid,
                    "patch_id": p,
                    "mouse_hesitation_submovement_density": float(np.log1p(counts.get(p, 0.0) + rev.get(p, 0.0)) + 0.0001 * hesitation),
                    "local_path_inefficiency": float(path.get(p, 0.0) / max(1.0, counts.get(p, 1.0))),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["record_id", "patch_id", "mouse_hesitation_submovement_density", "local_path_inefficiency"])
    return pd.DataFrame(rows)


def _read_fixation_feature(root: Path, record_meta: pd.DataFrame) -> pd.DataFrame:
    out_rows = []
    fix_dir = root / "extracted" / "fixation-data" / "fixation-data"
    meta_map = record_meta.set_index("record_id")[["patch_cols", "patch_rows", "width_px", "height_px"]]
    for rid, m in meta_map.iterrows():
        path = fix_dir / f"{rid}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=["FPOGX", "FPOGY", "FPOGD"]).dropna()
        if df.empty:
            continue
        w = max(float(m["width_px"]), 1.0)
        h = max(float(m["height_px"]), 1.0)
        cols = int(m["patch_cols"])
        rows = int(m["patch_rows"])
        x = np.clip(df["FPOGX"].to_numpy(dtype=float), 0.0, w - 1)
        y = np.clip(df["FPOGY"].to_numpy(dtype=float), 0.0, h - 1)
        pcol = np.minimum((x / w * cols).astype(int), cols - 1)
        prow = np.minimum((y / h * rows).astype(int), rows - 1)
        pid = prow * cols + pcol
        dur = df["FPOGD"].to_numpy(dtype=float).clip(min=0.0)
        g = pd.DataFrame({"patch_id": pid, "dur": dur}).groupby("patch_id", as_index=False)["dur"].sum()
        # Use long-fixation weighted dwell proxy.
        g["fixation_dwell_outlier_load"] = np.log1p(g["dur"])
        g["record_id"] = rid
        out_rows.append(g[["record_id", "patch_id", "fixation_dwell_outlier_load"]])
    if not out_rows:
        return pd.DataFrame(columns=["record_id", "patch_id", "fixation_dwell_outlier_load"])
    return pd.concat(out_rows, ignore_index=True)


def _read_pupil_feature(root: Path, record_meta: pd.DataFrame, gaze_hits: pd.DataFrame) -> pd.DataFrame:
    """Compute trial-level pupil elevation and distribute to patches by gaze share."""
    pupil_dir = root / "extracted" / "pupil-data" / "pupil-data"
    rec_rows = []
    for rid in record_meta["record_id"].tolist():
        path = pupil_dir / f"{rid}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, usecols=["LPD", "RPD"]).dropna()
        if df.empty:
            continue
        pupil = (df["LPD"].astype(float) + df["RPD"].astype(float)) / 2.0
        n = len(pupil)
        b = max(1, int(0.1 * n))
        baseline = float(pupil.iloc[:b].mean())
        elev = float((pupil - baseline).mean())
        rec_rows.append({"record_id": rid, "pupil_elev": elev})
    if not rec_rows:
        return pd.DataFrame(columns=["record_id", "patch_id", "pupil_workload_elevation"])
    rec = pd.DataFrame(rec_rows)
    merged = gaze_hits.merge(rec, on="record_id", how="left").fillna({"pupil_elev": 0.0})
    total = merged.groupby("record_id")["gaze_hits"].transform("sum").replace(0, np.nan)
    merged["pupil_workload_elevation"] = (merged["gaze_hits"] / total).fillna(0.0) * merged["pupil_elev"]
    return merged[["record_id", "patch_id", "pupil_workload_elevation"]]


def build_labels(
    root: Path,
    out_csv: Path,
    config_path: Path,
    limit_records: int | None,
    split_mode: str,
    relation_source: str,
    content_relations_csv: Path | None,
) -> dict:
    patch_grid = pd.read_csv(root / "processed" / "patch_grid.csv")
    patch_agg = pd.read_csv(root / "processed" / "patch_events_agg.csv")
    long_df = pd.read_csv(
        root / "processed" / "patch_events_long.csv",
        usecols=["record_id", "modality", "timestamp", "patch_id", "patch_row", "patch_col"],
    )

    record_meta = _load_record_meta(patch_grid, split_mode=split_mode)
    if limit_records is not None and limit_records > 0:
        keep = set(record_meta["record_id"].head(limit_records).tolist())
        patch_grid = patch_grid[patch_grid["record_id"].isin(keep)].copy()
        patch_agg = patch_agg[patch_agg["record_id"].isin(keep)].copy()
        long_df = long_df[long_df["record_id"].isin(keep)].copy()
        record_meta = record_meta[record_meta["record_id"].isin(keep)].copy()

    base = patch_grid[["record_id", "patch_id", "patch_row", "patch_col"]].copy()
    base = base.merge(record_meta[["record_id", "pid", "template_family", "split"]], on="record_id", how="left")

    # gaze/mouse hit tables
    gaze_hits = (
        patch_agg[patch_agg["modality"] == "gaze"][["record_id", "patch_id", "hits"]]
        .rename(columns={"hits": "gaze_hits"})
        .copy()
    )
    mouse_hits = (
        patch_agg[patch_agg["modality"] == "mouse"][["record_id", "patch_id", "hits"]]
        .rename(columns={"hits": "mouse_hits"})
        .copy()
    )
    base = base.merge(gaze_hits, on=["record_id", "patch_id"], how="left").merge(mouse_hits, on=["record_id", "patch_id"], how="left")
    base[["gaze_hits", "mouse_hits"]] = base[["gaze_hits", "mouse_hits"]].fillna(0.0)

    patch_centers = patch_grid[["record_id", "patch_id", "patch_row", "patch_col"]].drop_duplicates()
    long_gaze = long_df[long_df["modality"] == "gaze"].copy()
    long_mouse = long_df[long_df["modality"] == "mouse"].copy()

    content_related_pairs: dict[str, set[tuple[int, int]]] | None = None
    if relation_source == "content":
        if content_relations_csv is None:
            raise ValueError("relation_source=content requires --content-relations-csv")
        content_related_pairs = _load_content_related_pairs(content_relations_csv)
    trans = _compute_transition_features(
        long_gaze,
        patch_centers,
        relation_source=relation_source,
        content_related_pairs=content_related_pairs,
    )
    early = _compute_early_distractor(long_df)
    mouse_feat = _compute_mouse_features(long_mouse, patch_centers)
    fix_feat = _read_fixation_feature(root, record_meta)
    pupil_feat = _read_pupil_feature(root, record_meta, base[["record_id", "patch_id", "gaze_hits"]].copy())

    # Merge engineered features.
    merged = base.merge(trans, on=["record_id", "patch_id"], how="left")
    merged = merged.merge(mouse_feat, on=["record_id", "patch_id"], how="left")
    merged = merged.merge(fix_feat, on=["record_id", "patch_id"], how="left")
    merged = merged.merge(pupil_feat, on=["record_id", "patch_id"], how="left")
    merged = merged.merge(early, on=["record_id", "patch_id"], how="left")

    # Fill missing
    feat_cols = [
        "split_attention_transition_load",
        "gaze_regression_revisit_pressure",
        "pupil_workload_elevation",
        "mouse_hesitation_submovement_density",
        "local_path_inefficiency",
        "fixation_dwell_outlier_load",
        "transition_entropy",
        "early_distractor_capture",
    ]
    for c in feat_cols:
        if c not in merged.columns:
            merged[c] = 0.0
    merged[feat_cols] = merged[feat_cols].fillna(0.0)

    # Behavior-derived empirical load target from primitives (non-circular with feature-combination baselines).
    primitive_cols = ["gaze_hits", "mouse_hits", "fixation_dwell_outlier_load", "pupil_workload_elevation", "transition_entropy"]
    for c in primitive_cols:
        if c not in merged.columns:
            merged[c] = 0.0
    prim = _zscore_within_record(merged[["record_id", *primitive_cols]].copy(), "record_id", primitive_cols)
    gaze_z = prim["gaze_hits"]
    mouse_z = prim["mouse_hits"]
    fix_z = prim["fixation_dwell_outlier_load"]
    pupil_z = prim["pupil_workload_elevation"]
    route_z = prim["transition_entropy"]
    conflict = (gaze_z - mouse_z).abs()
    merged["empirical_load_raw"] = (
        0.38 * gaze_z
        + 0.28 * mouse_z
        + 0.16 * fix_z
        + 0.06 * pupil_z
        + 0.08 * conflict
        + 0.04 * route_z
    )
    merged["empirical_load"] = _minmax_within_record(merged["empirical_load_raw"], merged["record_id"])

    # Keep feature order aligned with config.
    config = json.loads(config_path.read_text(encoding="utf-8"))
    cfg_feats = [f["id"] for f in config["features"]]
    for f in cfg_feats:
        if f not in merged.columns:
            merged[f] = 0.0

    keep_cols = [
        "record_id",
        "pid",
        "template_family",
        "split",
        "patch_id",
        "patch_row",
        "patch_col",
        "gaze_hits",
        "mouse_hits",
        *cfg_feats,
        "empirical_load",
        "empirical_load_raw",
    ]
    out = merged[keep_cols].copy()
    out.to_csv(out_csv, index=False)

    digest = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    fam = out[["template_family", "split"]].drop_duplicates()
    summary = {
        "rows": int(len(out)),
        "records": int(out["record_id"].nunique()),
        "template_families": int(fam["template_family"].nunique()),
        "split_mode": split_mode,
        "train_rows": int((out["split"] == "train").sum()),
        "val_rows": int((out["split"] == "val").sum()),
        "test_rows": int((out["split"] == "test").sum()),
        "train_families": int((fam["split"] == "train").sum()),
        "val_families": int((fam["split"] == "val").sum()),
        "test_families": int((fam["split"] == "test").sum()),
        "empirical_target_mode": "behavior_primitives_v2",
        "revisit_relation_source": relation_source,
        "content_relations_csv": str(content_relations_csv) if content_relations_csv else None,
        "output_csv": str(out_csv),
        "sha256": digest,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build training_labels_patch_load.csv from AdSERP processed + extracted files.")
    parser.add_argument("--root", default="/home/faria-ahmed/BadUI/AdSERP")
    parser.add_argument("--config", default="/home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json")
    parser.add_argument("--out-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv")
    parser.add_argument("--out-summary", default="/home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.summary.json")
    parser.add_argument("--split-mode", default="template", choices=["template", "pid"], help="Data split strategy. 'template' is protocol-aligned.")
    parser.add_argument(
        "--relation-source",
        default="behavior",
        choices=["behavior", "content"],
        help="How to define related patch loops when filtering revisit pressure.",
    )
    parser.add_argument(
        "--content-relations-csv",
        default="/home/faria-ahmed/BadUI/AdSERP/processed/content_patch_relations.csv",
        help="CSV with columns: record_id,patch_a,patch_b (used when --relation-source content).",
    )
    parser.add_argument("--limit-records", type=int, default=0, help="Optional: process first N records for smoke test.")
    args = parser.parse_args()

    root = Path(args.root)
    out_csv = Path(args.out_csv)
    out_summary = Path(args.out_summary)
    limit = args.limit_records if args.limit_records > 0 else None

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rel_csv = Path(args.content_relations_csv) if args.relation_source == "content" else None
    summary = build_labels(
        root,
        out_csv,
        Path(args.config),
        limit,
        split_mode=args.split_mode,
        relation_source=args.relation_source,
        content_relations_csv=rel_csv,
    )
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
