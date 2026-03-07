#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def _patch_feature(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    if arr.size == 0:
        return np.zeros(8, dtype=np.float32)
    mean_rgb = arr.mean(axis=(0, 1))
    std_rgb = arr.std(axis=(0, 1))

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    gx = np.abs(np.diff(gray, axis=1)).mean() if gray.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(gray, axis=0)).mean() if gray.shape[0] > 1 else 0.0
    edge = float(0.5 * (gx + gy))
    textness = float(gx / (gy + 1e-6))
    return np.array([*mean_rgb.tolist(), *std_rgb.tolist(), edge, textness], dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _norm_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().lower())
    return s


def _ocr_text(img: Image.Image, enabled: bool) -> str:
    if not enabled:
        return ""
    if shutil.which("tesseract") is None:
        return ""
    try:
        import pytesseract  # type: ignore
    except Exception:
        return ""
    try:
        txt = pytesseract.image_to_string(img, config="--psm 6")
        return _norm_text(txt)
    except Exception:
        return ""


def _hash_embed(text: str, dim: int = 256) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    if not text:
        return v
    t = f" {text} "
    for i in range(len(t) - 2):
        tri = t[i : i + 3]
        h = hash(tri) % dim
        v[h] += 1.0
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _text_embeddings(texts: list[str], mode: str, model_name: str) -> tuple[np.ndarray, str]:
    if mode in ("auto", "sentence-transformers"):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            m = SentenceTransformer(model_name)
            e = m.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return np.asarray(e, dtype=np.float32), "sentence-transformers"
        except Exception:
            if mode == "sentence-transformers":
                raise
    if mode in ("auto", "tfidf"):
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore

            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
            X = vec.fit_transform(texts)
            e = X.toarray().astype(np.float32)
            n = np.linalg.norm(e, axis=1, keepdims=True)
            n[n <= 1e-12] = 1.0
            return e / n, "tfidf-char"
        except Exception:
            if mode == "tfidf":
                raise
    e = np.stack([_hash_embed(t) for t in texts], axis=0)
    return e, "hash-char3"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build content-based related patch pairs from screenshot patch crops (visual + OCR text).")
    parser.add_argument("--root", default="/home/faria-ahmed/BadUI/AdSERP")
    parser.add_argument("--patch-grid-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/patch_grid.csv")
    parser.add_argument("--out-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/content_patch_relations.csv")
    parser.add_argument("--out-summary", default="/home/faria-ahmed/BadUI/AdSERP/processed/content_patch_relations.summary.json")
    parser.add_argument("--sim-threshold", type=float, default=0.75, help="Combined similarity threshold for related pair.")
    parser.add_argument("--visual-threshold", type=float, default=0.97, help="Visual-only fallback threshold when OCR text is absent.")
    parser.add_argument("--w-visual", type=float, default=0.35, help="Weight for visual similarity in combined score.")
    parser.add_argument("--w-text", type=float, default=0.65, help="Weight for text-embedding similarity in combined score.")
    parser.add_argument("--use-ocr", action="store_true", help="Enable OCR text extraction per patch.")
    parser.add_argument(
        "--text-encoder",
        default="auto",
        choices=["auto", "sentence-transformers", "tfidf", "hash"],
        help="Text embedding backend. auto tries sentence-transformers then tfidf then hash.",
    )
    parser.add_argument("--text-model", default="sentence-transformers/all-MiniLM-L6-v2", help="Sentence-transformers model id.")
    parser.add_argument("--max-records", type=int, default=0, help="Optional: only process first N records.")
    args = parser.parse_args()

    root = Path(args.root)
    patch_grid = pd.read_csv(args.patch_grid_csv)
    shots = root / "extracted" / "full-page-screenshots" / "full-page-screenshots"

    rec_ids = patch_grid["record_id"].drop_duplicates().tolist()
    if args.max_records > 0:
        rec_ids = rec_ids[: args.max_records]

    rows: list[dict[str, int | str | float]] = []
    rec_done = 0
    ocr_nonempty = 0
    total_patches = 0
    text_backend = "none"
    for rid in rec_ids:
        img_path = shots / f"{rid}.png"
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        g = patch_grid[patch_grid["record_id"] == rid].drop_duplicates(subset=["patch_id"]).copy()
        if g.empty:
            continue
        g = g.sort_values("patch_id")
        feats: dict[int, np.ndarray] = {}
        texts: dict[int, str] = {}
        for r in g.itertuples(index=False):
            pid = int(getattr(r, "patch_id"))
            x0 = int(getattr(r, "x0_px"))
            y0 = int(getattr(r, "y0_px"))
            x1 = int(getattr(r, "x1_px"))
            y1 = int(getattr(r, "y1_px"))
            crop = img.crop((x0, y0, x1, y1))
            feats[pid] = _patch_feature(crop)
            txt = _ocr_text(crop, enabled=args.use_ocr)
            texts[pid] = txt
            if txt:
                ocr_nonempty += 1
            total_patches += 1

        pids = sorted(feats.keys())
        text_list = [texts[p] for p in pids]
        if args.use_ocr:
            text_emb, text_backend = _text_embeddings(text_list, mode=args.text_encoder, model_name=args.text_model)
        else:
            text_emb = np.zeros((len(pids), 1), dtype=np.float32)
            text_backend = "disabled"

        for i in range(len(pids)):
            for j in range(i + 1, len(pids)):
                a = pids[i]
                b = pids[j]
                vis_sim = _cosine(feats[a], feats[b])
                txt_sim = 0.0
                if args.use_ocr and (text_list[i] or text_list[j]):
                    txt_sim = _cosine(text_emb[i], text_emb[j])
                comb = float(args.w_visual * vis_sim + args.w_text * txt_sim)
                keep = comb >= args.sim_threshold
                if not keep and (not text_list[i] and not text_list[j]):
                    keep = vis_sim >= args.visual_threshold
                if keep:
                    rows.append(
                        {
                            "record_id": rid,
                            "patch_a": a,
                            "patch_b": b,
                            "similarity": comb,
                            "visual_similarity": vis_sim,
                            "text_similarity": txt_sim,
                            "text_a": text_list[i],
                            "text_b": text_list[j],
                        }
                    )
        rec_done += 1

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "record_id",
        "patch_a",
        "patch_b",
        "similarity",
        "visual_similarity",
        "text_similarity",
        "text_a",
        "text_b",
    ]
    pd.DataFrame(rows, columns=cols).to_csv(out_csv, index=False)

    summary = {
        "records_processed": rec_done,
        "pairs": int(len(rows)),
        "sim_threshold": float(args.sim_threshold),
        "visual_threshold": float(args.visual_threshold),
        "w_visual": float(args.w_visual),
        "w_text": float(args.w_text),
        "use_ocr": bool(args.use_ocr),
        "text_backend": text_backend,
        "ocr_nonempty_patches": int(ocr_nonempty),
        "total_patches": int(total_patches),
        "out_csv": str(out_csv),
    }
    Path(args.out_summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
