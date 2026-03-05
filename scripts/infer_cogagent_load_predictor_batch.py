#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image


def _require_torch():
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    return torch, nn


def _normalize_img(arr: np.ndarray) -> np.ndarray:
    x = arr.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return (x - mean) / std


def _image_to_tensor(image_path: Path, image_size: int) -> np.ndarray:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB").resize((image_size, image_size))
    arr = np.asarray(rgb, dtype=np.uint8)
    x = _normalize_img(arr)
    return np.transpose(x, (2, 0, 1))


def _build_model(nn, torch, patch_rows: int, patch_cols: int, backbone_name: str, local_files_only: bool):
    class TinyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, 32, 3, 2, 1),
                nn.GELU(),
                nn.Conv2d(32, 64, 3, 2, 1),
                nn.GELU(),
                nn.Conv2d(64, 128, 3, 2, 1),
                nn.GELU(),
                nn.Conv2d(128, 256, 3, 2, 1),
                nn.GELU(),
            )

        def forward(self, x):
            return self.net(x)

    class HFBackbone(nn.Module):
        def __init__(self, model_id: str, local_only: bool) -> None:
            super().__init__()
            from transformers import AutoModel  # type: ignore

            self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True, local_files_only=local_only)

        def _to_spatial(self, h):
            if h.ndim != 3:
                raise ValueError(f"Expected hidden tokens with ndim=3, got {h.shape}")
            b, t, c = h.shape
            if t > 1:
                s = int(np.sqrt(t - 1))
                if s * s == (t - 1):
                    h = h[:, 1:, :]
                    t = h.shape[1]
            s = int(np.sqrt(t))
            if s * s != t:
                s = int(np.floor(np.sqrt(t)))
                h = h[:, : s * s, :]
            return h.transpose(1, 2).reshape(b, c, s, s)

        def _extract_tokens(self, out):
            if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                return out.last_hidden_state
            vision_out = getattr(out, "vision_model_output", None)
            if vision_out is not None and hasattr(vision_out, "last_hidden_state") and vision_out.last_hidden_state is not None:
                return vision_out.last_hidden_state
            if isinstance(out, dict):
                for key in ("last_hidden_state", "image_hidden_states", "hidden_states"):
                    tok = out.get(key)
                    if tok is not None and getattr(tok, "ndim", 0) == 3:
                        return tok
            if isinstance(out, (tuple, list)) and len(out) > 0 and getattr(out[0], "ndim", 0) == 3:
                return out[0]
            raise RuntimeError("Backbone output does not contain usable hidden states.")

        def _forward_model(self, x):
            kwargs = {"pixel_values": x, "output_hidden_states": True}
            vision_only = getattr(self.model, "vision_model", None)
            if vision_only is not None:
                try:
                    return vision_only(interpolate_pos_encoding=True, **kwargs)
                except TypeError:
                    return vision_only(**kwargs)
            try:
                return self.model(interpolate_pos_encoding=True, **kwargs)
            except TypeError:
                return self.model(**kwargs)

        def forward(self, x):
            out = self._forward_model(x)
            tok = self._extract_tokens(out)
            return self._to_spatial(tok)

    class Predictor(nn.Module):
        def __init__(self, backbone_name: str) -> None:
            super().__init__()
            if backbone_name.startswith("tiny_cnn"):
                self.backbone = TinyBackbone()
            else:
                self.backbone = HFBackbone(backbone_name, local_files_only)
            self.heat_head = nn.Sequential(
                nn.Conv2d(256, 128, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(128, 64, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(64, 1, 1),
            )
            self.patch_rows = patch_rows
            self.patch_cols = patch_cols

        def forward(self, pixel_values):
            feat = self.backbone(pixel_values)
            if feat.shape[1] != 256:
                c = feat.shape[1]
                if c > 256:
                    feat = feat[:, :256, :, :]
                else:
                    reps = int(np.ceil(256 / c))
                    feat = feat.repeat(1, reps, 1, 1)[:, :256, :, :]
            heat = self.heat_head(feat)
            heat = nn.functional.interpolate(heat, size=(self.patch_rows, self.patch_cols), mode="bilinear", align_corners=False)
            heat = torch.sigmoid(heat[:, 0, :, :])
            flat = heat.reshape(heat.shape[0], -1)
            k = max(1, int(np.ceil(0.2 * flat.shape[1])))
            global_score = torch.topk(flat, k=k, dim=1).values.mean(dim=1)
            return {"heatmap": heat, "global_score": global_score}

    return Predictor(backbone_name)


def _load_record_patches_from_labels(labels_csv: Path, split: str) -> dict[str, list[tuple[int, int, int]]]:
    out: dict[str, list[tuple[int, int, int]]] = {}
    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        has_split = "split" in (reader.fieldnames or [])
        has_row = "patch_row" in (reader.fieldnames or [])
        has_col = "patch_col" in (reader.fieldnames or [])
        has_pid = "patch_id" in (reader.fieldnames or [])
        for row in reader:
            if has_split and row.get("split", "") != split:
                continue
            rid = row["record_id"]
            if has_row and has_col:
                pr = int(float(row["patch_row"]))
                pc = int(float(row["patch_col"]))
                pid = int(float(row["patch_id"])) if has_pid else -1
                out.setdefault(rid, []).append((pid, pr, pc))
            else:
                out.setdefault(rid, [])
    return out


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch inference for CogAgent-style predictor over labels split.")
    parser.add_argument("--root", default="/home/faria-ahmed/BadUI/AdSERP")
    parser.add_argument("--labels-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv")
    parser.add_argument("--checkpoint", default="/home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/best.pt")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--out-patch-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/pred_patch_scores.test.csv")
    parser.add_argument("--out-global-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/pred_global_scores.test.csv")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--local-files-only", action="store_true", help="Load HF backbone from local cache/path only.")
    args = parser.parse_args()

    torch, nn = _require_torch()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    patch_rows = int(ckpt["patch_rows"])
    patch_cols = int(ckpt["patch_cols"])
    image_size = int(ckpt["image_size"])
    backbone_name = str(ckpt.get("backbone_name", "tiny_cnn"))
    global_scale = float(ckpt.get("global_score_scale", 100.0))
    global_mode = str(ckpt.get("global_score_mode", "raw_0_100"))

    model = _build_model(
        nn,
        torch,
        patch_rows,
        patch_cols,
        backbone_name=backbone_name,
        local_files_only=args.local_files_only,
    )
    model.load_state_dict(ckpt["state_dict"], strict=False)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model.to(device).eval()

    root = Path(args.root)
    labels_csv = Path(args.labels_csv)
    record_patches = _load_record_patches_from_labels(labels_csv, args.split)
    records = list(record_patches.keys())
    image_dir = root / "extracted" / "full-page-screenshots" / "full-page-screenshots"

    patch_rows_out: list[dict] = []
    global_rows_out: list[dict] = []

    for rid in records:
        img = image_dir / f"{rid}.png"
        if not img.exists():
            continue
        x = _image_to_tensor(img, image_size)
        x_t = torch.tensor(x[None, ...], dtype=torch.float32, device=device)
        with torch.no_grad():
            pred = model(x_t)
        heat = pred["heatmap"][0].detach().cpu().numpy().astype(np.float32)
        g = float(pred["global_score"][0].detach().cpu().item())
        if global_mode == "sigmoid_0_1":
            g *= global_scale

        lo, hi = float(heat.min()), float(heat.max())
        if hi > lo:
            heat = (heat - lo) / (hi - lo)
        else:
            heat = np.zeros_like(heat)

        # global score from normalized heat top-20%
        flat = heat.reshape(-1)
        k = max(1, int(np.ceil(0.2 * flat.size)))
        idx = np.argpartition(flat, -k)[-k:]
        g_topk = float(np.mean(flat[idx]) * 100.0)

        selected = record_patches.get(rid, [])
        if selected:
            for pid, r, c in selected:
                if r < 0 or c < 0 or r >= patch_rows or c >= patch_cols:
                    continue
                patch_rows_out.append(
                    {
                        "record_id": rid,
                        "patch_id": int(pid if pid >= 0 else (r * patch_cols + c)),
                        "patch_row": r,
                        "patch_col": c,
                        "load_patch_0_1": float(heat[r, c]),
                    }
                )
        else:
            for r in range(patch_rows):
                for c in range(patch_cols):
                    pid = r * patch_cols + c
                    patch_rows_out.append(
                        {
                            "record_id": rid,
                            "patch_id": pid,
                            "patch_row": r,
                            "patch_col": c,
                            "load_patch_0_1": float(heat[r, c]),
                        }
                    )
        global_rows_out.append(
            {
                "record_id": rid,
                "friction_score_0_100": float(max(0.0, min(100.0, g))),
                "friction_score_topk_0_100": g_topk,
                "split": args.split,
                "backbone_name": backbone_name,
            }
        )

    _write_csv(Path(args.out_patch_csv), patch_rows_out, ["record_id", "patch_id", "patch_row", "patch_col", "load_patch_0_1"])
    _write_csv(
        Path(args.out_global_csv),
        global_rows_out,
        ["record_id", "friction_score_0_100", "friction_score_topk_0_100", "split", "backbone_name"],
    )
    print(f"Saved patch predictions: {args.out_patch_csv}")
    print(f"Saved global predictions: {args.out_global_csv}")


if __name__ == "__main__":
    main()
