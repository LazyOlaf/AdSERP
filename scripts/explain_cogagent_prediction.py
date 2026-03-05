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
    import torch.nn.functional as F  # type: ignore

    return torch, nn, F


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


def _color_from_value(t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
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


def _overlay(base: Image.Image, heat_0_1: np.ndarray, alpha_scale: int = 180) -> Image.Image:
    h, w = heat_0_1.shape
    out = base.convert("RGBA")
    ov = np.zeros((h, w, 4), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            v = float(heat_0_1[y, x])
            r, g, b = _color_from_value(v)
            a = int(alpha_scale * v)
            ov[y, x] = np.array([r, g, b, a], dtype=np.uint8)
    layer = Image.fromarray(ov, mode="RGBA").resize(base.size)
    return Image.alpha_composite(out, layer).convert("RGB")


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
                raise ValueError(f"Expected hidden tokens ndim=3, got {h.shape}")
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
            raise RuntimeError("Backbone output missing hidden state.")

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

        def _adapt_channels(self, feat):
            if feat.shape[1] == 256:
                return feat
            c = feat.shape[1]
            if c > 256:
                return feat[:, :256, :, :]
            reps = int(np.ceil(256 / c))
            return feat.repeat(1, reps, 1, 1)[:, :256, :, :]

        def forward_with_feat(self, pixel_values):
            feat = self._adapt_channels(self.backbone(pixel_values))
            heat_logits = self.heat_head(feat)
            heat_logits = nn.functional.interpolate(
                heat_logits, size=(self.patch_rows, self.patch_cols), mode="bilinear", align_corners=False
            )
            heat = torch.sigmoid(heat_logits[:, 0, :, :])
            flat = heat.reshape(heat.shape[0], -1)
            k = max(1, int(np.ceil(0.2 * flat.shape[1])))
            global_score = torch.topk(flat, k=k, dim=1).values.mean(dim=1)
            return {"feat": feat, "heatmap": heat, "heat_logits": heat_logits[:, 0, :, :], "global_score": global_score}

    return Predictor(backbone_name)


def _norm_0_1(a: np.ndarray) -> np.ndarray:
    lo = float(a.min())
    hi = float(a.max())
    if hi <= lo:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - lo) / (hi - lo)).astype(np.float32)


def _grad_cam_from_scalar(torch, F, feat, scalar) -> np.ndarray:
    grads = torch.autograd.grad(outputs=scalar, inputs=feat, retain_graph=True, allow_unused=False)[0]
    w = grads.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
    cam = (w * feat).sum(dim=1)  # [B, Hf, Wf]
    cam = torch.relu(cam)
    cam = F.interpolate(cam[:, None, :, :], size=(feat.shape[2] * 4, feat.shape[3] * 4), mode="bilinear", align_corners=False)[
        :, 0, :, :
    ]
    return cam[0].detach().cpu().numpy().astype(np.float32)


def _load_pattern_attribution(
    labels_csv: Path, config_path: Path, weights_path: Path, record_id: str
) -> dict[str, list[dict[str, float | str]]]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    learned = json.loads(weights_path.read_text(encoding="utf-8"))
    feature_ids = [f["id"] for f in config.get("features", [])]
    weights = learned.get("weights", {})
    if not feature_ids or any(fid not in weights for fid in feature_ids):
        return {"pattern_summary": [], "top_patch_pattern_contributions": []}

    rows = []
    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("record_id", "") != record_id:
                continue
            rows.append(row)
    if not rows:
        return {"pattern_summary": [], "top_patch_pattern_contributions": []}

    # zscore per feature within record
    z_by_feat = {}
    for fid in feature_ids:
        vals = np.array([float(r.get(fid, 0.0) or 0.0) for r in rows], dtype=np.float32)
        mu = float(vals.mean())
        sd = float(vals.std())
        if sd <= 1e-12:
            z_by_feat[fid] = np.zeros_like(vals)
        else:
            z_by_feat[fid] = (vals - mu) / sd

    contrib = np.zeros((len(rows), len(feature_ids)), dtype=np.float32)
    for j, fid in enumerate(feature_ids):
        contrib[:, j] = z_by_feat[fid] * float(weights[fid])

    mean_abs = np.mean(np.abs(contrib), axis=0)
    mean_signed = np.mean(contrib, axis=0)
    pattern_summary = []
    for j, fid in enumerate(feature_ids):
        pattern_summary.append(
            {
                "pattern": fid,
                "weight": float(weights[fid]),
                "mean_abs_contribution": float(mean_abs[j]),
                "mean_signed_contribution": float(mean_signed[j]),
            }
        )
    pattern_summary.sort(key=lambda x: float(x["mean_abs_contribution"]), reverse=True)

    patch_strength = np.sum(np.abs(contrib), axis=1)
    k = min(10, len(rows))
    idx = np.argpartition(patch_strength, -k)[-k:]
    idx = idx[np.argsort(-patch_strength[idx])]
    top_patch_pattern_contributions = []
    for i in idx:
        r = rows[int(i)]
        rec = {
            "patch_id": int(float(r.get("patch_id", 0))),
            "patch_row": int(float(r.get("patch_row", 0))),
            "patch_col": int(float(r.get("patch_col", 0))),
            "total_abs_pattern_contribution": float(patch_strength[int(i)]),
        }
        for j, fid in enumerate(feature_ids):
            rec[fid] = float(contrib[int(i), j])
        top_patch_pattern_contributions.append(rec)

    return {"pattern_summary": pattern_summary, "top_patch_pattern_contributions": top_patch_pattern_contributions}


def main() -> None:
    parser = argparse.ArgumentParser(description="XAI for CogAgent-style UI load prediction.")
    parser.add_argument("--checkpoint", default="/home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/best.pt")
    parser.add_argument("--image-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--local-files-only", action="store_true", help="Load HF backbone from local cache/path only.")
    parser.add_argument("--labels-csv", default="", help="Optional: labels table for pattern-level attribution.")
    parser.add_argument("--config", default="/home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json")
    parser.add_argument("--weights-json", default="/home/faria-ahmed/BadUI/AdSERP/processed/learned_load_weights.json")
    args = parser.parse_args()

    torch, nn, F = _require_torch()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    patch_rows = int(ckpt["patch_rows"])
    patch_cols = int(ckpt["patch_cols"])
    image_size = int(ckpt["image_size"])
    backbone_name = str(ckpt.get("backbone_name", "tiny_cnn"))
    global_scale = float(ckpt.get("global_score_scale", 100.0))
    global_mode = str(ckpt.get("global_score_mode", "raw_0_100"))

    model = _build_model(nn, torch, patch_rows, patch_cols, backbone_name, args.local_files_only)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model.to(device).eval()

    image_path = Path(args.image_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_np = _image_to_tensor(image_path, image_size)
    x = torch.tensor(x_np[None, ...], dtype=torch.float32, device=device, requires_grad=True)

    out = model.forward_with_feat(x)
    feat = out["feat"]
    heat = out["heatmap"][0]
    global_score = out["global_score"][0]
    report_global = float(global_score.detach().cpu().item())
    if global_mode == "sigmoid_0_1":
        report_global *= global_scale

    # Grad-CAM for global friction scalar
    cam_global = _grad_cam_from_scalar(torch, F, feat, global_score)

    # Grad-CAM for most risky predicted patch
    heat_flat = heat.reshape(-1)
    top_idx = int(torch.argmax(heat_flat).detach().cpu().item())
    top_r = int(top_idx // patch_cols)
    top_c = int(top_idx % patch_cols)
    patch_scalar = out["heatmap"][0, top_r, top_c]
    cam_patch = _grad_cam_from_scalar(torch, F, feat, patch_scalar)

    # Normalize maps for rendering
    heat_np = _norm_0_1(heat.detach().cpu().numpy().astype(np.float32))
    cam_global_np = _norm_0_1(cam_global)
    cam_patch_np = _norm_0_1(cam_patch)

    base = Image.open(image_path).convert("RGB")
    pred_overlay = _overlay(base, heat_np, alpha_scale=180)
    global_cam_overlay = _overlay(base, cam_global_np, alpha_scale=180)
    patch_cam_overlay = _overlay(base, cam_patch_np, alpha_scale=180)

    pred_overlay_path = out_dir / "predicted_load_overlay.png"
    global_cam_path = out_dir / "xai_gradcam_global.png"
    patch_cam_path = out_dir / "xai_gradcam_top_patch.png"
    pred_overlay.save(pred_overlay_path, format="PNG", optimize=True)
    global_cam_overlay.save(global_cam_path, format="PNG", optimize=True)
    patch_cam_overlay.save(patch_cam_path, format="PNG", optimize=True)

    # top predicted risk patches
    flat = heat_np.reshape(-1)
    k = max(1, int(np.ceil(0.05 * flat.size)))
    idx = np.argpartition(flat, -k)[-k:]
    top_risk = []
    for i in idx:
        rr = int(i // patch_cols)
        cc = int(i % patch_cols)
        top_risk.append({"patch_row": rr, "patch_col": cc, "score": float(heat_np[rr, cc])})
    top_risk = sorted(top_risk, key=lambda z: z["score"], reverse=True)[:10]

    record_id = image_path.stem
    pattern_attr = {"pattern_summary": [], "top_patch_pattern_contributions": []}
    if args.labels_csv:
        labels_csv = Path(args.labels_csv)
        if labels_csv.exists() and Path(args.config).exists() and Path(args.weights_json).exists():
            pattern_attr = _load_pattern_attribution(
                labels_csv=labels_csv,
                config_path=Path(args.config),
                weights_path=Path(args.weights_json),
                record_id=record_id,
            )

    report = {
        "record_id": record_id,
        "backbone_name": backbone_name,
        "friction_score_0_100": float(max(0.0, min(100.0, report_global))),
        "visual_factors": {
            "top_predicted_patch": {"patch_row": top_r, "patch_col": top_c, "score": float(heat_np[top_r, top_c])},
            "top_risk_patches": top_risk,
            "attribution_artifacts": {
                "predicted_load_overlay": str(pred_overlay_path),
                "xai_gradcam_global": str(global_cam_path),
                "xai_gradcam_top_patch": str(patch_cam_path),
            },
        },
        "behavioral_factors": {
            "pattern_attribution": pattern_attr,
        },
        "xai_notes": {
            "global_gradcam": "Regions most influencing global friction score.",
            "patch_gradcam": "Regions most influencing the highest-risk predicted patch.",
            "pattern_attribution": "Constrained-linear feature contribution decomposition (if labels + weights provided).",
        },
    }
    out_json = out_dir / "xai_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved XAI overlays + report to {out_dir}")


if __name__ == "__main__":
    main()
