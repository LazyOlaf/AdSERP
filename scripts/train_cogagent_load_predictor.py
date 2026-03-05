#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def _require_torch():
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
    from torch.utils.data import DataLoader, Dataset  # type: ignore

    return torch, nn, F, DataLoader, Dataset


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


def _record_to_targets_from_csv(labels_csv: Path, target_col: str) -> dict[str, dict]:
    by_record: dict[str, list[dict]] = {}
    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"record_id", "patch_row", "patch_col", target_col}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in labels csv: {sorted(missing)}")
        for row in reader:
            rid = row["record_id"]
            by_record.setdefault(rid, []).append(row)

    out: dict[str, dict] = {}
    for rid, rows_data in by_record.items():
        max_r = 0
        max_c = 0
        split = "train"
        for row in rows_data:
            pr = int(float(row["patch_row"]))
            pc = int(float(row["patch_col"]))
            if pr > max_r:
                max_r = pr
            if pc > max_c:
                max_c = pc
            if "split" in row and row["split"]:
                split = str(row["split"])
        rows = max_r + 1
        cols = max_c + 1
        heat = np.zeros((rows, cols), dtype=np.float32)
        for row in rows_data:
            pr = int(float(row["patch_row"]))
            pc = int(float(row["patch_col"]))
            val = float(row[target_col])
            heat[pr, pc] = val

        flat = heat.reshape(-1)
        k = max(1, int(math.ceil(0.2 * flat.size)))
        idx = np.argpartition(flat, -k)[-k:]
        global_score = float(np.mean(flat[idx]) * 100.0)
        out[rid] = {"heat": heat, "global": global_score, "split": split, "rows": rows, "cols": cols}
    return out


def _build_splits(root: Path, labels_csv: Path, image_size: int, target_col: str) -> tuple[list[dict], list[dict], int, int]:
    by_record = _record_to_targets_from_csv(labels_csv, target_col=target_col)
    patch_rows = int(max(v["rows"] for v in by_record.values()))
    patch_cols = int(max(v["cols"] for v in by_record.values()))

    image_dir = root / "extracted" / "full-page-screenshots" / "full-page-screenshots"
    train_items: list[dict] = []
    val_items: list[dict] = []
    for rid, meta in by_record.items():
        img = image_dir / f"{rid}.png"
        if not img.exists():
            continue
        item = {
            "record_id": rid,
            "image_path": str(img),
            "heat": np.pad(
                meta["heat"],
                ((0, max(0, patch_rows - meta["rows"])), (0, max(0, patch_cols - meta["cols"]))),
                mode="constant",
                constant_values=0.0,
            ),
            "heat_mask": np.pad(
                np.ones((meta["rows"], meta["cols"]), dtype=np.float32),
                ((0, max(0, patch_rows - meta["rows"])), (0, max(0, patch_cols - meta["cols"]))),
                mode="constant",
                constant_values=0.0,
            ),
            "global_0_1": float(meta["global"] / 100.0),
            "split": meta["split"],
            "image_size": image_size,
        }
        if meta["split"] == "val":
            val_items.append(item)
        elif meta["split"] == "test":
            # keep test out of training loop by design
            continue
        else:
            train_items.append(item)

    if not train_items:
        raise ValueError("No train items found. Check labels split column and image paths.")
    return train_items, val_items, patch_rows, patch_cols


def _collate_factory(torch):
    def _collate(batch):
        xs = []
        ys_h = []
        ys_m = []
        ys_g = []
        ids = []
        for b in batch:
            x = _image_to_tensor(Path(b["image_path"]), b["image_size"])
            xs.append(x)
            ys_h.append(b["heat"])
            ys_m.append(b["heat_mask"])
            ys_g.append(b["global_0_1"])
            ids.append(b["record_id"])
        x_t = torch.tensor(np.stack(xs), dtype=torch.float32)
        h_t = torch.tensor(np.stack(ys_h), dtype=torch.float32)
        m_t = torch.tensor(np.stack(ys_m), dtype=torch.float32)
        g_t = torch.tensor(np.array(ys_g), dtype=torch.float32)
        return {"pixel_values": x_t, "target_heat": h_t, "target_mask": m_t, "target_global_0_1": g_t, "record_id": ids}

    return _collate


def _build_model(
    nn,
    torch,
    patch_rows: int,
    patch_cols: int,
    backbone_id: str | None,
    allow_fallback: bool,
    local_files_only: bool,
):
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
            # h: [B, T, C] tokens -> [B, C, S, S]
            if h.ndim != 3:
                raise ValueError(f"Expected hidden tokens with ndim=3, got {h.shape}")
            b, t, c = h.shape
            # Common case: class token + square patches
            if t > 1:
                s = int(math.sqrt(t - 1))
                if s * s == (t - 1):
                    h = h[:, 1:, :]
                    t = h.shape[1]
            s = int(math.sqrt(t))
            if s * s != t:
                s = int(math.floor(math.sqrt(t)))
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
        def __init__(self, backbone_id: str | None) -> None:
            super().__init__()
            self.backbone_name = backbone_id if backbone_id else "tiny_cnn"
            if backbone_id:
                try:
                    self.backbone = HFBackbone(backbone_id, local_files_only)
                except Exception:
                    if not allow_fallback:
                        raise
                    self.backbone = TinyBackbone()
                    self.backbone_name = "tiny_cnn_fallback"
            else:
                self.backbone = TinyBackbone()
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
                # Deterministic channel adapter: trim or tile channels to 256.
                c = feat.shape[1]
                if c > 256:
                    feat = feat[:, :256, :, :]
                else:
                    reps = math.ceil(256 / c)
                    feat = feat.repeat(1, reps, 1, 1)[:, :256, :, :]
            heat = self.heat_head(feat)
            heat = nn.functional.interpolate(heat, size=(self.patch_rows, self.patch_cols), mode="bilinear", align_corners=False)
            heat = torch.sigmoid(heat[:, 0, :, :])
            # Track A: derive global friction from predicted heatmap top-20%.
            flat = heat.reshape(heat.shape[0], -1)
            k = max(1, int(math.ceil(0.2 * flat.shape[1])))
            global_score = torch.topk(flat, k=k, dim=1).values.mean(dim=1)
            return {"heatmap": heat, "global_score": global_score}

    return Predictor(backbone_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CogAgent-style load predictor (dense heatmap + global score).")
    parser.add_argument("--root", default="/home/faria-ahmed/BadUI/AdSERP")
    parser.add_argument("--labels-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv")
    parser.add_argument("--target-col", default="empirical_load", help="Heatmap target column in labels CSV.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--w-heat", type=float, default=1.0)
    parser.add_argument("--w-global", type=float, default=0.2)
    parser.add_argument("--w-rank", type=float, default=0.2)
    parser.add_argument("--w-corr", type=float, default=0.5)
    parser.add_argument("--rank-samples", type=int, default=256)
    parser.add_argument("--rank-eps", type=float, default=0.02)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision training.")
    parser.add_argument("--backbone-id", default="", help="HuggingFace model id (e.g., THUDM/cogagent-vqa-hf). Empty uses tiny CNN.")
    parser.add_argument("--no-fallback", action="store_true", help="Fail if backbone loading fails instead of falling back to tiny CNN.")
    parser.add_argument("--local-files-only", action="store_true", help="Load HF backbone only from local cache/path (no network).")
    parser.add_argument("--out-dir", default="/home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    torch, nn, F, DataLoader, Dataset = _require_torch()

    root = Path(args.root)
    labels_csv = Path(args.labels_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items, val_items, patch_rows, patch_cols = _build_splits(root, labels_csv, args.image_size, target_col=args.target_col)

    class _DS(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return self.items[idx]

    collate = _collate_factory(torch)
    train_loader = DataLoader(_DS(train_items), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(_DS(val_items), batch_size=args.batch_size, shuffle=False, collate_fn=collate) if val_items else None

    backbone_id = args.backbone_id.strip() or None
    model = _build_model(
        nn,
        torch,
        patch_rows,
        patch_cols,
        backbone_id=backbone_id,
        allow_fallback=not args.no_fallback,
        local_files_only=args.local_files_only,
    )
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp and device.type == "cuda"))
    history = []
    best_val = float("inf")

    def _masked_mse(pred, target, mask):
        den = torch.clamp(mask.sum(), min=1.0)
        return torch.sum(((pred - target) ** 2) * mask) / den

    def _pairwise_rank_loss(pred, target, mask):
        # Logistic pairwise ranking on sampled valid patch pairs per record.
        losses = []
        bsz = pred.shape[0]
        for bi in range(bsz):
            pv = pred[bi].reshape(-1)
            tv = target[bi].reshape(-1)
            mv = mask[bi].reshape(-1) > 0.5
            idx = torch.where(mv)[0]
            if idx.numel() < 2:
                continue
            s = min(args.rank_samples, int(idx.numel() * idx.numel()))
            i = idx[torch.randint(0, idx.numel(), (s,), device=pred.device)]
            j = idx[torch.randint(0, idx.numel(), (s,), device=pred.device)]
            dt = tv[i] - tv[j]
            keep = torch.abs(dt) >= args.rank_eps
            if keep.sum().item() == 0:
                continue
            sign = torch.sign(dt[keep])
            dp = pv[i][keep] - pv[j][keep]
            losses.append(F.softplus(-sign * dp).mean())
        if not losses:
            return torch.tensor(0.0, device=pred.device)
        return torch.stack(losses).mean()

    def _corr_loss(pred, target, mask):
        # 1 - Pearson correlation over valid patches, averaged per record.
        losses = []
        bsz = pred.shape[0]
        for bi in range(bsz):
            pv = pred[bi].reshape(-1)
            tv = target[bi].reshape(-1)
            mv = mask[bi].reshape(-1) > 0.5
            if mv.sum().item() < 2:
                continue
            p = pv[mv]
            t = tv[mv]
            p = p - p.mean()
            t = t - t.mean()
            den = torch.sqrt((p.pow(2).sum() + 1e-8) * (t.pow(2).sum() + 1e-8))
            corr = torch.clamp((p * t).sum() / den, -1.0, 1.0)
            losses.append(1.0 - corr)
        if not losses:
            return torch.tensor(1.0, device=pred.device)
        return torch.stack(losses).mean()

    resolved_backbone = getattr(model, "backbone_name", "tiny_cnn")
    print(
        json.dumps(
            {
                "event": "model_init",
                "requested_backbone": args.backbone_id,
                "resolved_backbone": resolved_backbone,
                "fallback_used": bool(backbone_id and resolved_backbone.startswith("tiny_cnn")),
                "local_files_only": bool(args.local_files_only),
            }
        )
    )

    for epoch in range(1, args.epochs + 1):
        # Optional warm-start: freeze backbone at early epochs.
        freeze_backbone = epoch <= max(0, args.freeze_backbone_epochs)
        for p in model.backbone.parameters():
            p.requires_grad = not freeze_backbone
        model.train()
        tr_losses, tr_h, tr_g, tr_r, tr_c = [], [], [], [], []
        opt.zero_grad(set_to_none=True)
        step_in_accum = 0
        for batch in train_loader:
            x = batch["pixel_values"].to(device)
            y_h = batch["target_heat"].to(device)
            y_m = batch["target_mask"].to(device)
            y_g = batch["target_global_0_1"].to(device)
            with torch.amp.autocast("cuda", enabled=bool(args.amp and device.type == "cuda")):
                pred = model(x)
                loss_h = _masked_mse(pred["heatmap"], y_h, y_m)
                loss_g = F.smooth_l1_loss(pred["global_score"], y_g)
                loss_r = _pairwise_rank_loss(pred["heatmap"], y_h, y_m)
                loss_c = _corr_loss(pred["heatmap"], y_h, y_m)
                loss = args.w_heat * loss_h + args.w_global * loss_g + args.w_rank * loss_r + args.w_corr * loss_c

            loss_for_step = loss / max(1, args.grad_accum_steps)
            scaler.scale(loss_for_step).backward()
            step_in_accum += 1
            if step_in_accum >= max(1, args.grad_accum_steps):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step_in_accum = 0
            tr_losses.append(float(loss.detach().cpu()))
            tr_h.append(float(loss_h.detach().cpu()))
            tr_g.append(float(loss_g.detach().cpu()))
            tr_r.append(float(loss_r.detach().cpu()))
            tr_c.append(float(loss_c.detach().cpu()))

        if step_in_accum > 0:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        row = {
            "epoch": epoch,
            "freeze_backbone": bool(freeze_backbone),
            "lr": float(opt.param_groups[0]["lr"]),
            "train_loss": float(np.mean(tr_losses)),
            "train_heat_loss": float(np.mean(tr_h)) if tr_h else 0.0,
            "train_global_loss": float(np.mean(tr_g)) if tr_g else 0.0,
            "train_rank_loss": float(np.mean(tr_r)) if tr_r else 0.0,
            "train_corr_loss": float(np.mean(tr_c)) if tr_c else 0.0,
        }

        if val_loader is not None:
            model.eval()
            va_losses, va_h, va_g, va_r, va_c = [], [], [], [], []
            with torch.no_grad():
                for batch in val_loader:
                    x = batch["pixel_values"].to(device)
                    y_h = batch["target_heat"].to(device)
                    y_m = batch["target_mask"].to(device)
                    y_g = batch["target_global_0_1"].to(device)
                    pred = model(x)
                    loss_h = _masked_mse(pred["heatmap"], y_h, y_m)
                    loss_g = F.smooth_l1_loss(pred["global_score"], y_g)
                    loss_r = _pairwise_rank_loss(pred["heatmap"], y_h, y_m)
                    loss_c = _corr_loss(pred["heatmap"], y_h, y_m)
                    loss = args.w_heat * loss_h + args.w_global * loss_g + args.w_rank * loss_r + args.w_corr * loss_c
                    va_losses.append(float(loss.detach().cpu()))
                    va_h.append(float(loss_h.detach().cpu()))
                    va_g.append(float(loss_g.detach().cpu()))
                    va_r.append(float(loss_r.detach().cpu()))
                    va_c.append(float(loss_c.detach().cpu()))
            row["val_loss"] = float(np.mean(va_losses))
            row["val_heat_loss"] = float(np.mean(va_h)) if va_h else 0.0
            row["val_global_loss"] = float(np.mean(va_g)) if va_g else 0.0
            row["val_rank_loss"] = float(np.mean(va_r)) if va_r else 0.0
            row["val_corr_loss"] = float(np.mean(va_c)) if va_c else 0.0
            if row["val_loss"] < best_val:
                best_val = row["val_loss"]
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "patch_rows": patch_rows,
                        "patch_cols": patch_cols,
                        "image_size": args.image_size,
                        "backbone_name": resolved_backbone,
                        "global_score_scale": 100.0,
                        "global_score_mode": "sigmoid_0_1",
                        "global_source": "heat_topk20",
                    },
                    out_dir / "best.pt",
                )
        else:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "patch_rows": patch_rows,
                    "patch_cols": patch_cols,
                    "image_size": args.image_size,
                    "backbone_name": resolved_backbone,
                    "global_score_scale": 100.0,
                    "global_score_mode": "sigmoid_0_1",
                    "global_source": "heat_topk20",
                },
                out_dir / "best.pt",
            )

        history.append(row)
        print(json.dumps(row))
        sched.step()

    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "train_config.json").write_text(
        json.dumps(
            {
                "labels_csv": str(labels_csv),
                "target_col": args.target_col,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "image_size": args.image_size,
                "w_heat": args.w_heat,
                "w_global": args.w_global,
                "w_rank": args.w_rank,
                "w_corr": args.w_corr,
                "rank_samples": args.rank_samples,
                "rank_eps": args.rank_eps,
                "freeze_backbone_epochs": args.freeze_backbone_epochs,
                "grad_accum_steps": args.grad_accum_steps,
                "amp": bool(args.amp),
                "patch_rows": patch_rows,
                "patch_cols": patch_cols,
                "global_score_scale": 100.0,
                "global_score_mode": "sigmoid_0_1",
                "global_source": "heat_topk20",
                "backbone_id": args.backbone_id,
                "resolved_backbone": resolved_backbone,
                "fallback_used": bool(backbone_id and resolved_backbone.startswith("tiny_cnn")),
                "local_files_only": bool(args.local_files_only),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved model + logs to {out_dir}")


if __name__ == "__main__":
    main()
