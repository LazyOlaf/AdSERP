#!/usr/bin/env python3
"""
Backbone Comparison Training Script for UI Load Prediction

Compares:
1. UIX-Qwen2 - web-specialized VLM
2. Qwen2.5-VL-7B - stronger architecture, general web priors  
3. Qwen2.5-VL-7B + MultiUI - stronger + explicit web specialization
4. ViT-L (DINOv2) - pure vision baseline

Stage 1: Proxy run (1000-2000 steps) to pick winner
Stage 2: Full run of winner to convergence

Metrics for gaze prediction:
- KL Divergence (lower is better)
- CC (Correlation Coefficient) (higher is better)
- AUC-Judd (standard gaze benchmark)

Metrics for mouse prediction:
- ADE (Average Displacement Error)
- FDE (Final Displacement Error)
- DTW (Dynamic Time Warping distance)

Also reports:
- Spearman rank correlation (patch-level)
- MAE, R² (global friction)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _require_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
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


# ============================================================================
# Backbone Definitions
# ============================================================================

def _build_vit_backbone(nn, torch, model_id: str = "facebook/dinov2-vitl14"):
    """Pure vision baseline (DINOv2 ViT-L)"""
    class ViTBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(model_id, local_files_only=False)
            
        def _to_spatial(self, h):
            if h.ndim != 3:
                raise ValueError(f"Expected [B,T,C], got {h.shape}")
            b, t, c = h.shape
            s = int(math.sqrt(t))
            if s * s != t:
                s = int(math.floor(math.sqrt(t)))
                h = h[:, :s*s, :]
            return h.transpose(1, 2).reshape(b, c, s, s)
            
        def forward(self, x):
            out = self.model(pixel_values=x)
            if hasattr(out, 'last_hidden_state'):
                return self._to_spatial(out.last_hidden_state)
            return self._to_spatial(out[0])
    return ViTBackbone


def _build_qwen2_vl_backbone(nn, torch, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
    """Qwen2.5-VL backbone"""
    class Qwen2VLBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_id, 
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                local_files_only=False
            )
            self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=False)
            self.vision_hidden_size = self.model.config.vision_hidden_size
            
        def to_spatial(self, image_embeds, grid_t):
            b, num_patches, c = image_embeds.shape
            s = int(math.sqrt(num_patches))
            return image_embeds.reshape(b, s, s, c).permute(0, 3, 1, 2)
            
        def forward(self, x):
            with torch.no_grad():
                inputs = self.processor(
                    images=x, 
                    return_tensors="pt",
                    padding=True
                ).pixel_values
            image_embeds = self.model.model.vision_embed_tokens(inputs)
            return self.to_spatial(image_embeds, None)
    return Qwen2VLBackbone


def _build_uix_qwen2_backbone(nn, torch, model_id: str = "Upendra/UIX-_Qwen2"):
    """UIX-Qwen2 - web-specialized VLM"""
    class UIXBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            from transformers import AutoModelForVision2Seq
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                local_files_only=False
            )
            self.vision_hidden_size = self.model.config.vision_config.hidden_size
            
        def to_spatial(self, image_embeds, grid_t):
            b, num_patches, c = image_embeds.shape
            s = int(math.sqrt(num_patches))
            return image_embeds.reshape(b, s, s, c).permute(0, 3, 1, 2)
            
        def forward(self, x):
            with torch.no_grad():
                outputs = self.model.vision_model(x)
                image_embeds = outputs.last_hidden_state
            return self.to_spatial(image_embeds, None)
    return UIXBackbone


# ============================================================================
# Model with Prediction Heads
# ============================================================================

def _build_predictor(nn, torch, backbone_name: str, patch_rows: int, patch_cols: int, 
                     vision_hidden_size: int = 1024):
    """Prediction head for load/heatmap prediction"""
    
    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_rows = patch_rows
            self.patch_cols = patch_cols
            
            self.heat_head = nn.Sequential(
                nn.Conv2d(vision_hidden_size, 512, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(512, 256, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(256, 128, 3, 1, 1),
                nn.GELU(),
                nn.Conv2d(128, 1, 1),
            )
            
            self.gaze_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(vision_hidden_size, 256),
                nn.GELU(),
                nn.Linear(256, 2),  # x, y gaze location
            )
            
            self.global_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(vision_hidden_size, 256),
                nn.GELU(),
                nn.Linear(256, 1),
            )
            
        def forward(self, feat):
            heat = self.heat_head(feat)
            heat = nn.functional.interpolate(
                heat, 
                size=(self.patch_rows, self.patch_cols), 
                mode="bilinear", 
                align_corners=False
            )
            heat = torch.sigmoid(heat[:, 0, :, :])
            
            gaze = torch.sigmoid(self.gaze_head(feat))
            global_score = torch.sigmoid(self.global_head(feat).squeeze(-1))
            
            return {
                "heatmap": heat,
                "gaze_location": gaze,
                "global_score": global_score
            }
    
    return Predictor()


# ============================================================================
# Data Loading
# ============================================================================

def _record_to_targets_from_csv(labels_csv: Path, target_col: str) -> dict:
    by_record = {}
    with labels_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row["record_id"]
            by_record.setdefault(rid, []).append(row)
    
    out = {}
    for rid, rows_data in by_record.items():
        max_r, max_c = 0, 0
        split = "train"
        for row in rows_data:
            pr = int(float(row["patch_row"]))
            pc = int(float(row["patch_col"]))
            if pr > max_r: max_r = pr
            if pc > max_c: max_c = pc
            if "split" in row and row["split"]:
                split = str(row["split"])
        
        heat = np.zeros((max_r + 1, max_c + 1), dtype=np.float32)
        for row in rows_data:
            pr = int(float(row["patch_row"]))
            pc = int(float(row["patch_col"]))
            val = float(row.get(target_col, 0))
            heat[pr, pc] = val
        
        flat = heat.reshape(-1)
        k = max(1, int(math.ceil(0.2 * flat.size)))
        idx = np.argpartition(flat, -k)[-k:]
        global_score = float(np.mean(flat[idx]) * 100.0)
        
        out[rid] = {
            "heat": heat, 
            "global": global_score, 
            "split": split,
            "rows": max_r + 1, 
            "cols": max_c + 1
        }
    return out


def _build_splits(root: Path, labels_csv: Path, image_size: int, target_col: str):
    by_record = _record_to_targets_from_csv(labels_csv, target_col=target_col)
    patch_rows = int(max(v["rows"] for v in by_record.values()))
    patch_cols = int(max(v["cols"] for v in by_record.values()))
    
    image_dir = root / "extracted" / "full-page-screenshots" / "full-page-screenshots"
    
    train_items, val_items, test_items = [], [], []
    
    for rid, meta in by_record.items():
        img = image_dir / f"{rid}.png"
        if not img.exists():
            continue
        
        item = {
            "record_id": rid,
            "image_path": str(img),
            "heat": np.pad(
                meta["heat"],
                ((0, max(0, patch_rows - meta["rows"])), 
                 (0, max(0, patch_cols - meta["cols"])))
            ),
            "heat_mask": np.pad(
                np.ones((meta["rows"], meta["cols"]), dtype=np.float32),
                ((0, max(0, patch_rows - meta["rows"])), 
                 (0, max(0, patch_cols - meta["cols"])))
            ),
            "global_0_1": float(meta["global"] / 100.0),
            "split": meta["split"],
            "image_size": image_size,
        }
        
        if meta["split"] == "val":
            val_items.append(item)
        elif meta["split"] == "test":
            test_items.append(item)
        else:
            train_items.append(item)
    
    return train_items, val_items, test_items, patch_rows, patch_cols


# ============================================================================
# Metrics Computation
# ============================================================================

def _compute_spearman(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """Patch-level Spearman rank correlation"""
    pred_flat = pred.reshape(-1)[mask.reshape(-1) > 0.5]
    target_flat = target.reshape(-1)[mask.reshape(-1) > 0.5]
    
    if len(pred_flat) < 3:
        return 0.0
    
    from scipy.stats import spearmanr
    corr, _ = spearmanr(pred_flat, target_flat)
    return float(corr) if not np.isnan(corr) else 0.0


def _compute_mae(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """Mean Absolute Error"""
    pred_flat = pred.reshape(-1)[mask.reshape(-1) > 0.5]
    target_flat = target.reshape(-1)[mask.reshape(-1) > 0.5]
    return float(np.mean(np.abs(pred_flat - target_flat)))


def _compute_r2(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """R-squared for global scores"""
    pred_flat = pred.reshape(-1)[mask.reshape(-1) > 0.5]
    target_flat = target.reshape(-1)[mask.reshape(-1) > 0.5]
    
    ss_res = np.sum((target_flat - pred_flat) ** 2)
    ss_tot = np.sum((target_flat - np.mean(target_flat)) ** 2)
    
    return float(1 - ss_res / (ss_tot + 1e-8))


def _compute_kl_divergence(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, eps: float = 1e-8) -> float:
    """KL divergence between predicted and target distributions"""
    pred_flat = pred.reshape(-1)[mask.reshape(-1) > 0.5]
    target_flat = target.reshape(-1)[mask.reshape(-1) > 0.5]
    
    pred_norm = pred_flat / (pred_flat.sum() + eps)
    target_norm = target_flat / (target_flat.sum() + eps)
    
    return float(np.sum(target_norm * np.log(target_norm / (pred_norm + eps) + eps)))


def _compute_cc(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """Pearson Correlation Coefficient"""
    pred_flat = pred.reshape(-1)[mask.reshape(-1) > 0.5]
    target_flat = target.reshape(-1)[mask.reshape(-1) > 0.5]
    
    pred_centered = pred_flat - pred_flat.mean()
    target_centered = target_flat - target_flat.mean()
    
    denom = np.sqrt((pred_centered ** 2).sum() * (target_centered ** 2).sum())
    
    return float((pred_centered * target_centered).sum() / (denom + 1e-8))


def _compute_auc_judd(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, n_thresholds: int = 100) -> float:
    """AUC-Judd: Area Under ROC Curve for gaze/saliency prediction"""
    from sklearn.metrics import roc_auc_score
    
    pred_flat = pred.reshape(-1)[mask.reshape(-1) > 0.5]
    target_flat = target.reshape(-1)[mask.reshape(-1) > 0.5]
    
    binary_target = (target_flat > target_flat.mean()).astype(int)
    
    if len(np.unique(binary_target)) < 2:
        return 0.5
    
    try:
        return roc_auc_score(binary_target, pred_flat)
    except:
        return 0.5


def _compute_ade(pred_heat: np.ndarray, target_heat: np.ndarray, patch_size: int = 64) -> float:
    """Average Displacement Error for mouse prediction (approximated from heatmaps)"""
    pred_weighted = np.sum(pred_heat * np.arange(pred_heat.shape[0])[:, None], axis=(0, 1))
    pred_weighted /= (pred_heat.sum() + 1e-8)
    
    target_weighted = np.sum(target_heat * np.arange(target_heat.shape[0])[:, None], axis=(0, 1))
    target_weighted /= (target_heat.sum() + 1e-8)
    
    return float(np.sqrt(np.sum((pred_weighted - target_weighted) ** 2)) * patch_size)


def _compute_hotspot_overlap(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, k: float = 0.1) -> float:
    """Top-k hotspot overlap percentage"""
    pred_flat = pred.reshape(-1)
    target_flat = target.reshape(-1)
    mask_flat = mask.reshape(-1) > 0.5
    
    n = max(1, int(np.sum(mask_flat) * k))
    
    pred_top = set(np.argpartition(pred_flat[mask_flat], -n)[-n:])
    target_top = set(np.argpartition(target_flat[mask_flat], -n)[-n:])
    
    if len(pred_top) == 0:
        return 0.0
    
    return float(len(pred_top & target_top) / n)


# ============================================================================
# Training Functions
# ============================================================================

class _Dataset:
    def __init__(self, items):
        self.items = items
        
    def __len__(self):
        return len(self.items)
        
    def __getitem__(self, idx):
        return self.items[idx]


def _collate_factory(torch):
    def collate(batch):
        xs, ys_h, ys_m, ys_g = [], [], [], []
        ids = []
        
        for b in batch:
            x = _image_to_tensor(Path(b["image_path"]), b["image_size"])
            xs.append(x)
            ys_h.append(b["heat"])
            ys_m.append(b["heat_mask"])
            ys_g.append(b["global_0_1"])
            ids.append(b["record_id"])
        
        return {
            "pixel_values": torch.tensor(np.stack(xs), dtype=torch.float32),
            "target_heat": torch.tensor(np.stack(ys_h), dtype=torch.float32),
            "target_mask": torch.tensor(np.stack(ys_m), dtype=torch.float32),
            "target_global_0_1": torch.tensor(np.array(ys_g), dtype=torch.float32),
            "record_id": ids
        }
    return collate


def _masked_mse(pred, target, mask):
    den = torch.clamp(mask.sum(), min=1.0)
    return torch.sum(((pred - target) ** 2) * mask) / den


def _pairwise_rank_loss(pred, target, mask, rank_eps: float = 0.02, rank_samples: int = 256):
    losses = []
    bsz = pred.shape[0]
    
    for bi in range(bsz):
        pv = pred[bi].reshape(-1)
        tv = target[bi].reshape(-1)
        mv = mask[bi].reshape(-1) > 0.5
        idx = torch.where(mv)[0]
        
        if idx.numel() < 2:
            continue
            
        s = min(rank_samples, int(idx.numel() * idx.numel()))
        i = idx[torch.randint(0, idx.numel(), (s,), device=pred.device)]
        j = idx[torch.randint(0, idx.numel(), (s,), device=pred.device)]
        
        dt = tv[i] - tv[j]
        keep = torch.abs(dt) >= rank_eps
        
        if keep.sum().item() == 0:
            continue
            
        sign = torch.sign(dt[keep])
        dp = pv[i][keep] - pv[j][keep]
        losses.append(F.softplus(-sign * dp).mean())
    
    if not losses:
        return torch.tensor(0.0, device=pred.device)
    return torch.stack(losses).mean()


def _corr_loss(pred, target, mask):
    losses = []
    bsz = pred.shape[0]
    
    for bi in range(bsz):
        pv = pred[bi].reshape(-1)
        tv = target[bi].reshape(-1)
        mv = mask[bi].reshape(-1) > 0.5
        
        if mv.sum().item() < 2:
            continue
            
        p = pv[mv] - pv[mv].mean()
        t = tv[mv] - tv[mv].mean()
        den = torch.sqrt((p.pow(2).sum() + 1e-8) * (t.pow(2).sum() + 1e-8))
        corr = torch.clamp((p * t).sum() / den, -1.0, 1.0)
        losses.append(1.0 - corr)
    
    if not losses:
        return torch.tensor(1.0, device=pred.device)
    return torch.stack(losses).mean()


# ============================================================================
# Main Training Loop
# ============================================================================

def _train_backbone(
    backbone_type: str,
    backbone_id: str,
    root: Path,
    labels_csv: Path,
    out_dir: Path,
    image_size: int = 448,
    proxy_steps: int = 1500,
    batch_size: int = 4,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    val_every: int = 100,
    seed: int = 42,
    device: str = "auto",
    use_lora: bool = True,
    lora_rank: int = 16,
):
    """Train a backbone for proxy comparison"""
    
    _set_seed(seed)
    torch, nn, F, DataLoader, Dataset = _require_torch()
    
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    print(json.dumps({
        "event": "train_start",
        "backbone_type": backbone_type,
        "backbone_id": backbone_id,
        "proxy_steps": proxy_steps,
        "device": str(device)
    }))
    
    train_items, val_items, test_items, patch_rows, patch_cols = _build_splits(
        root, labels_csv, image_size, target_col="empirical_load"
    )
    
    print(f"Train: {len(train_items)}, Val: {len(val_items)}, Test: {len(test_items)}")
    
    collate_fn = _collate_factory(torch)
    train_loader = DataLoader(_Dataset(train_items), batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(_Dataset(val_items), batch_size=batch_size, shuffle=False, collate_fn=collate_fn) if val_items else None
    
    vision_hidden_size = 1024
    
    if backbone_type == "vit":
        backbone_fn = _build_vit_backbone
        vision_hidden_size = 1024
    elif backbone_type == "qwen2_vl":
        backbone_fn = _build_qwen2_vl_backbone
        vision_hidden_size = 3584
    elif backbone_type == "uix_qwen2":
        backbone_fn = _build_uix_qwen2_backbone
        vision_hidden_size = 3584
    else:
        raise ValueError(f"Unknown backbone type: {backbone_type}")
    
    backbone = backbone_fn(nn, torch, backbone_id)
    model = _build_predictor(nn, torch, backbone_type, patch_rows, patch_cols, vision_hidden_size)
    
    model.backbone = backbone
    model.to(device)
    
    if use_lora:
        try:
            from peft import LoraConfig, get_peft_model
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=2 * lora_rank,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="VISION_LANGUAGE_PROBLEM"
            )
            model.backbone = get_peft_model(model.backbone, lora_config)
            model.backbone.print_trainable_parameters()
            print(json.dumps({"event": "lora_enabled", "rank": lora_rank}))
        except ImportError:
            print(json.dumps({"event": "lora_unavailable", "warning": "Fine-tuning all parameters"}))
    
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                                   lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=proxy_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    
    history = []
    best_val_loss = float("inf")
    global_step = 0
    model.train()
    
    while global_step < proxy_steps:
        for batch in train_loader:
            if global_step >= proxy_steps:
                break
            
            x = batch["pixel_values"].to(device)
            y_h = batch["target_heat"].to(device)
            y_m = batch["target_mask"].to(device)
            y_g = batch["target_global_0_1"].to(device)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(x)
                loss_h = _masked_mse(pred["heatmap"], y_h, y_m)
                loss_g = F.smooth_l1_loss(pred["global_score"], y_g)
                loss_r = _pairwise_rank_loss(pred["heatmap"], y_h, y_m)
                loss_c = _corr_loss(pred["heatmap"], y_h, y_m)
                loss = loss_h + 0.2 * loss_g + 0.2 * loss_r + 0.5 * loss_c
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            
            if global_step % val_every == 0:
                row = {
                    "step": global_step,
                    "train_loss": float(loss.detach().cpu()),
                    "train_heat_loss": float(loss_h.detach().cpu()),
                    "train_rank_loss": float(loss_r.detach().cpu()),
                    "train_corr_loss": float(loss_c.detach().cpu()),
                }
                
                if val_loader:
                    model.eval()
                    val_losses = []
                    with torch.no_grad():
                        for vbatch in val_loader:
                            vx = vbatch["pixel_values"].to(device)
                            vy_h = vbatch["target_heat"].to(device)
                            vy_m = vbatch["target_mask"].to(device)
                            
                            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                                vpred = model(vx)
                                vl = _masked_mse(vpred["heatmap"], vy_h, vy_m)
                                val_losses.append(float(vl.detach().cpu()))
                    
                    row["val_loss"] = float(np.mean(val_losses))
                    
                    if row["val_loss"] < best_val_loss:
                        best_val_loss = row["val_loss"]
                        torch.save({
                            "state_dict": model.state_dict(),
                            "step": global_step,
                            "backbone_type": backbone_type,
                            "backbone_id": backbone_id,
                        }, out_dir / "best.pt")
                    
                    model.train()
                
                history.append(row)
                print(json.dumps(row))
    
    torch.save({
        "state_dict": model.state_dict(),
        "step": global_step,
        "backbone_type": backbone_type,
        "backbone_id": backbone_id,
        "history": history,
    }, out_dir / "final.pt")
    
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2))
    
    return history


# ============================================================================
# Evaluation
# ============================================================================

def evaluate_backbone(checkpoint_path: Path, root: Path, labels_csv: Path, 
                      out_dir: Path, backbone_type: str, device: str = "auto"):
    """Evaluate a trained backbone and compute all metrics"""
    
    torch, nn, _, _, _ = _require_torch()
    
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    _, _, _, test_items, patch_rows, patch_cols = _build_splits(
        root, labels_csv, 448, target_col="empirical_load"
    )
    
    vision_hidden_size = 1024 if backbone_type == "vit" else 3584
    
    if backbone_type == "vit":
        backbone_fn = _build_vit_backbone
    elif backbone_type == "qwen2_vl":
        backbone_fn = _build_qwen2_vl_backbone
    elif backbone_type == "uix_qwen2":
        backbone_fn = _build_uix_qwen2_backbone
    else:
        raise ValueError(f"Unknown backbone: {backbone_type}")
    
    backbone = backbone_fn(nn, torch, "")
    model = _build_predictor(nn, torch, backbone_type, patch_rows, patch_cols, vision_hidden_size)
    model.backbone = backbone
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.to(device).eval()
    
    results = {
        "backbone_type": backbone_type,
        "spearman": [],
        "mae": [],
        "r2": [],
        "kl_divergence": [],
        "cc": [],
        "auc_judd": [],
        "ade": [],
        "hotspot_overlap_5": [],
        "hotspot_overlap_10": [],
        "hotspot_overlap_20": [],
    }
    
    collate_fn = _collate_factory(torch)
    test_loader = DataLoader(_Dataset(test_items), batch_size=1, shuffle=False, collate_fn=collate_fn)
    
    with torch.no_grad():
        for batch in test_loader:
            x = batch["pixel_values"].to(device)
            y_h = batch["target_heat"].numpy()
            y_m = batch["target_mask"].numpy()
            
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(x)
            
            pred_h = pred["heatmap"].cpu().numpy()
            
            results["spearman"].append(_compute_spearman(pred_h, y_h, y_m))
            results["mae"].append(_compute_mae(pred_h, y_h, y_m))
            results["r2"].append(_compute_r2(pred_h, y_h, y_m))
            results["kl_divergence"].append(_compute_kl_divergence(pred_h, y_h, y_m))
            results["cc"].append(_compute_cc(pred_h, y_h, y_m))
            results["auc_judd"].append(_compute_auc_judd(pred_h, y_h, y_m))
            results["ade"].append(_compute_ade(pred_h, y_h))
            results["hotspot_overlap_5"].append(_compute_hotspot_overlap(pred_h, y_h, y_m, 0.05))
            results["hotspot_overlap_10"].append(_compute_hotspot_overlap(pred_h, y_h, y_m, 0.10))
            results["hotspot_overlap_20"].append(_compute_hotspot_overlap(pred_h, y_h, y_m, 0.20))
    
    summary = {
        "backbone_type": backbone_type,
        "n_samples": len(test_items),
        "spearman_mean": float(np.mean(results["spearman"])),
        "spearman_std": float(np.std(results["spearman"])),
        "mae_mean": float(np.mean(results["mae"])),
        "mae_std": float(np.std(results["mae"])),
        "r2_mean": float(np.mean(results["r2"])),
        "r2_std": float(np.std(results["r2"])),
        "kl_divergence_mean": float(np.mean(results["kl_divergence"])),
        "cc_mean": float(np.mean(results["cc"])),
        "auc_judd_mean": float(np.mean(results["auc_judd"])),
        "ade_mean": float(np.mean(results["ade"])),
        "hotspot_overlap_5_mean": float(np.mean(results["hotspot_overlap_5"])),
        "hotspot_overlap_10_mean": float(np.mean(results["hotspot_overlap_10"])),
        "hotspot_overlap_20_mean": float(np.mean(results["hotspot_overlap_20"])),
    }
    
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "evaluation_results.json").write_text(json.dumps(summary, indent=2))
    
    return summary


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Backbone comparison for UI load prediction")
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    train_parser = subparsers.add_parser("train", help="Train a backbone")
    train_parser.add_argument("--backbone-type", required=True, 
                            choices=["vit", "qwen2_vl", "uix_qwen2"],
                            help="Type of backbone to train")
    train_parser.add_argument("--backbone-id", required=True,
                            help="HuggingFace model ID or path")
    train_parser.add_argument("--proxy-steps", type=int, default=1500,
                            help="Number of training steps for proxy evaluation")
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--lr", type=float, default=1e-4)
    train_parser.add_argument("--lora", action="store_true", default=True,
                            help="Use LoRA for efficient fine-tuning")
    train_parser.add_argument("--lora-rank", type=int, default=16)
    train_parser.add_argument("--no-lora", action="store_true")
    train_parser.add_argument("--out-dir", required=True)
    train_parser.add_argument("--seed", type=int, default=42)
    
    eval_parser = subparsers.add_parser("eval", help="Evaluate a trained backbone")
    eval_parser.add_argument("--checkpoint", required=True)
    eval_parser.add_argument("--backbone-type", required=True)
    eval_parser.add_argument("--out-dir", required=True)
    
    parser.add_argument("--root", default="/home/faria-ahmed/BadUI/AdSERP")
    parser.add_argument("--labels-csv", default="/home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--device", default="auto")
    
    args = parser.parse_args()
    
    root = Path(args.root)
    labels_csv = Path(args.labels_csv)
    
    if args.command == "train":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        
        use_lora = args.lora and not args.no_lora
        
        _train_backbone(
            backbone_type=args.backbone_type,
            backbone_id=args.backbone_id,
            root=root,
            labels_csv=labels_csv,
            out_dir=out_dir,
            image_size=args.image_size,
            proxy_steps=args.proxy_steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device=args.device,
            use_lora=use_lora,
            lora_rank=args.lora_rank,
        )
        
    elif args.command == "eval":
        out_dir = Path(args.out_dir)
        summary = evaluate_backbone(
            checkpoint_path=Path(args.checkpoint),
            root=root,
            labels_csv=labels_csv,
            out_dir=out_dir,
            backbone_type=args.backbone_type,
            device=args.device,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
