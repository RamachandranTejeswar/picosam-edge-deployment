
import os
import sys
import time
import argparse
import numpy as np
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Your own modules ──────────────────────────────────────────────────────────
from model import PicoSAM3
from dataset import PicoSAMDataset, custom_collate
from utils import bce_dice_loss, mse_dice_loss, area_loss, steeper_sigmoid
from config import *

# =============================================================================
# ENSURING DETERMINISM
# =============================================================================

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Makes CuDNN deterministic (important for reproducibility)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

SEED = 42
set_seed(SEED)


# =============================================================================
# LOSS FUNCTION
# =============================================================================

def compute_loss(pred_logits, gt_mask, teacher_logits, teacher_scores):
    """
    Paper eq. 9:  L_total = α·L_teacher + (1-α)·L_gt + 0.4·L_area

    α  = mean teacher confidence score for the batch (0 in baseline mode).

    L_teacher  (eq. 6): MSE + Dice between temperature-scaled student & teacher.
    L_gt       (eq. 7): BCE + Dice between student prediction and binary GT.
    L_area     (eq. 8): penalises masks smaller than ρ=40% of GT area.

    Key implementation note
    -----------------------
    Temperature scaling (τ=5) is applied ONCE, inside each loss function via
    steeper_sigmoid().  Do NOT pre-scale logits before passing them in.
    """
    alpha = teacher_scores.mean().item()   # scalar in [0, 1]; 0 for baseline

    # ── L_gt : hard supervision from binary ground-truth ─────────────────────
    # bce_dice_loss internally applies steeper_sigmoid (τ=5) to pred_logits
    L_gt = bce_dice_loss(pred_logits, gt_mask, tau=TAU)

    # ── L_teacher : soft distillation from cached teacher logits ─────────────
    # mse_dice_loss internally applies steeper_sigmoid (τ=5) to both tensors
    # Only meaningful when alpha > 0 (distill mode); computed anyway because
    # the forward pass is cheap and avoids a conditional graph break.
    if alpha > 0.0:
        L_teacher = mse_dice_loss(pred_logits, teacher_logits, tau=TAU)
    else:
        L_teacher = torch.tensor(0.0, device=pred_logits.device)

    # ── L_area : area-preservation regulariser ────────────────────────────────
    L_area = area_loss(pred_logits, gt_mask, min_ratio=RHO)

    # ── Adaptive blending (curriculum-style) ─────────────────────────────────
    total = (1.0 - alpha) * L_gt + alpha * L_teacher + AREA_WEIGHT * L_area

    return total, {
        "loss_total":   total.item(),
        "loss_gt":      L_gt.item(),
        "loss_teacher": L_teacher.item(),
        "loss_area":    L_area.item(),
        "alpha":        alpha,
    }


# =============================================================================
# EVALUATION  —  global accumulation (correct mIoU)
# =============================================================================

def evaluate_miou(model, val_loader, device):

    model.eval()
    total_intersection = 0
    total_union        = 0

    with torch.no_grad():
        for imgs, masks, teacher_logits, teacher_scores in tqdm(
            val_loader, desc="Validating", leave=False
        ):
            imgs  = imgs.to(device)
            masks = masks.to(device)

            pred_logits  = model(imgs)                              # (B,1,H,W)
            pred_probs   = steeper_sigmoid(pred_logits)             # (B,1,H,W)

            pred_binary  = (pred_probs  > 0.5).cpu().numpy()       # bool array
            gt_binary    = (masks       > 0.5).cpu().numpy()

            total_intersection += np.logical_and(pred_binary, gt_binary).sum()
            total_union        += np.logical_or(pred_binary, gt_binary).sum()

    model.train()
    miou = (total_intersection / total_union) * 100.0 if total_union > 0 else 0.0
    return float(miou)


# =============================================================================
# DATALOADER BUILDER
# =============================================================================

def build_dataloaders(mode, teacher_name=None):

    require_cache = (mode == "distill")

    if teacher_name == "sam2":
        cache_dir = CACHE_DIR_SAM2
    elif teacher_name == "sam3":
        cache_dir = CACHE_DIR_SAM3
    else:
        cache_dir = CACHE_DIR_SAM3   # unused in baseline mode

    # ── Training set ─────────────────────────────────────────────────────────
    train_ds = PicoSAMDataset(
        image_root      = os.path.join(COCO_ROOT, "train2017"),
        annotation_file = os.path.join(COCO_ROOT, "annotations", "instances_train2017.json"),
        image_size      = IMAGE_SIZE,
        cache_dir       = cache_dir,
        require_cache   = require_cache,
        subset_fraction = SUBSET_FRACTION if SUBSET_FRACTION < 1.0 else None,
    )

    # ── Validation set (always require_cache=False — only GT needed) ──────────
    val_ds = PicoSAMDataset(
        image_root      = os.path.join(COCO_ROOT, "val2017"),
        annotation_file = os.path.join(COCO_ROOT, "annotations", "instances_val2017.json"),
        image_size      = IMAGE_SIZE,
        cache_dir       = cache_dir,
        require_cache   = False,
        subset_fraction = None,     # always full val set for accurate mIoU
    )

    train_loader = DataLoader(
        train_ds,
        batch_size  = BATCH_SIZE,
        shuffle     = True,
        num_workers = NUM_WORKERS,
        pin_memory  = True,
        drop_last   = True,         # keeps batch sizes uniform for stable α
        collate_fn  = custom_collate,
        worker_init_fn=seed_worker,
    generator=torch.Generator().manual_seed(SEED),
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size  = BATCH_SIZE,
        shuffle     = False,
        num_workers = NUM_WORKERS,
        pin_memory  = True,
        collate_fn  = custom_collate,
        worker_init_fn=seed_worker,   
        generator=torch.Generator().manual_seed(SEED),
    )

    return train_loader, val_loader


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train(experiment_name, mode, teacher_name=None):
    print(f"\n{'='*62}")
    print(f"  Experiment : {experiment_name}")
    print(f"  Mode       : {mode}")
    print(f"  Teacher    : {teacher_name or 'None (baseline)'}")
    print(f"  TAU        : {TAU}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"  Device     : {DEVICE}")
    print(f"{'='*62}\n")

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb.init(
        project = "PicoSAM3",
        name    = experiment_name,
        config  = {
            "mode":          mode,
            "teacher":       teacher_name,
            "tau":           TAU,
            "rho":           RHO,
            "area_weight":   AREA_WEIGHT,
            "lr":            LR,
            "warmup_steps":  WARMUP_STEPS,
            "batch_size":    BATCH_SIZE,
            "epochs":        NUM_EPOCHS,
            "subset":        SUBSET_FRACTION,
            "image_size":    IMAGE_SIZE,
        },
        reinit = True,
    )

    # ── Data ─────────────────────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(mode, teacher_name)
    total_steps = len(train_loader) * NUM_EPOCHS
    print(f"Train batches / epoch : {len(train_loader):,}")
    print(f"Val   batches         : {len(val_loader):,}")
    print(f"Total training steps  : {total_steps:,}\n")

    # ── Model ─────────────────────────────────────────────────────────────────
    model    = PicoSAM3().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.3f}M\n")

    # ── Optimiser ─────────────────────────────────────────────────────────────
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    # ── Training loop ─────────────────────────────────────────────────────────
    model.train()
    global_step  = 0
    best_miou    = 0.0
    t_start      = time.time()

    for epoch in range(NUM_EPOCHS):
        running = {k: 0.0 for k in ["loss_total","loss_gt","loss_teacher","loss_area"]}
        log_interval = 50   # print & log every N steps

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", dynamic_ncols=True)

        for imgs, masks, teacher_logits, teacher_scores in pbar:

            # ── Move to device ────────────────────────────────────────────────
            imgs           = imgs.to(DEVICE, non_blocking=True)
            masks          = masks.to(DEVICE, non_blocking=True)
            teacher_logits = teacher_logits.to(DEVICE, non_blocking=True)
            teacher_scores = teacher_scores.to(DEVICE, non_blocking=True)

            # ── Linear LR warmup ─────────────────────────────────────────────
            if global_step < WARMUP_STEPS:
                lr_scale = (global_step + 1) / WARMUP_STEPS
                for pg in optimizer.param_groups:
                    pg["lr"] = LR * lr_scale

            # ── Forward ───────────────────────────────────────────────────────
            pred_logits = model(imgs)

            # ── Loss  ─────────────────────────────────────────────────────────
            # IMPORTANT: pass raw logits directly — temperature scaling (τ=5)
            # is applied inside bce_dice_loss and mse_dice_loss via
            # steeper_sigmoid(). Do NOT pre-scale here.
            loss, loss_dict = compute_loss(
                pred_logits,
                masks,
                teacher_logits,
                teacher_scores,
            )

            # ── Backward ──────────────────────────────────────────────────────
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            global_step += 1

            # Accumulate for logging
            for k in running:
                running[k] += loss_dict[k]

            # ── Periodic console + W&B log ────────────────────────────────────
            if global_step % log_interval == 0:
                avg = {k: v / log_interval for k, v in running.items()}
                elapsed = (time.time() - t_start) / 60
                eta     = (elapsed / global_step) * (total_steps - global_step)

                pbar.set_postfix({
                    "loss":      f"{avg['loss_total']:.4f}",
                    "L_gt":      f"{avg['loss_gt']:.3f}",
                    "L_teach":   f"{avg['loss_teacher']:.3f}",
                    "alpha":     f"{loss_dict['alpha']:.2f}",
                    "ETA":       f"{eta:.0f}m",
                })

                wandb.log({
                    "train/loss_total":   avg["loss_total"],
                    "train/loss_gt":      avg["loss_gt"],
                    "train/loss_teacher": avg["loss_teacher"],
                    "train/loss_area":    avg["loss_area"],
                    "train/alpha":        loss_dict["alpha"],
                    "train/lr":           optimizer.param_groups[0]["lr"],
                    "step":               global_step,
                })

                running = {k: 0.0 for k in running}

        # ── End-of-epoch validation ───────────────────────────────────────────
        print(f"\nRunning end-of-epoch validation...")
        miou = evaluate_miou(model, val_loader, DEVICE)
        elapsed_h = (time.time() - t_start) / 3600
        print(f"  Epoch {epoch+1} mIoU : {miou:.2f}%  (best so far: {best_miou:.2f}%)")
        print(f"  Elapsed             : {elapsed_h:.2f}h")

        wandb.log({
            "val/miou":  miou,
            "epoch":     epoch + 1,
        })

        if miou > best_miou:
            best_miou = miou
            best_path = os.path.join(CHECKPOINT_DIR, f"{experiment_name}_best.pth")
            torch.save({
                "epoch":       epoch + 1,
                "miou":        miou,
                "model_state": model.state_dict(),
                "config": {
                    "mode":         mode,
                    "teacher":      teacher_name,
                    "tau":          TAU,
                    "subset":       SUBSET_FRACTION,
                },
            }, best_path)
            print(f"Best model saved at {best_path}  (mIoU: {miou:.2f}%)")

    total_time = (time.time() - t_start) / 3600
    print(f"\n{'='*62}")
    print(f"Training complete : {total_time:.2f}h")
    print(f"Best mIoU         : {best_miou:.2f}%")
    print(f"{'='*62}\n")

    wandb.finish()
    return best_miou


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PicoSAM3 Training Pipeline")
    parser.add_argument(
        "--mode",
        choices=["baseline", "distill"],
        default="baseline",
        help="baseline: GT-only.  distill: knowledge distillation.",
    )
    parser.add_argument(
        "--teacher",
        choices=["sam2", "sam3"],
        default=None,
        help="Which teacher cache to use. Required when mode=distill.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Override the auto-generated experiment name.",
    )
    args = parser.parse_args()

    if args.mode == "distill" and args.teacher is None:
        parser.error("--teacher is required when mode=distill")

    # Auto-generate a descriptive experiment name
    if args.name:
        experiment_name = args.name
    elif args.mode == "baseline":
        experiment_name = "picosam3_baseline"
    else:
        experiment_name = f"picosam3_distill_{args.teacher}_tau{TAU}"

    train(
        experiment_name = experiment_name,
        mode            = args.mode,
        teacher_name    = args.teacher,
    )