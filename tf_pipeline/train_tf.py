"""
train_keras.py  —  PicoSAM3 TF/Keras Training Pipeline
========================================================
TF/Keras equivalent of train.py. Faithful 1:1 rewrite for direct
comparison between PyTorch (IMX500) and TF/Keras (Coral) results.

Same training setup as train.py:
  - Same loss functions (bce_dice_loss, mse_dice_loss, area_loss)
  - Same AdamW optimizer with linear LR warmup
  - Same gradient clipping (max_norm=1.0)
  - Same evaluation metric (global intersection/union mIoU)
  - Same checkpoint naming convention
  - Same W&B logging structure

Checkpoints saved to: checkpoints_tf/

Usage:
    # Baseline (GT only):
    python train_tf.py --mode baseline

    # Distillation with SAM3 teacher:
    python train_tf.py --mode distill --teacher sam3
    python train_tf.py --mode distill --teacher sam3 --variant narrow
    python train_tf.py --mode distill --teacher sam3 --variant wide

    # Distillation with SAM2 teacher:
    python train_tf.py --mode distill --teacher sam2

    # Custom experiment name:
    python train_tf.py --mode baseline --name my_experiment

Dependencies:
    pip install tensorflow pycocotools tqdm pillow wandb numpy torch
    (torch needed only for loading teacher .pt cache files)
"""

import os
import sys
import time
import argparse
import numpy as np
import random
import tensorflow as tf
import wandb
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Your TF/Keras modules ─────────────────────────────────────────────────────
from model_tf   import build_picosam3
from dataset_tf import PicoSAMDataset, build_tf_dataset
from utils_tf   import bce_dice_loss, mse_dice_loss, area_loss, steeper_sigmoid, compute_batch_miou
from config        import (
    COCO_ROOT, CACHE_DIR_SAM2, CACHE_DIR_SAM3,
    IMAGE_SIZE, BATCH_SIZE, NUM_WORKERS,
    LR, WARMUP_STEPS, NUM_EPOCHS,
    SUBSET_FRACTION, TAU, RHO, AREA_WEIGHT,
)

# ── Checkpoint directory ──────────────────────────────────────────────────────
CHECKPOINT_DIR = "checkpoints_tf"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# =============================================================================
# DETERMINISM
# =============================================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

SEED = 42
set_seed(SEED)


# =============================================================================
# LOSS FUNCTION
# =============================================================================

def compute_loss(pred_logits, gt_mask, teacher_logits, teacher_scores):
    """
    Paper eq. 9:  L_total = α·L_teacher + (1-α)·L_gt + 0.4·L_area

    Identical structure to train.py compute_loss.
    α = mean teacher confidence score for the batch (0 in baseline mode).

    Note: pred_logits are raw — temperature scaling applied inside loss fns.
    Note: all tensors are NHWC (B, H, W, 1) in TF/Keras.
    """
    alpha = float(tf.reduce_mean(teacher_scores).numpy())

    # L_gt: hard supervision from binary GT
    L_gt = bce_dice_loss(pred_logits, gt_mask, tau=TAU)

    # L_teacher: soft distillation from cached teacher logits
    if alpha > 0.0:
        L_teacher = mse_dice_loss(pred_logits, teacher_logits, tau=TAU)
    else:
        L_teacher = tf.constant(0.0)

    # L_area: area-preservation regulariser
    L_area = area_loss(pred_logits, gt_mask, min_ratio=RHO)

    # Adaptive blending
    total = (1.0 - alpha) * L_gt + alpha * L_teacher + AREA_WEIGHT * L_area

    return total, {
        "loss_total":   float(total),
        "loss_gt":      float(L_gt),
        "loss_teacher": float(L_teacher),
        "loss_area":    float(L_area),
        "alpha":        alpha,
    }


# =============================================================================
# EVALUATION  —  global accumulation (identical to train.py)
# =============================================================================

def evaluate_miou(model, val_dataset, batch_size):
    """
    Compute mean IoU over the full validation set.
    Uses global intersection/union accumulation — same as train.py.
    """
    # val_tf_ds = build_tf_dataset(val_dataset, batch_size=batch_size, shuffle=False)
    val_tf_ds = build_tf_dataset(val_dataset, batch_size=batch_size, shuffle=False,
                              mode="baseline", teacher_name=None, split="val")

    total_intersection = 0
    total_union        = 0

    for imgs, masks, _, _ in tqdm(val_tf_ds, desc="Validating", leave=False):
        pred_logits = model(imgs, training=False)   # (B, H, W, 1)
        i, u        = compute_batch_miou(pred_logits, masks)
        total_intersection += i
        total_union        += u

    miou = (total_intersection / total_union) * 100.0 if total_union > 0 else 0.0
    return float(miou)


# =============================================================================
# DATALOADER BUILDER
# =============================================================================

def build_datasets(mode, teacher_name=None):
    """Returns (train_dataset, val_dataset) as PicoSAMDataset instances."""
    require_cache = (mode == "distill")

    if teacher_name == "sam2":
        cache_dir = CACHE_DIR_SAM2
    elif teacher_name == "sam3":
        cache_dir = CACHE_DIR_SAM3
    else:
        cache_dir = CACHE_DIR_SAM3   # unused in baseline mode

    train_ds = PicoSAMDataset(
        image_root      = os.path.join(COCO_ROOT, "train2017"),
        annotation_file = os.path.join(COCO_ROOT, "annotations", "instances_train2017.json"),
        image_size      = IMAGE_SIZE,
        cache_dir       = cache_dir,
        require_cache   = require_cache,
        subset_fraction = SUBSET_FRACTION if SUBSET_FRACTION < 1.0 else None,
    )

    val_ds = PicoSAMDataset(
        image_root      = os.path.join(COCO_ROOT, "val2017"),
        annotation_file = os.path.join(COCO_ROOT, "annotations", "instances_val2017.json"),
        image_size      = IMAGE_SIZE,
        cache_dir       = cache_dir,
        require_cache   = False,
        subset_fraction = None,
    )

    return train_ds, val_ds


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train(experiment_name, mode, teacher_name=None, variant="baseline"):
    print(f"\n{'='*62}")
    print(f"  Experiment : {experiment_name}")
    print(f"  Mode       : {mode}")
    print(f"  Teacher    : {teacher_name or 'None (baseline)'}")
    print(f"  Variant    : {variant}")
    print(f"  TAU        : {TAU}")
    print(f"  Batch size : {BATCH_SIZE}")
    print(f"{'='*62}\n")

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb.init(
        project = "PicoSAM3_TF",
        name    = experiment_name,
        config  = {
            "mode":         mode,
            "teacher":      teacher_name,
            "tau":          TAU,
            "rho":          RHO,
            "area_weight":  AREA_WEIGHT,
            "lr":           LR,
            "warmup_steps": WARMUP_STEPS,
            "batch_size":   BATCH_SIZE,
            "epochs":       NUM_EPOCHS,
            "subset":       SUBSET_FRACTION,
            "image_size":   IMAGE_SIZE,
            "framework":    "tensorflow",
        },
        reinit = True,
    )

    # ── Data ─────────────────────────────────────────────────────────────────
    train_dataset, val_dataset = build_datasets(mode, teacher_name)

    # train_tf_ds   = build_tf_dataset(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    train_tf_ds = build_tf_dataset(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                                mode=mode, teacher_name=teacher_name, split="train")

    steps_per_epoch = len(train_dataset) // BATCH_SIZE
    total_steps     = steps_per_epoch * NUM_EPOCHS

    print(f"Train annotations     : {len(train_dataset):,}")
    print(f"Val   annotations     : {len(val_dataset):,}")
    print(f"Train steps / epoch   : {steps_per_epoch:,}")
    print(f"Total training steps  : {total_steps:,}\n")

    # ── Model ─────────────────────────────────────────────────────────────────
    # model    = build_picosam3(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    if variant == "narrow":
        from model_tf import build_picosam3_narrow
        model = build_picosam3_narrow()
    elif variant == "wide":
        from model_tf import build_picosam3_wide
        model = build_picosam3_wide()
    else:
        model = build_picosam3(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    n_params = model.count_params()
    print(f"Model parameters: {n_params/1e6:.3f}M\n")

    # ── Optimizer — AdamW with initial LR=0 (warmup applied manually) ─────────
    # TF AdamW: weight_decay is L2 regularization coefficient
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate = LR,
        weight_decay  = 1e-4,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    global_step = 0
    best_miou   = 0.0
    t_start     = time.time()

    for epoch in range(NUM_EPOCHS):
        running = {k: 0.0 for k in ["loss_total", "loss_gt", "loss_teacher", "loss_area"]}
        log_interval = 50

        pbar = tqdm(train_tf_ds, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", dynamic_ncols=True)

        for imgs, masks, teacher_logits, teacher_scores in pbar:

            # ── Linear LR warmup (same as train.py) ──────────────────────────
            if global_step < WARMUP_STEPS:
                lr_scale = (global_step + 1) / WARMUP_STEPS
                optimizer.learning_rate.assign(LR * lr_scale)
            else:
                optimizer.learning_rate.assign(LR)

            # ── Forward + backward ────────────────────────────────────────────
            with tf.GradientTape() as tape:
                pred_logits        = model(imgs, training=True)
                loss, loss_dict    = compute_loss(
                    pred_logits, masks, teacher_logits, teacher_scores
                )

            # ── Gradient clipping + update (same as train.py max_norm=1.0) ───
            grads = tape.gradient(loss, model.trainable_variables)
            grads, _ = tf.clip_by_global_norm(grads, clip_norm=1.0)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

            global_step += 1

            # Accumulate for logging
            for k in running:
                running[k] += loss_dict[k]

            # ── Periodic console + W&B log ────────────────────────────────────
            if global_step % log_interval == 0:
                avg     = {k: v / log_interval for k, v in running.items()}
                elapsed = (time.time() - t_start) / 60
                eta     = (elapsed / global_step) * (total_steps - global_step)

                pbar.set_postfix({
                    "loss":    f"{avg['loss_total']:.4f}",
                    "L_gt":    f"{avg['loss_gt']:.3f}",
                    "L_teach": f"{avg['loss_teacher']:.3f}",
                    "alpha":   f"{loss_dict['alpha']:.2f}",
                    "ETA":     f"{eta:.0f}m",
                })

                wandb.log({
                    "train/loss_total":   avg["loss_total"],
                    "train/loss_gt":      avg["loss_gt"],
                    "train/loss_teacher": avg["loss_teacher"],
                    "train/loss_area":    avg["loss_area"],
                    "train/alpha":        loss_dict["alpha"],
                    "train/lr":           float(optimizer.learning_rate),
                    "step":               global_step,
                })

                running = {k: 0.0 for k in running}

        # ── End-of-epoch validation ───────────────────────────────────────────
        print(f"\nRunning end-of-epoch validation...")
        miou      = evaluate_miou(model, val_dataset, BATCH_SIZE)
        elapsed_h = (time.time() - t_start) / 3600
        print(f"  Epoch {epoch+1} mIoU : {miou:.2f}%  (best so far: {best_miou:.2f}%)")
        print(f"  Elapsed             : {elapsed_h:.2f}h")

        wandb.log({
            "val/miou": miou,
            "epoch":    epoch + 1,
        })

        # ── Save best checkpoint ──────────────────────────────────────────────
        if miou > best_miou:
            best_miou = miou
            # best_path = os.path.join(CHECKPOINT_DIR, f"{experiment_name}_best")
            # model.save(best_path + ".keras")
            # model.export(best_path + "_saved_model")
            best_path = os.path.join(CHECKPOINT_DIR, f"{experiment_name}_best")
            model.save(best_path + ".keras")                          # for reloading in training
            tf.saved_model.save(model, best_path + "_saved_model")   # for TFLite conversion
            print(f"  ✓ Best model saved → {best_path}  (mIoU: {miou:.2f}%)")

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
    parser = argparse.ArgumentParser(description="PicoSAM3 TF/Keras Training Pipeline")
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
        "--variant",
        choices=["baseline", "narrow", "wide"],
        default="baseline",
        help="Model variant: baseline, narrow, or wide"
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

    # Auto-generate experiment name (same convention as train.py)
    if args.name:
        experiment_name = args.name
    elif args.mode == "baseline":
        experiment_name = f"picosam3_tf_baseline_{args.variant}"
    else:
        experiment_name = f"picosam3_tf_distill_{args.teacher}_tau{TAU}_{args.variant}"

    train(
    experiment_name = experiment_name,
    mode            = args.mode,
    teacher_name    = args.teacher,
    variant         = args.variant,
    )