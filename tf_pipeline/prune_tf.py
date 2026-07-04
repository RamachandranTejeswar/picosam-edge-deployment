"""
prune_tf.py  —  PicoSAM3 Structured Channel Pruning (TF/Keras)
==================================================================
TF/Keras equivalent of prune.py. Faithful 1:1 rewrite for direct
comparison between PyTorch (IMX500) and TF/Keras (Coral) results.

Same pruning strategy as prune.py:
  - L1-norm channel importance scoring on pointwise (1x1) conv
  - Structured channel pruning (physically removes channels)
  - Skip connection consistency maintained
  - 1 epoch fine-tuning after pruning
  - Same experiments: P-10, P-20, P-30

Architecture matches final model_tf.py:
  - Bottleneck: two regular depthwise blocks (btn1, btn2), no dilated conv
  - Decoder: UpSampling2D directly followed by depthwise block (no up_conv)
  - ECA block removed for Edge TPU compatibility

Checkpoints saved to: checkpoints_tf/

Usage
-----
    python prune_tf.py --ratio 0.1 --checkpoint checkpoints_tf/picosam3_tf_distill_sam3_tau5.0_best.keras
    python prune_tf.py --ratio all --checkpoint checkpoints_tf/picosam3_tf_distill_sam3_tau5.0_best.keras
    python prune_tf.py --ratio 0.1 --checkpoint checkpoints_tf/pruned_tf_p10_best.keras --eval_only
"""

import os
import sys
import time
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import wandb
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_tf   import build_picosam3
from dataset_tf import PicoSAMDataset, build_tf_dataset
from utils_tf   import bce_dice_loss, area_loss, compute_batch_miou
from config     import (
    COCO_ROOT, CACHE_DIR_SAM3, IMAGE_SIZE, BATCH_SIZE,
    LR, SUBSET_FRACTION, TAU, RHO, AREA_WEIGHT, WARMUP_STEPS,
)

PRUNE_RATIOS      = [0.1, 0.2, 0.3]
FINETUNE_EPOCHS   = 1
FINETUNE_LR       = 3e-4
CHECKPOINT_DIR_TF = "checkpoints_tf"
os.makedirs(CHECKPOINT_DIR_TF, exist_ok=True)


# =============================================================================
# UTILITIES
# =============================================================================

def load_model_from_checkpoint(checkpoint_path):
    if not checkpoint_path.endswith('.keras'):
        keras_path = checkpoint_path.replace('_saved_model', '').rstrip('/') + '.keras'
    else:
        keras_path = checkpoint_path
    model = tf.keras.models.load_model(keras_path)
    model.trainable = True
    return model


def count_parameters(model):
    return model.count_params()


def model_size_mb(model):
    return count_parameters(model) * 4 / 1024**2


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_miou(model, val_dataset, batch_size):
    val_tf_ds = build_tf_dataset(
        val_dataset, batch_size=batch_size, shuffle=False,
        mode="baseline", teacher_name=None, split="val"
    )
    total_intersection = 0
    total_union        = 0

    for imgs, masks, _, _ in tqdm(val_tf_ds, desc="  Evaluating", leave=False):
        pred_logits = model(imgs, training=False)
        i, u        = compute_batch_miou(pred_logits, masks)
        total_intersection += i
        total_union        += u

    miou = (total_intersection / total_union * 100.0) if total_union > 0 else 0.0
    return float(miou)


# =============================================================================
# DATASET BUILDER
# =============================================================================

def build_datasets():
    train_ds = PicoSAMDataset(
        image_root      = os.path.join(COCO_ROOT, "train2017"),
        annotation_file = os.path.join(COCO_ROOT, "annotations", "instances_train2017.json"),
        image_size      = IMAGE_SIZE,
        cache_dir       = CACHE_DIR_SAM3,
        require_cache   = False,
        subset_fraction = SUBSET_FRACTION if SUBSET_FRACTION < 1.0 else None,
    )
    val_ds = PicoSAMDataset(
        image_root      = os.path.join(COCO_ROOT, "val2017"),
        annotation_file = os.path.join(COCO_ROOT, "annotations", "instances_val2017.json"),
        image_size      = IMAGE_SIZE,
        cache_dir       = CACHE_DIR_SAM3,
        require_cache   = False,
        subset_fraction = None,
    )
    return train_ds, val_ds


# =============================================================================
# CHANNEL IMPORTANCE SCORING
# =============================================================================

def compute_channel_importance(kernel):
    importance = np.abs(kernel).sum(axis=(0, 1, 2))
    indices    = np.argsort(importance)
    return importance, indices


def get_channels_to_keep(kernel, prune_ratio):
    out_c        = kernel.shape[-1]
    n_prune      = max(1, int(out_c * prune_ratio))
    _, indices   = compute_channel_importance(kernel)
    keep_indices = np.sort(indices[n_prune:])
    return keep_indices, len(keep_indices)


# =============================================================================
# PRUNED LAYER CONSTRUCTION
# =============================================================================

def prune_conv2d_output_channels(layer, keep_indices):
    kernel = layer.get_weights()[0]
    bias   = layer.get_weights()[1] if layer.use_bias else None
    new_kernel = kernel[:, :, :, keep_indices]
    new_layer = layers.Conv2D(
        filters=len(keep_indices), kernel_size=layer.kernel_size,
        strides=layer.strides, padding=layer.padding,
        dilation_rate=layer.dilation_rate, use_bias=layer.use_bias,
        name=layer.name,
    )
    in_channels = kernel.shape[2]
    new_layer(tf.zeros((1, 1, 1, in_channels)))
    new_weights = [new_kernel]
    if bias is not None:
        new_weights.append(bias[keep_indices])
    new_layer.set_weights(new_weights)
    return new_layer


def prune_conv2d_input_channels(layer, keep_indices):
    kernel = layer.get_weights()[0]
    bias   = layer.get_weights()[1] if layer.use_bias else None
    new_kernel = kernel[:, :, keep_indices, :]
    new_layer = layers.Conv2D(
        filters=layer.filters, kernel_size=layer.kernel_size,
        strides=layer.strides, padding=layer.padding,
        dilation_rate=layer.dilation_rate, use_bias=layer.use_bias,
        name=layer.name,
    )
    new_layer(tf.zeros((1, 1, 1, len(keep_indices))))
    new_weights = [new_kernel]
    if bias is not None:
        new_weights.append(bias)
    new_layer.set_weights(new_weights)
    return new_layer


def prune_depthwise_conv2d_channels(layer, keep_indices):
    kernel = layer.get_weights()[0]
    bias   = layer.get_weights()[1] if layer.use_bias else None
    new_kernel = kernel[:, :, keep_indices, :]
    new_layer = layers.DepthwiseConv2D(
        kernel_size=layer.kernel_size, strides=layer.strides,
        padding=layer.padding, dilation_rate=layer.dilation_rate,
        use_bias=layer.use_bias, name=layer.name,
    )
    new_layer(tf.zeros((1, 1, 1, len(keep_indices))))
    new_weights = [new_kernel]
    if bias is not None:
        new_weights.append(bias[keep_indices])
    new_layer.set_weights(new_weights)
    return new_layer


def prune_batchnorm(layer, keep_indices):
    weights = layer.get_weights()
    new_layer = layers.BatchNormalization(
        epsilon=layer.epsilon, momentum=layer.momentum, name=layer.name,
    )
    new_layer(tf.zeros((1, 1, 1, len(keep_indices))), training=False)
    new_layer.set_weights([w[keep_indices] for w in weights])
    return new_layer


# =============================================================================
# DEPTHWISE SEPARABLE BLOCK PRUNING
# =============================================================================

def prune_depthwise_block(model, dw_name, pw_name, bn_dw_name, bn_pw_name,
                           prune_ratio, in_channels_keep=None):
    dw_layer = model.get_layer(dw_name)
    pw_layer = model.get_layer(pw_name)
    bn_dw    = model.get_layer(bn_dw_name)
    bn_pw    = model.get_layer(bn_pw_name)
    pruned_layers = {}

    if in_channels_keep is not None:
        dw_layer = prune_depthwise_conv2d_channels(dw_layer, in_channels_keep)
        bn_dw    = prune_batchnorm(bn_dw, in_channels_keep)
        pw_layer = prune_conv2d_input_channels(pw_layer, in_channels_keep)

    pw_kernel               = pw_layer.get_weights()[0]
    out_keep, _             = get_channels_to_keep(pw_kernel, prune_ratio)
    pw_layer_pruned         = prune_conv2d_output_channels(pw_layer, out_keep)
    bn_pw_pruned            = prune_batchnorm(bn_pw, out_keep)

    pruned_layers[dw_name]    = dw_layer
    pruned_layers[bn_dw_name] = bn_dw
    pruned_layers[pw_name]    = pw_layer_pruned
    pruned_layers[bn_pw_name] = bn_pw_pruned

    return pruned_layers, out_keep


# =============================================================================
# FULL MODEL PRUNING
# =============================================================================

def prune_picosam3_keras(model, prune_ratio):
    print(f"\n  Pruning at ratio {prune_ratio:.0%}")
    print(f"  Original parameters: {count_parameters(model)/1e6:.3f}M")

    replacements = {}

    # ── Encoder Stage 1 ───────────────────────────────────────────────────────
    pruned, keep1 = prune_depthwise_block(
        model, 'enc1_dw', 'enc1_pw', 'enc1_dw_bn', 'enc1_pw_bn',
        prune_ratio, in_channels_keep=None
    )
    replacements.update(pruned)

    down1 = prune_conv2d_input_channels(model.get_layer('down1'), keep1)
    down1_keep, _ = get_channels_to_keep(down1.get_weights()[0], prune_ratio)
    down1 = prune_conv2d_output_channels(down1, down1_keep)
    replacements['down1'] = down1

    # ── Encoder Stage 2 ───────────────────────────────────────────────────────
    pruned, keep2 = prune_depthwise_block(
        model, 'enc2_dw', 'enc2_pw', 'enc2_dw_bn', 'enc2_pw_bn',
        prune_ratio, in_channels_keep=down1_keep
    )
    replacements.update(pruned)

    down2 = prune_conv2d_input_channels(model.get_layer('down2'), keep2)
    down2_keep, _ = get_channels_to_keep(down2.get_weights()[0], prune_ratio)
    down2 = prune_conv2d_output_channels(down2, down2_keep)
    replacements['down2'] = down2

    # ── Encoder Stage 3 ───────────────────────────────────────────────────────
    pruned, keep3 = prune_depthwise_block(
        model, 'enc3_dw', 'enc3_pw', 'enc3_dw_bn', 'enc3_pw_bn',
        prune_ratio, in_channels_keep=down2_keep
    )
    replacements.update(pruned)

    down3 = prune_conv2d_input_channels(model.get_layer('down3'), keep3)
    down3_keep, _ = get_channels_to_keep(down3.get_weights()[0], prune_ratio)
    down3 = prune_conv2d_output_channels(down3, down3_keep)
    replacements['down3'] = down3

    # ── Encoder Stage 4 ───────────────────────────────────────────────────────
    pruned, keep4 = prune_depthwise_block(
        model, 'enc4_dw', 'enc4_pw', 'enc4_dw_bn', 'enc4_pw_bn',
        prune_ratio, in_channels_keep=down3_keep
    )
    replacements.update(pruned)

    down4 = prune_conv2d_input_channels(model.get_layer('down4'), keep4)
    down4_keep, _ = get_channels_to_keep(down4.get_weights()[0], prune_ratio)
    down4 = prune_conv2d_output_channels(down4, down4_keep)
    replacements['down4'] = down4

    # ── Bottleneck btn1 ───────────────────────────────────────────────────────
    pruned, btn1_keep = prune_depthwise_block(
        model, 'btn1_dw', 'btn1_pw', 'btn1_dw_bn', 'btn1_pw_bn',
        prune_ratio, in_channels_keep=down4_keep
    )
    replacements.update(pruned)

    # ── Bottleneck btn2 ───────────────────────────────────────────────────────
    pruned, btn2_keep = prune_depthwise_block(
        model, 'btn2_dw', 'btn2_pw', 'btn2_dw_bn', 'btn2_pw_bn',
        prune_ratio, in_channels_keep=btn1_keep
    )
    replacements.update(pruned)
    bottleneck_keep = btn2_keep

    # ── Skip connections ──────────────────────────────────────────────────────
    skip4 = prune_conv2d_input_channels(model.get_layer('skip4'), keep4)
    skip4_keep, _ = get_channels_to_keep(skip4.get_weights()[0], prune_ratio)
    skip4 = prune_conv2d_output_channels(skip4, skip4_keep)
    replacements['skip4'] = skip4

    skip3 = prune_conv2d_input_channels(model.get_layer('skip3'), keep3)
    skip3_keep, _ = get_channels_to_keep(skip3.get_weights()[0], prune_ratio)
    skip3 = prune_conv2d_output_channels(skip3, skip3_keep)
    replacements['skip3'] = skip3

    skip2 = prune_conv2d_input_channels(model.get_layer('skip2'), keep2)
    skip2_keep, _ = get_channels_to_keep(skip2.get_weights()[0], prune_ratio)
    skip2 = prune_conv2d_output_channels(skip2, skip2_keep)
    replacements['skip2'] = skip2

    skip1 = prune_conv2d_input_channels(model.get_layer('skip1'), keep1)
    skip1_keep, _ = get_channels_to_keep(skip1.get_weights()[0], prune_ratio)
    skip1 = prune_conv2d_output_channels(skip1, skip1_keep)
    replacements['skip1'] = skip1

    # ── Decoder Stage 1 (UpSampling2D → depthwise block → add skip) ──────────
    pruned, up1_keep = prune_depthwise_block(
        model, 'dec1_dw', 'dec1_pw', 'dec1_dw_bn', 'dec1_pw_bn',
        prune_ratio, in_channels_keep=bottleneck_keep
    )
    replacements.update(pruned)

    n_combined1 = min(len(up1_keep), len(skip4_keep))
    up1_keep    = up1_keep[:n_combined1]
    skip4_keep  = skip4_keep[:n_combined1]
    replacements['skip4'] = prune_conv2d_output_channels(
        prune_conv2d_input_channels(model.get_layer('skip4'), keep4), skip4_keep
    )

    # ── Decoder Stage 2 ───────────────────────────────────────────────────────
    pruned, up2_keep = prune_depthwise_block(
        model, 'dec2_dw', 'dec2_pw', 'dec2_dw_bn', 'dec2_pw_bn',
        prune_ratio, in_channels_keep=up1_keep
    )
    replacements.update(pruned)

    n_combined2 = min(len(up2_keep), len(skip3_keep))
    up2_keep    = up2_keep[:n_combined2]
    skip3_keep  = skip3_keep[:n_combined2]
    replacements['skip3'] = prune_conv2d_output_channels(
        prune_conv2d_input_channels(model.get_layer('skip3'), keep3), skip3_keep
    )

    # ── Decoder Stage 3 ───────────────────────────────────────────────────────
    pruned, up3_keep = prune_depthwise_block(
        model, 'dec3_dw', 'dec3_pw', 'dec3_dw_bn', 'dec3_pw_bn',
        prune_ratio, in_channels_keep=up2_keep
    )
    replacements.update(pruned)

    n_combined3 = min(len(up3_keep), len(skip2_keep))
    up3_keep    = up3_keep[:n_combined3]
    skip2_keep  = skip2_keep[:n_combined3]
    replacements['skip2'] = prune_conv2d_output_channels(
        prune_conv2d_input_channels(model.get_layer('skip2'), keep2), skip2_keep
    )

    # ── Decoder Stage 4 ───────────────────────────────────────────────────────
    pruned, up4_keep = prune_depthwise_block(
        model, 'dec4_dw', 'dec4_pw', 'dec4_dw_bn', 'dec4_pw_bn',
        prune_ratio, in_channels_keep=up3_keep
    )
    replacements.update(pruned)

    n_combined4 = min(len(up4_keep), len(skip1_keep))
    up4_keep    = up4_keep[:n_combined4]
    skip1_keep  = skip1_keep[:n_combined4]
    replacements['skip1'] = prune_conv2d_output_channels(
        prune_conv2d_input_channels(model.get_layer('skip1'), keep1), skip1_keep
    )

    # ── Refine head (no ECA) ──────────────────────────────────────────────────
    refine_dw  = prune_depthwise_conv2d_channels(model.get_layer('refine_dw'), up4_keep)
    refine_bn  = prune_batchnorm(model.get_layer('refine_bn'), up4_keep)
    refine_out = prune_conv2d_input_channels(model.get_layer('output_logit'), up4_keep)

    replacements['refine_dw']    = refine_dw
    replacements['refine_bn']    = refine_bn
    replacements['output_logit'] = refine_out

    # ── Rebuild model ─────────────────────────────────────────────────────────
    pruned_model = _rebuild_pruned_model(replacements)

    print(f"  Pruned parameters:  {count_parameters(pruned_model)/1e6:.3f}M")
    print(f"  Size reduction:     {(1 - count_parameters(pruned_model)/count_parameters(model))*100:.1f}%")

    return pruned_model, replacements


def _rebuild_pruned_model(replacements):
    """
    Rebuild PicoSAM3 with pruned weights.
    Matches final model_tf.py:
      - batch_size=1 for Edge TPU static shapes
      - UpSampling2D directly followed by depthwise block (no up_conv)
      - No ECA block
      - Two bottleneck blocks (btn1, btn2), no dilated conv
    """

    def dw_block(x, dw_name, bn_dw_name, pw_name, bn_pw_name):
        x = replacements[dw_name](x)
        x = replacements[bn_dw_name](x)
        x = layers.ReLU(name=f'{dw_name}_relu')(x)
        x = replacements[pw_name](x)
        x = replacements[bn_pw_name](x)
        x = layers.ReLU(name=f'{pw_name}_relu')(x)
        return x

    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), batch_size=1, name='input')

    # Encoder
    f1 = dw_block(inputs, 'enc1_dw', 'enc1_dw_bn', 'enc1_pw', 'enc1_pw_bn')
    d1 = replacements['down1'](f1)

    f2 = dw_block(d1, 'enc2_dw', 'enc2_dw_bn', 'enc2_pw', 'enc2_pw_bn')
    d2 = replacements['down2'](f2)

    f3 = dw_block(d2, 'enc3_dw', 'enc3_dw_bn', 'enc3_pw', 'enc3_pw_bn')
    d3 = replacements['down3'](f3)

    f4 = dw_block(d3, 'enc4_dw', 'enc4_dw_bn', 'enc4_pw', 'enc4_pw_bn')
    d4 = replacements['down4'](f4)

    # Bottleneck (two regular depthwise blocks, no dilated conv)
    b = dw_block(d4, 'btn1_dw', 'btn1_dw_bn', 'btn1_pw', 'btn1_pw_bn')
    b = dw_block(b,  'btn2_dw', 'btn2_dw_bn', 'btn2_pw', 'btn2_pw_bn')

    # Decoder (UpSampling2D directly followed by depthwise block)
    u1 = layers.UpSampling2D(size=2, interpolation='nearest', name='up1')(b)
    u1 = dw_block(u1, 'dec1_dw', 'dec1_dw_bn', 'dec1_pw', 'dec1_pw_bn')
    u1 = layers.Add(name='add1')([u1, replacements['skip4'](f4)])

    u2 = layers.UpSampling2D(size=2, interpolation='nearest', name='up2')(u1)
    u2 = dw_block(u2, 'dec2_dw', 'dec2_dw_bn', 'dec2_pw', 'dec2_pw_bn')
    u2 = layers.Add(name='add2')([u2, replacements['skip3'](f3)])

    u3 = layers.UpSampling2D(size=2, interpolation='nearest', name='up3')(u2)
    u3 = dw_block(u3, 'dec3_dw', 'dec3_dw_bn', 'dec3_pw', 'dec3_pw_bn')
    u3 = layers.Add(name='add3')([u3, replacements['skip2'](f2)])

    u4 = layers.UpSampling2D(size=2, interpolation='nearest', name='up4')(u3)
    u4 = dw_block(u4, 'dec4_dw', 'dec4_dw_bn', 'dec4_pw', 'dec4_pw_bn')
    u4 = layers.Add(name='add4')([u4, replacements['skip1'](f1)])

    # Refine (no ECA)
    u4 = replacements['refine_dw'](u4)
    u4 = replacements['refine_bn'](u4)
    u4 = layers.ReLU(name='refine_relu')(u4)
    outputs = replacements['output_logit'](u4)

    return keras.Model(inputs=inputs, outputs=outputs, name='PicoSAM3_Pruned')


# =============================================================================
# FINE-TUNING
# =============================================================================

def finetune(model, train_dataset, val_dataset, experiment_name):
    train_tf_ds     = build_tf_dataset(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        mode="baseline", teacher_name=None, split="train"
    )
    steps_per_epoch = len(train_dataset) // BATCH_SIZE
    total_steps     = steps_per_epoch * FINETUNE_EPOCHS

    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=FINETUNE_LR, weight_decay=1e-4,
    )

    global_step = 0
    best_miou   = 0.0
    t_start     = time.time()

    for epoch in range(FINETUNE_EPOCHS):
        pbar = tqdm(train_tf_ds,
                    desc=f"  Fine-tune epoch {epoch+1}/{FINETUNE_EPOCHS}",
                    dynamic_ncols=True)

        for imgs, masks, _, _ in pbar:
            if global_step < WARMUP_STEPS:
                optimizer.learning_rate.assign(FINETUNE_LR * (global_step + 1) / WARMUP_STEPS)
            else:
                optimizer.learning_rate.assign(FINETUNE_LR)

            with tf.GradientTape() as tape:
                pred_logits = model(imgs, training=True)
                L_gt        = bce_dice_loss(pred_logits, masks, tau=TAU)
                L_area      = area_loss(pred_logits, masks, min_ratio=RHO)
                loss        = L_gt + AREA_WEIGHT * L_area

            grads = tape.gradient(loss, model.trainable_variables)
            grads, _ = tf.clip_by_global_norm(grads, clip_norm=1.0)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            global_step += 1

            if global_step % 50 == 0:
                elapsed = (time.time() - t_start) / 60
                eta     = (elapsed / global_step) * (total_steps - global_step)
                pbar.set_postfix({"loss": f"{float(loss):.4f}", "ETA": f"{eta:.0f}m"})

        miou = evaluate_miou(model, val_dataset, BATCH_SIZE)
        print(f"\n  Fine-tune epoch {epoch+1} mIoU: {miou:.2f}%")

        if miou > best_miou:
            best_miou = miou
            ckpt_path = os.path.join(CHECKPOINT_DIR_TF, f"{experiment_name}_best")
            # model.save(ckpt_path + ".keras")
            # tf.saved_model.save(model, ckpt_path + "_saved_model")
            model.save_weights(ckpt_path + ".weights.h5")
            print(f"  ✓ Best model saved → {ckpt_path}  (mIoU: {miou:.2f}%)")

    return best_miou


# =============================================================================
# MAIN PRUNING EXPERIMENT
# =============================================================================

def run_pruning_experiment(checkpoint_path, prune_ratio):
    ratio_pct       = int(prune_ratio * 100)
    experiment_name = f"pruned_tf_p{ratio_pct}"

    print(f"\n{'='*62}")
    print(f"  Pruning Experiment: P-{ratio_pct} (TF/Keras)")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Prune ratio: {prune_ratio:.0%}")
    print(f"{'='*62}")

    wandb.init(
        project="PicoSAM3_TF", name=experiment_name,
        config={"prune_ratio": prune_ratio, "finetune_epochs": FINETUNE_EPOCHS,
                "finetune_lr": FINETUNE_LR, "framework": "tensorflow"},
        reinit=True,
    )

    train_dataset, val_dataset = build_datasets()

    print(f"\n  Loading baseline model...")
    model = load_model_from_checkpoint(checkpoint_path)

    print(f"  Evaluating baseline (before pruning)...")
    miou_before = evaluate_miou(model, val_dataset, BATCH_SIZE)
    size_before = model_size_mb(model)
    print(f"  Baseline mIoU : {miou_before:.2f}%")
    print(f"  Baseline size : {size_before:.2f} MB fp32")
    wandb.log({"miou_before_pruning": miou_before, "size_before_mb": size_before})

    print(f"\n  Applying structured pruning ({prune_ratio:.0%} channels removed)...")
    
    # pruned_model, _ = prune_picosam3_keras(model, prune_ratio)
    
    pruned_model, replacements = prune_picosam3_keras(model, prune_ratio)

    import json
    channel_info = {l: int(replacements[l].filters) for l in replacements 
                    if hasattr(replacements[l], 'filters') and replacements[l].filters is not None}
    ckpt_base = os.path.join(CHECKPOINT_DIR_TF, f"pruned_tf_p{ratio_pct}_best")
    with open(ckpt_base + "_channels.json", 'w') as f:
        json.dump(channel_info, f)
    print(f"  Channel info saved → {ckpt_base}_channels.json")

    dummy = tf.random.normal((1, IMAGE_SIZE, IMAGE_SIZE, 3))
    out   = pruned_model(dummy, training=False)
    assert out.shape == (1, IMAGE_SIZE, IMAGE_SIZE, 1), \
        f"Pruned model output shape mismatch: {out.shape}"
    print(f"  Pruned model forward pass verified ✓")

    print(f"\n  Evaluating pruned model (before fine-tuning)...")
    miou_pruned = evaluate_miou(pruned_model, val_dataset, BATCH_SIZE)
    size_pruned = model_size_mb(pruned_model)
    print(f"  Post-prune mIoU : {miou_pruned:.2f}%  (drop: {miou_before - miou_pruned:.2f}%)")
    wandb.log({"miou_after_pruning_before_finetune": miou_pruned,
               "size_after_pruning_mb": size_pruned,
               "miou_drop": miou_before - miou_pruned})

    print(f"\n  Fine-tuning for {FINETUNE_EPOCHS} epoch(s)...")
    miou_finetuned = finetune(pruned_model, train_dataset, val_dataset, experiment_name)
    wandb.log({"miou_after_finetune": miou_finetuned,
               "miou_recovery": miou_finetuned - miou_pruned})

    print(f"\n{'='*62}")
    print(f"  P-{ratio_pct} Summary (TF/Keras)")
    print(f"{'='*62}")
    print(f"  Baseline mIoU          : {miou_before:.2f}%  ({size_before:.2f} MB)")
    print(f"  After pruning (no FT)  : {miou_pruned:.2f}%  ({size_pruned:.2f} MB)")
    print(f"  After fine-tuning      : {miou_finetuned:.2f}%  ({size_pruned:.2f} MB)")
    print(f"  mIoU drop vs baseline  : {miou_before - miou_finetuned:.2f}%")
    print(f"  Size reduction         : {(1 - size_pruned/size_before)*100:.1f}%")
    print(f"{'='*62}\n")

    wandb.finish()
    return miou_finetuned, size_pruned


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PicoSAM3 TF/Keras Structured Channel Pruning")
    parser.add_argument("--ratio",      type=str, required=True,
                        help="Pruning ratio: 0.1, 0.2, 0.3, or 'all'")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to .keras checkpoint file")
    parser.add_argument("--eval_only",  action="store_true",
                        help="Only evaluate, no pruning or fine-tuning")
    args = parser.parse_args()

    if args.checkpoint is None:
        import glob
        candidates = sorted(glob.glob(os.path.join(CHECKPOINT_DIR_TF, "*distill*_best.keras")))
        if not candidates:
            candidates = sorted(glob.glob(os.path.join(CHECKPOINT_DIR_TF, "*baseline*_best.keras")))
        if candidates:
            args.checkpoint = candidates[-1]
            print(f"Auto-detected checkpoint: {args.checkpoint}")
        else:
            parser.error("--checkpoint required.")

    if args.eval_only:
        model = load_model_from_checkpoint(args.checkpoint)
        _, val_dataset = build_datasets()
        miou = evaluate_miou(model, val_dataset, BATCH_SIZE)
        size = model_size_mb(model)
        print(f"\n  mIoU: {miou:.2f}%  |  Size: {size:.2f} MB fp32")

    elif args.ratio == "all":
        results = {}
        for ratio in PRUNE_RATIOS:
            miou, size = run_pruning_experiment(args.checkpoint, ratio)
            results[ratio] = {"miou": miou, "size_mb": size}

        baseline = load_model_from_checkpoint(args.checkpoint)
        _, val_dataset = build_datasets()
        baseline_miou = evaluate_miou(baseline, val_dataset, BATCH_SIZE)
        baseline_size = model_size_mb(baseline)

        print(f"\n{'='*62}")
        print(f"  PRUNING EXPERIMENT RESULTS (TF/Keras)")
        print(f"{'='*62}")
        print(f"  {'Variant':<12} {'Ratio':>8} {'mIoU':>8} {'Size':>9} {'Δ mIoU':>8}")
        print(f"  {'─'*12} {'─'*8} {'─'*8} {'─'*9} {'─'*8}")
        print(f"  {'P-0 (base)':<12} {'0%':>8} {baseline_miou:>7.2f}%  {baseline_size:>7.2f} MB  {'—':>8}")
        for ratio, r in results.items():
            pct   = int(ratio * 100)
            delta = f"{r['miou'] - baseline_miou:+.2f}%"
            print(f"  {f'P-{pct}':<12} {f'{pct}%':>8} {r['miou']:>7.2f}%  {r['size_mb']:>7.2f} MB  {delta:>8}")
        print(f"{'='*62}\n")

    else:
        ratio = float(args.ratio)
        if ratio not in [0.1, 0.2, 0.3]:
            parser.error("--ratio must be 0.1, 0.2, 0.3, or 'all'")
        run_pruning_experiment(args.checkpoint, ratio)