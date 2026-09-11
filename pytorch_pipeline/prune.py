
import os
import sys
import copy
import glob
import argparse
import time
import random
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Import from your existing modules ────────────────────────────────────────
from model   import PicoSAM3
from dataset import PicoSAMDataset, custom_collate
from utils   import bce_dice_loss, area_loss, steeper_sigmoid
from config  import (
    COCO_ROOT, CACHE_DIR_SAM3, IMAGE_SIZE, BATCH_SIZE,
    NUM_WORKERS, LR, DEVICE, SUBSET_FRACTION, CHECKPOINT_DIR,
    TAU, RHO, AREA_WEIGHT, WARMUP_STEPS,
)

# ── Pruning config ────────────────────────────────────────────────────────────
PRUNE_RATIOS    = [0.1, 0.2, 0.3]   # P-10, P-20, P-30
FINETUNE_EPOCHS = 1                  # paper uses 1 epoch; matches training setup
FINETUNE_LR     = 3e-4               # same LR as original training

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# =============================================================================
# UTILITIES
# =============================================================================

def load_model(checkpoint_path):
    """Load a standard PicoSAM3 from a .pth checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = PicoSAM3()
    state_dict = ckpt.get("model_state", ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model):
    """Approximate fp32 model size in MB."""
    return count_parameters(model) * 4 / 1024**2


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_miou(model, val_loader, device):
    """
    Compute mIoU over the full val set using global intersection/union.
    Same implementation as train.py for consistent comparison.
    """
    model.eval()
    total_intersection = 0
    total_union        = 0

    with torch.no_grad():
        for imgs, masks, _, _ in tqdm(val_loader, desc="  Evaluating", leave=False):
            imgs  = imgs.to(device)
            masks = masks.to(device)

            pred_logits = model(imgs)
            pred_probs  = steeper_sigmoid(pred_logits)

            pred_binary = (pred_probs > 0.5).cpu().numpy()
            gt_binary   = (masks      > 0.5).cpu().numpy()

            total_intersection += np.logical_and(pred_binary, gt_binary).sum()
            total_union        += np.logical_or(pred_binary, gt_binary).sum()

    model.train()
    miou = (total_intersection / total_union * 100.0) if total_union > 0 else 0.0
    return float(miou)


# =============================================================================
# DATALOADER
# =============================================================================

def build_dataloaders():
    """Build train and val dataloaders (GT-only, no teacher needed for pruning)."""
    train_ds = PicoSAMDataset(
        image_root      = os.path.join(COCO_ROOT, "train2017"),
        annotation_file = os.path.join(COCO_ROOT, "annotations", "instances_train2017.json"),
        image_size      = IMAGE_SIZE,
        cache_dir       = CACHE_DIR_SAM3,
        require_cache   = False,   # GT-only fine-tuning after pruning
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
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True,
        drop_last=True, collate_fn=custom_collate,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
        collate_fn=custom_collate,
    )
    return train_loader, val_loader


# =============================================================================
# CHANNEL IMPORTANCE SCORING
# =============================================================================

def compute_channel_importance(conv_layer):
    """
    Compute L1-norm importance score for each output channel of a Conv2d layer.

    For a conv layer with weight shape (out_channels, in_channels, kH, kW),
    the importance of output channel i is the L1 norm of weight[i, :, :, :].
    Channels with lower L1 norm contribute less to the output and are pruned first.

    Returns:
        importance : tensor of shape (out_channels,), sorted ascending
        indices    : original channel indices sorted by importance (ascending)
    """
    with torch.no_grad():
        # Sum absolute weights across all input channels and spatial dims
        importance = conv_layer.weight.data.abs().sum(dim=(1, 2, 3))
    indices = torch.argsort(importance)   # ascending: least important first
    return importance, indices


def get_channels_to_keep(conv_layer, prune_ratio):
    """
    Returns the indices of channels to KEEP after pruning.

    Args:
        conv_layer  : nn.Conv2d whose output channels we're pruning
        prune_ratio : fraction of channels to remove (e.g. 0.1 = 10%)

    Returns:
        keep_indices : sorted tensor of channel indices to retain
        n_keep       : number of channels kept
    """
    n_total  = conv_layer.weight.shape[0]
    n_prune  = max(1, int(n_total * prune_ratio))
    n_keep   = max(1, n_total - n_prune)   # always keep at least 1 channel

    _, indices    = compute_channel_importance(conv_layer)
    # Keep the n_keep most important channels (highest importance = last in sorted order)
    keep_indices  = indices[n_prune:]          # drop n_prune least important
    keep_indices  = keep_indices.sort().values # sort for stable ordering
    return keep_indices, n_keep


# =============================================================================
# PRUNED LAYER CONSTRUCTION
# =============================================================================

def prune_conv2d_output_channels(conv, keep_indices, bias=False):
    """
    Create a new Conv2d with only the selected output channels.
    Input channels are unchanged.

    Args:
        conv         : original nn.Conv2d
        keep_indices : indices of output channels to retain
        bias         : whether to keep bias

    Returns:
        new_conv : pruned nn.Conv2d with fewer output channels
    """
    n_keep = len(keep_indices)
    new_conv = nn.Conv2d(
        in_channels  = conv.in_channels,
        out_channels = n_keep,
        kernel_size  = conv.kernel_size,
        stride       = conv.stride,
        padding      = conv.padding,
        dilation     = conv.dilation,
        groups       = 1,              # pointwise convs have groups=1
        bias         = conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight.data = conv.weight.data[keep_indices]
        if conv.bias is not None:
            new_conv.bias.data = conv.bias.data[keep_indices]
    return new_conv


def prune_conv2d_input_channels(conv, keep_indices):
    """
    Create a new Conv2d that only reads from the selected input channels.
    Output channels are unchanged.

    Used for the next layer after a pruned layer — it needs to accept
    fewer input channels matching what the pruned layer outputs.

    Args:
        conv         : original nn.Conv2d
        keep_indices : indices of input channels to retain

    Returns:
        new_conv : pruned nn.Conv2d with fewer input channels
    """
    n_keep = len(keep_indices)

    if conv.groups > 1:
        # Depthwise conv: groups == in_channels == out_channels
        # Pruning input channels means pruning both in and out channels
        new_conv = nn.Conv2d(
            in_channels  = n_keep,
            out_channels = n_keep,
            kernel_size  = conv.kernel_size,
            stride       = conv.stride,
            padding      = conv.padding,
            dilation     = conv.dilation,
            groups       = n_keep,
            bias         = conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight.data = conv.weight.data[keep_indices]
            if conv.bias is not None:
                new_conv.bias.data = conv.bias.data[keep_indices]
    else:
        # Standard or pointwise conv: only input channels change
        new_conv = nn.Conv2d(
            in_channels  = n_keep,
            out_channels = conv.out_channels,
            kernel_size  = conv.kernel_size,
            stride       = conv.stride,
            padding      = conv.padding,
            dilation     = conv.dilation,
            groups       = conv.groups,
            bias         = conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight.data = conv.weight.data[:, keep_indices]
            if conv.bias is not None:
                new_conv.bias.data = conv.bias.data.clone()
    return new_conv


def prune_batchnorm(bn, keep_indices):
    """
    Create a new BatchNorm2d for the pruned channel count.

    Args:
        bn           : original nn.BatchNorm2d
        keep_indices : indices of channels to retain

    Returns:
        new_bn : BatchNorm2d with fewer channels
    """
    n_keep = len(keep_indices)
    new_bn = nn.BatchNorm2d(n_keep, eps=bn.eps, momentum=bn.momentum, affine=bn.affine)
    with torch.no_grad():
        if bn.affine:
            new_bn.weight.data   = bn.weight.data[keep_indices]
            new_bn.bias.data     = bn.bias.data[keep_indices]
        new_bn.running_mean.data = bn.running_mean.data[keep_indices]
        new_bn.running_var.data  = bn.running_var.data[keep_indices]
    return new_bn


# =============================================================================
# DEPTHWISE SEPARABLE BLOCK PRUNING
# =============================================================================

def prune_depthwise_block(block, prune_ratio, in_channels_keep=None):
    """
    Prune one depthwise separable block.

    A depthwise separable block in PicoSAM3 has structure:
        [0] depthwise Conv2d (groups=in_c)
        [1] BatchNorm2d
        [2] ReLU
        [3] pointwise Conv2d (1x1, groups=1)
        [4] BatchNorm2d
        [5] ReLU

    Pruning strategy:
        1. If in_channels_keep is given, adapt the depthwise conv to accept
           fewer input channels (result of previous stage being pruned).
        2. Score output channels of the pointwise conv by L1 norm.
        3. Remove the least important output channels from the pointwise conv
           and its following BN.

    Args:
        block            : nn.Sequential — the depthwise separable block
        prune_ratio      : fraction of output channels to remove
        in_channels_keep : indices of input channels to keep (from previous stage)
                           None means input is unchanged

    Returns:
        new_block        : pruned nn.Sequential
        out_keep_indices : indices of output channels kept (for next stage)
    """
    layers = list(block.children())
    dw_conv, dw_bn, dw_relu, pw_conv, pw_bn, pw_relu = layers

    # ── Step 1: adapt depthwise conv input channels if previous stage was pruned
    if in_channels_keep is not None:
        dw_conv = prune_conv2d_input_channels(dw_conv, in_channels_keep)
        dw_bn   = prune_batchnorm(dw_bn, in_channels_keep)
        # Also update pointwise conv input channels to match pruned depthwise output
        pw_conv = prune_conv2d_input_channels(pw_conv, in_channels_keep)

    # ── Step 2: score and prune output channels of pointwise conv
    out_keep_indices, _ = get_channels_to_keep(pw_conv, prune_ratio)
    pw_conv_pruned      = prune_conv2d_output_channels(pw_conv, out_keep_indices)
    pw_bn_pruned        = prune_batchnorm(pw_bn, out_keep_indices)

    new_block = nn.Sequential(
        dw_conv, dw_bn, dw_relu,
        pw_conv_pruned, pw_bn_pruned, pw_relu,
    )
    return new_block, out_keep_indices


# =============================================================================
# FULL MODEL PRUNING
# =============================================================================

def prune_picosam3(model, prune_ratio):
    """
    Apply structured channel pruning to all depthwise separable blocks
    in PicoSAM3 while correctly handling skip connections.

    PicoSAM3 architecture (simplified):
        encoder_stage1 → down1 → encoder_stage2 → down2 →
        encoder_stage3 → down3 → encoder_stage4 → down4 →
        bottleneck →
        up1 + skip_conn4(feat4) → up2 + skip_conn3(feat3) →
        up3 + skip_conn2(feat2) → up4 + skip_conn1(feat1) →
        eca → refine → output

    Skip connections mean:
        - skip_conn4 reads feat4 (encoder_stage4 output) → must match up1 input
        - skip_conn3 reads feat3 (encoder_stage3 output) → must match up2 input
        - etc.

    We handle this by:
        1. Pruning each encoder stage and recording which channels were kept
        2. Pruning the corresponding skip_conn to match the pruned encoder channels
        3. Pruning each decoder stage's input to match the sum of upsampled
           channels + skip channels (both pruned consistently)

    Args:
        model       : original PicoSAM3 instance
        prune_ratio : fraction of channels to remove (e.g. 0.1 = 10%)

    Returns:
        pruned_model : new PicoSAM3-like nn.Module with reduced channel counts
    """
    pruned = copy.deepcopy(model)
    pruned.eval()

    print(f"\n  Pruning at ratio {prune_ratio:.0%}")
    print(f"  Original parameters: {count_parameters(pruned)/1e6:.3f}M")

    # ── Encoder: prune each stage, record kept channel indices ───────────────

    # Stage 1: input is 3 channels (RGB) — no prior pruning
    new_stage1, keep1 = prune_depthwise_block(
        pruned.encoder_stage1, prune_ratio, in_channels_keep=None
    )
    pruned.encoder_stage1 = new_stage1

    # down1: strided conv reads stage1 output channels
    pruned.down1 = prune_conv2d_input_channels(pruned.down1, keep1)
    # down1 output channels must also be pruned to match its new input count
    # (down1 has groups=1, so we prune output channels by same indices for consistency)
    down1_keep, _ = get_channels_to_keep(pruned.down1, prune_ratio)
    pruned.down1  = prune_conv2d_output_channels(pruned.down1, down1_keep)

    # Stage 2: reads down1 output
    new_stage2, keep2 = prune_depthwise_block(
        pruned.encoder_stage2, prune_ratio, in_channels_keep=down1_keep
    )
    pruned.encoder_stage2 = new_stage2

    # down2
    pruned.down2 = prune_conv2d_input_channels(pruned.down2, keep2)
    down2_keep, _ = get_channels_to_keep(pruned.down2, prune_ratio)
    pruned.down2  = prune_conv2d_output_channels(pruned.down2, down2_keep)

    # Stage 3
    new_stage3, keep3 = prune_depthwise_block(
        pruned.encoder_stage3, prune_ratio, in_channels_keep=down2_keep
    )
    pruned.encoder_stage3 = new_stage3

    # down3
    pruned.down3 = prune_conv2d_input_channels(pruned.down3, keep3)
    down3_keep, _ = get_channels_to_keep(pruned.down3, prune_ratio)
    pruned.down3  = prune_conv2d_output_channels(pruned.down3, down3_keep)

    # Stage 4
    new_stage4, keep4 = prune_depthwise_block(
        pruned.encoder_stage4, prune_ratio, in_channels_keep=down3_keep
    )
    pruned.encoder_stage4 = new_stage4

    # down4
    pruned.down4 = prune_conv2d_input_channels(pruned.down4, keep4)
    down4_keep, _ = get_channels_to_keep(pruned.down4, prune_ratio)
    pruned.down4  = prune_conv2d_output_channels(pruned.down4, down4_keep)

    # ── Bottleneck ORIGINAL ────────────────────────────────────────────────────────────
    # Bottleneck is a Sequential with more layers than a standard block
    # We prune it as a unit — it reads down4 output and produces bottleneck features
    # bottleneck_layers = list(pruned.bottleneck.children())

    # # First depthwise block inside bottleneck (indices 0-5)
    # btn_block1 = nn.Sequential(*bottleneck_layers[:6])
    # new_btn_block1, btn_keep1 = prune_depthwise_block(
    #     btn_block1, prune_ratio, in_channels_keep=down4_keep
    # )

    # # Remaining layers in bottleneck (dilated conv + BN + ReLU + pw + BN + ReLU)
    # # These read btn_block1 output channels
    # btn_dw  = bottleneck_layers[6]   # dilated depthwise conv
    # btn_bn1 = bottleneck_layers[7]
    # btn_rel1= bottleneck_layers[8]
    # btn_pw  = bottleneck_layers[9]   # pointwise conv
    # btn_bn2 = bottleneck_layers[10]
    # btn_rel2= bottleneck_layers[11]

    # btn_dw   = prune_conv2d_input_channels(btn_dw, btn_keep1)
    # btn_bn1  = prune_batchnorm(btn_bn1, btn_keep1)

    # # Prune pointwise output channels
    # btn_pw   = prune_conv2d_input_channels(btn_pw, btn_keep1)
    # btn_keep2, _ = get_channels_to_keep(btn_pw, prune_ratio)
    # btn_pw   = prune_conv2d_output_channels(btn_pw, btn_keep2)
    # btn_bn2  = prune_batchnorm(btn_bn2, btn_keep2)

    # pruned.bottleneck = nn.Sequential(
    #     *list(new_btn_block1.children()),
    #     btn_dw, btn_bn1, btn_rel1,
    #     btn_pw, btn_bn2, btn_rel2,
    # )
    # bottleneck_keep = btn_keep2   # channels coming out of bottleneck

    # ── Bottleneck UPDATED ────────────────────────────────────────────────────────────────
    # PicoSAM3 bottleneck is a FLAT Sequential with 7 layers:
    #   [0] dw conv (depthwise, groups=in_c)
    #   [1] BN
    #   [2] ReLU
    #   [3] pw conv (pointwise 1x1)
    #   [4] BN
    #   [5] ReLU
    #   [6] dilated dw conv (groups=320)
    #   [7] BN
    #   [8] ReLU
    #   [9] pw conv (1x1)
    #   [10] BN
    #   [11] ReLU
    # We handle it layer by layer, NOT by calling prune_depthwise_block.

    bottleneck_layers = list(pruned.bottleneck.children())

    # Index 0 is the nested depthwise_conv Sequential (6 layers inside)
    # Indices 1-6 are the flat dilated conv + BN + ReLU + pw + BN + ReLU
    btn_block0 = bottleneck_layers[0]   # nested depthwise_conv Sequential
    btn_dil    = bottleneck_layers[1]   # dilated depthwise conv
    btn_bn2    = bottleneck_layers[2]
    btn_rel2   = bottleneck_layers[3]
    btn_pw1    = bottleneck_layers[4]   # pointwise conv
    btn_bn3    = bottleneck_layers[5]
    btn_rel3   = bottleneck_layers[6]

    # Prune the nested depthwise_conv block (handles in_channels_keep correctly)
    new_btn_block0, btn_keep1 = prune_depthwise_block(
        btn_block0, prune_ratio, in_channels_keep=down4_keep
    )

    # Adapt dilated depthwise conv to btn_keep1 channels
    btn_dil = prune_conv2d_input_channels(btn_dil, btn_keep1)
    btn_bn2 = prune_batchnorm(btn_bn2, btn_keep1)

    # Prune output channels of pointwise conv
    btn_pw1 = prune_conv2d_input_channels(btn_pw1, btn_keep1)
    btn_keep2, _ = get_channels_to_keep(btn_pw1, prune_ratio)
    btn_pw1  = prune_conv2d_output_channels(btn_pw1, btn_keep2)
    btn_bn3  = prune_batchnorm(btn_bn3, btn_keep2)

    pruned.bottleneck = nn.Sequential(
        new_btn_block0,
        btn_dil, btn_bn2, btn_rel2,
        btn_pw1, btn_bn3, btn_rel3,
    )
    bottleneck_keep = btn_keep2

    # ── Skip connections: prune to match their source encoder stage ───────────
    # skip_conn4 reads encoder_stage4 output (keep4 channels)
    pruned.skip_conn4 = prune_conv2d_input_channels(pruned.skip_conn4, keep4)
    skip4_keep, _ = get_channels_to_keep(pruned.skip_conn4, prune_ratio)
    pruned.skip_conn4 = prune_conv2d_output_channels(pruned.skip_conn4, skip4_keep)

    # skip_conn3 reads encoder_stage3 output (keep3 channels)
    pruned.skip_conn3 = prune_conv2d_input_channels(pruned.skip_conn3, keep3)
    skip3_keep, _ = get_channels_to_keep(pruned.skip_conn3, prune_ratio)
    pruned.skip_conn3 = prune_conv2d_output_channels(pruned.skip_conn3, skip3_keep)

    # skip_conn2 reads encoder_stage2 output (keep2 channels)
    pruned.skip_conn2 = prune_conv2d_input_channels(pruned.skip_conn2, keep2)
    skip2_keep, _ = get_channels_to_keep(pruned.skip_conn2, prune_ratio)
    pruned.skip_conn2 = prune_conv2d_output_channels(pruned.skip_conn2, skip2_keep)

    # skip_conn1 reads encoder_stage1 output (keep1 channels)
    pruned.skip_conn1 = prune_conv2d_input_channels(pruned.skip_conn1, keep1)
    skip1_keep, _ = get_channels_to_keep(pruned.skip_conn1, prune_ratio)
    pruned.skip_conn1 = prune_conv2d_output_channels(pruned.skip_conn1, skip1_keep)

    # ── Decoder: prune each upsampling stage ──────────────────────────────────
    # up1: reads bottleneck output, then adds skip_conn4 output
    # The depthwise block inside up1 reads bottleneck_keep channels
    up1_layers = list(pruned.up1.children())   # [Upsample, depthwise_block]
    upsample1  = up1_layers[0]
    up1_block  = up1_layers[1]
    new_up1_block, up1_keep = prune_depthwise_block(
        up1_block, prune_ratio, in_channels_keep=bottleneck_keep
    )
    pruned.up1 = nn.Sequential(upsample1, new_up1_block)

    # After addition: up1_keep channels + skip4_keep channels must match
    # Both must have the same channel count for element-wise addition
    # We enforce this by taking the minimum and re-selecting from both
    n_combined1 = min(len(up1_keep), len(skip4_keep))
    up1_keep    = up1_keep[:n_combined1]
    skip4_keep  = skip4_keep[:n_combined1]
    # Re-prune skip_conn4 output to match
    pruned.skip_conn4 = prune_conv2d_output_channels(
        prune_conv2d_input_channels(model.skip_conn4, keep4), skip4_keep
    )

    # up2: reads up1 output (after addition with skip4)
    up2_layers = list(pruned.up2.children())
    upsample2  = up2_layers[0]
    up2_block  = up2_layers[1]
    new_up2_block, up2_keep = prune_depthwise_block(
        up2_block, prune_ratio, in_channels_keep=up1_keep
    )
    pruned.up2 = nn.Sequential(upsample2, new_up2_block)

    n_combined2 = min(len(up2_keep), len(skip3_keep))
    up2_keep    = up2_keep[:n_combined2]
    skip3_keep  = skip3_keep[:n_combined2]
    pruned.skip_conn3 = prune_conv2d_output_channels(
        prune_conv2d_input_channels(model.skip_conn3, keep3), skip3_keep
    )

    # up3
    up3_layers = list(pruned.up3.children())
    upsample3  = up3_layers[0]
    up3_block  = up3_layers[1]
    new_up3_block, up3_keep = prune_depthwise_block(
        up3_block, prune_ratio, in_channels_keep=up2_keep
    )
    pruned.up3 = nn.Sequential(upsample3, new_up3_block)

    n_combined3 = min(len(up3_keep), len(skip2_keep))
    up3_keep    = up3_keep[:n_combined3]
    skip2_keep  = skip2_keep[:n_combined3]
    pruned.skip_conn2 = prune_conv2d_output_channels(
        prune_conv2d_input_channels(model.skip_conn2, keep2), skip2_keep
    )

    # up4
    up4_layers = list(pruned.up4.children())
    upsample4  = up4_layers[0]
    up4_block  = up4_layers[1]
    new_up4_block, up4_keep = prune_depthwise_block(
        up4_block, prune_ratio, in_channels_keep=up3_keep
    )
    pruned.up4 = nn.Sequential(upsample4, new_up4_block)

    n_combined4 = min(len(up4_keep), len(skip1_keep))
    up4_keep    = up4_keep[:n_combined4]
    skip1_keep  = skip1_keep[:n_combined4]
    pruned.skip_conn1 = prune_conv2d_output_channels(
        prune_conv2d_input_channels(model.skip_conn1, keep1), skip1_keep
    )

    # ── ECA block: reads up4 output ───────────────────────────────────────────
    # ECA's conv1x1 reads up4_keep channels
    pruned.eca.conv1x1 = prune_conv2d_input_channels(pruned.eca.conv1x1, up4_keep)
    eca_keep, _ = get_channels_to_keep(pruned.eca.conv1x1, prune_ratio)
    pruned.eca.conv1x1 = prune_conv2d_output_channels(pruned.eca.conv1x1, eca_keep)

    # ── Refinement head: reads up4 output (after ECA) ────────────────────────
    refine_layers = list(pruned.refine.children())
    # refine[0] = depthwise conv (groups=channels), refine[1] = BN, refine[2] = ReLU
    # refine[3] = 1x1 output conv
    ref_dw   = refine_layers[0]
    ref_bn   = refine_layers[1]
    ref_relu = refine_layers[2]
    ref_out  = refine_layers[3]   # Conv2d(40, 1, 1) — output head

    ref_dw  = prune_conv2d_input_channels(ref_dw, up4_keep)
    ref_bn  = prune_batchnorm(ref_bn, up4_keep)
    ref_out = prune_conv2d_input_channels(ref_out, up4_keep)
    # ref_out outputs 1 channel (logit) — do NOT prune output channels here

    pruned.refine = nn.Sequential(ref_dw, ref_bn, ref_relu, ref_out)

    print(f"  Pruned parameters:  {count_parameters(pruned)/1e6:.3f}M")
    print(f"  Size reduction:     {(1 - count_parameters(pruned)/count_parameters(model))*100:.1f}%")

    return pruned


# =============================================================================
# FINE-TUNING
# =============================================================================

def finetune(model, train_loader, val_loader, experiment_name, device):
    """
    Fine-tune pruned model for FINETUNE_EPOCHS epochs with GT-only loss.
    Uses the same training setup as train.py for fair comparison.

    Args:
        model           : pruned PicoSAM3
        train_loader    : training DataLoader
        val_loader      : validation DataLoader
        experiment_name : name for checkpoint saving
        device          : torch device

    Returns:
        best_miou : best validation mIoU achieved during fine-tuning
    """
    model = model.to(device)
    model.train()

    optimizer   = optim.AdamW(model.parameters(), lr=FINETUNE_LR, weight_decay=1e-4)
    total_steps = len(train_loader) * FINETUNE_EPOCHS
    global_step = 0
    best_miou   = 0.0
    t_start     = time.time()

    for epoch in range(FINETUNE_EPOCHS):
        pbar = tqdm(train_loader, desc=f"  Fine-tune epoch {epoch+1}/{FINETUNE_EPOCHS}",
                    dynamic_ncols=True)

        for imgs, masks, _, _ in pbar:
            imgs  = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            # Linear LR warmup (same as original training)
            if global_step < WARMUP_STEPS:
                lr_scale = (global_step + 1) / WARMUP_STEPS
                for pg in optimizer.param_groups:
                    pg["lr"] = FINETUNE_LR * lr_scale

            pred_logits = model(imgs)

            # GT-only loss — same as baseline training mode
            L_gt   = bce_dice_loss(pred_logits, masks, tau=TAU)
            L_area = area_loss(pred_logits, masks, min_ratio=RHO)
            loss   = L_gt + AREA_WEIGHT * L_area

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            global_step += 1

            if global_step % 50 == 0:
                elapsed = (time.time() - t_start) / 60
                eta     = (elapsed / global_step) * (total_steps - global_step)
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "ETA":  f"{eta:.0f}m",
                })

        # End of epoch validation
        miou = evaluate_miou(model, val_loader, device)
        print(f"\n  Fine-tune epoch {epoch+1} mIoU: {miou:.2f}%")

        if miou > best_miou:
            best_miou = miou
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{experiment_name}_best.pth")
            torch.save({
                "epoch":       epoch + 1,
                "miou":        miou,
                "model_state": model.state_dict(),
                "config": {"prune_ratio": experiment_name},
            }, ckpt_path)
            print(f"  ✓ Best model saved → {ckpt_path}  (mIoU: {miou:.2f}%)")

    return best_miou


# =============================================================================
# MAIN PRUNING EXPERIMENT
# =============================================================================

def run_pruning_experiment(checkpoint_path, prune_ratio):
    """
    Full pruning experiment for a single ratio:
        1. Load baseline model
        2. Evaluate baseline mIoU (before pruning)
        3. Apply structured pruning
        4. Evaluate pruned mIoU (before fine-tuning — shows accuracy drop)
        5. Fine-tune for 1 epoch
        6. Evaluate final mIoU (after fine-tuning — shows recovery)
        7. Save pruned checkpoint

    Args:
        checkpoint_path : path to trained baseline .pth
        prune_ratio     : e.g. 0.1, 0.2, 0.3
    """
    ratio_pct       = int(prune_ratio * 100)
    experiment_name = f"pruned_p{ratio_pct}"

    print(f"\n{'='*62}")
    print(f"  Pruning Experiment: P-{ratio_pct}")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Prune ratio: {prune_ratio:.0%}")
    print(f"{'='*62}")

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb.init(
        project = "PicoSAM3",
        name    = experiment_name,
        config  = {
            "prune_ratio":    prune_ratio,
            "finetune_epochs": FINETUNE_EPOCHS,
            "finetune_lr":    FINETUNE_LR,
        },
        reinit  = True,
    )

    train_loader, val_loader = build_dataloaders()

    # ── Step 1: Load and evaluate baseline ───────────────────────────────────
    print(f"\n  Loading baseline model...")
    model = load_model(checkpoint_path)
    model = model.to(DEVICE)

    print(f"  Evaluating baseline (before pruning)...")
    miou_before = evaluate_miou(model, val_loader, DEVICE)
    size_before = model_size_mb(model)
    print(f"  Baseline mIoU     : {miou_before:.2f}%")
    print(f"  Baseline size     : {size_before:.2f} MB fp32")

    wandb.log({"miou_before_pruning": miou_before, "size_before_mb": size_before})

    # ── Step 2: Apply structured pruning ─────────────────────────────────────
    print(f"\n  Applying structured pruning ({prune_ratio:.0%} channels removed)...")
    pruned_model = prune_picosam3(model, prune_ratio)

    # Verify the pruned model runs correctly before fine-tuning
    pruned_model = pruned_model.to(DEVICE)
    with torch.no_grad():
        dummy = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE).to(DEVICE)
        out   = pruned_model(dummy)
        assert out.shape == (2, 1, IMAGE_SIZE, IMAGE_SIZE), \
            f"Pruned model output shape mismatch: {out.shape}"
    print(f"  Pruned model forward pass verified ✓")

    # ── Step 3: Evaluate immediately after pruning (no fine-tuning) ───────────
    print(f"\n  Evaluating pruned model (before fine-tuning)...")
    miou_pruned = evaluate_miou(pruned_model, val_loader, DEVICE)
    size_pruned = model_size_mb(pruned_model)
    print(f"  Post-prune mIoU   : {miou_pruned:.2f}%  (drop: {miou_before - miou_pruned:.2f}%)")
    print(f"  Post-prune size   : {size_pruned:.2f} MB fp32")

    wandb.log({
        "miou_after_pruning_before_finetune": miou_pruned,
        "size_after_pruning_mb":              size_pruned,
        "miou_drop":                          miou_before - miou_pruned,
    })

    # ── Step 4: Fine-tune to recover accuracy ─────────────────────────────────
    print(f"\n  Fine-tuning for {FINETUNE_EPOCHS} epoch(s)...")
    miou_finetuned = finetune(pruned_model, train_loader, val_loader, experiment_name, DEVICE)

    wandb.log({
        "miou_after_finetune": miou_finetuned,
        "miou_recovery":       miou_finetuned - miou_pruned,
    })

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print(f"  P-{ratio_pct} Summary")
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
    parser = argparse.ArgumentParser(description="PicoSAM3 Structured Channel Pruning")
    parser.add_argument(
        "--ratio",
        type=str,
        required=True,
        help="Pruning ratio: 0.1, 0.2, 0.3, or 'all' to run all three.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained baseline .pth checkpoint.",
    )
    parser.add_argument(
        "--eval_only",
        action="store_true",
        help="Only evaluate the checkpoint, no pruning or fine-tuning.",
    )
    args = parser.parse_args()

    # Auto-detect checkpoint
    if args.checkpoint is None:
        candidates = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, "*baseline*_best.pth")))
        if candidates:
            args.checkpoint = candidates[-1]
            print(f"Auto-detected checkpoint: {args.checkpoint}")
        else:
            parser.error("--checkpoint required.")

    # Eval-only mode
    if args.eval_only:
        model = load_model(args.checkpoint)
        _, val_loader = build_dataloaders()
        miou = evaluate_miou(model.to(DEVICE), val_loader, DEVICE)
        size = model_size_mb(model)
        print(f"\n  mIoU: {miou:.2f}%  |  Size: {size:.2f} MB fp32")

    # Pruning experiments
    elif args.ratio == "all":
        results = {}
        for ratio in PRUNE_RATIOS:
            miou, size = run_pruning_experiment(args.checkpoint, ratio)
            results[ratio] = {"miou": miou, "size_mb": size}

        # Final comparison table
        baseline = load_model(args.checkpoint)
        _, val_loader = build_dataloaders()
        baseline_miou = evaluate_miou(baseline.to(DEVICE), val_loader, DEVICE)
        baseline_size = model_size_mb(baseline)

        print(f"\n{'='*62}")
        print(f"  PRUNING EXPERIMENT RESULTS")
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


