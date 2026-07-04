"""
utils_keras.py  —  PicoSAM3 Utilities for TF/Keras
====================================================
TF/Keras rewrite of utils.py.

Key changes from PyTorch version:
1. All tensor ops use TensorFlow instead of PyTorch
2. dim=(1,2,3) → axis=(1,2,3) in TF reduce ops
3. torch.relu → tf.nn.relu
4. F.binary_cross_entropy → tf.keras.losses.binary_crossentropy
5. F.mse_loss → tf.reduce_mean(tf.square(...))
6. pad_bbox_to_square is pure numpy/Python — unchanged
7. denorm_for_vis updated for NHWC (H,W,C) instead of NCHW (C,H,W)
"""

import numpy as np
import tensorflow as tf

# ImageNet normalization constants (NHWC — shape (1,1,3) for broadcasting)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


# =============================================================================
# VISUALIZATION HELPER
# =============================================================================

def denorm_for_vis(img_norm: np.ndarray) -> np.ndarray:
    """
    Denormalize an ImageNet-normalized image for visualization.
    Input:  float32 (H, W, 3) NHWC normalized
    Output: float32 (H, W, 3) NHWC in [0, 1]
    """
    img = img_norm * IMAGENET_STD + IMAGENET_MEAN
    img = np.clip(img, 0.0, 1.0)
    return img


# =============================================================================
# BOUNDING BOX HELPER  (pure Python/numpy — unchanged from PyTorch version)
# =============================================================================

def pad_bbox_to_square(bbox, img_width, img_height, padding=0.1):
    """
    Pad a COCO bounding box to a square with optional padding.
    Returns (x1, y1, x2, y2) clamped to image bounds.
    """
    x, y, w, h = bbox
    pad_w = w * padding
    pad_h = h * padding
    x -= pad_w
    y -= pad_h
    w += 2 * pad_w
    h += 2 * pad_h
    size = max(w, h)
    cx   = x + w / 2
    cy   = y + h / 2
    x1   = cx - size / 2
    y1   = cy - size / 2
    x2   = x1 + size
    y2   = y1 + size
    x1   = max(0, x1)
    y1   = max(0, y1)
    x2   = min(img_width,  x2)
    y2   = min(img_height, y2)
    return int(x1), int(y1), int(x2), int(y2)


# =============================================================================
# ACTIVATION
# =============================================================================

def steeper_sigmoid(x, temperature=5.0):
    """
    Sigmoid with temperature scaling.
    Higher temperature → sharper decision boundary.
    """
    return tf.sigmoid(x * temperature)


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================

def bce_dice_loss(pred_logits, gt_mask, tau=5.0):
    """
    BCE + Dice loss on predicted logits vs ground truth binary mask.

    Args:
        pred_logits : float32 (B, H, W, 1) — raw model output logits
        gt_mask     : float32 (B, H, W, 1) — binary ground truth mask
        tau         : temperature for steeper sigmoid

    Returns:
        scalar loss
    """
    pred = steeper_sigmoid(pred_logits, temperature=tau)

    # BCE — TF expects logits=False when pred is already sigmoid-activated
    bce = tf.reduce_mean(
        tf.keras.losses.binary_crossentropy(gt_mask, pred)
    )

    # Dice
    intersection = tf.reduce_sum(pred * gt_mask, axis=(1, 2, 3))
    union        = tf.reduce_sum(pred,    axis=(1, 2, 3)) + \
                   tf.reduce_sum(gt_mask, axis=(1, 2, 3))
    dice = 1.0 - tf.reduce_mean((2.0 * intersection + 1e-6) / (union + 1e-6))

    return bce + dice


def mse_dice_loss(pred_logits, teacher_logits, tau=5.0):
    """
    MSE + Dice loss between student predictions and soft teacher targets.

    Args:
        pred_logits    : float32 (B, H, W, 1) — student raw logits
        teacher_logits : float32 (B, H, W, 1) — teacher raw logits
        tau            : temperature for steeper sigmoid

    Returns:
        scalar loss
    """
    pred    = steeper_sigmoid(pred_logits,    temperature=tau)
    soft_gt = steeper_sigmoid(teacher_logits, temperature=tau)

    # MSE
    mse = tf.reduce_mean(tf.square(pred - soft_gt))

    # Dice
    intersection = tf.reduce_sum(pred * soft_gt, axis=(1, 2, 3))
    union        = tf.reduce_sum(pred,    axis=(1, 2, 3)) + \
                   tf.reduce_sum(soft_gt, axis=(1, 2, 3))
    dice = 1.0 - tf.reduce_mean((2.0 * intersection + 1e-6) / (union + 1e-6))

    return mse + dice


def area_loss(pred_logits, gt_mask, min_ratio=0.4):
    """
    Penalizes predicted mask area being too small relative to GT mask area.

    Args:
        pred_logits : float32 (B, H, W, 1)
        gt_mask     : float32 (B, H, W, 1)
        min_ratio   : minimum allowed ratio of pred_area / gt_area

    Returns:
        scalar loss
    """
    pred      = steeper_sigmoid(pred_logits)
    pred_area = tf.reduce_sum(pred,    axis=(1, 2))   # (B, 1)
    gt_area   = tf.reduce_sum(gt_mask, axis=(1, 2)) + 1e-6  # (B, 1)
    ratio     = pred_area / gt_area
    return tf.reduce_mean(tf.nn.relu(min_ratio - ratio))


# =============================================================================
# EVALUATION
# =============================================================================

def compute_iou(pred_logits, gt_mask):
    """
    Compute IoU for a single sample.

    Args:
        pred_logits : float32 tensor or numpy (H, W, 1) or (B, H, W, 1)
        gt_mask     : float32 tensor or numpy same shape

    Returns:
        float IoU
    """
    if hasattr(pred_logits, 'numpy'):
        pred_logits = pred_logits.numpy()
    if hasattr(gt_mask, 'numpy'):
        gt_mask = gt_mask.numpy()

    pred_binary   = (1.0 / (1.0 + np.exp(-pred_logits)) > 0.5)
    target_binary = (gt_mask > 0.5)

    intersection = np.logical_and(pred_binary, target_binary).sum()
    union        = np.logical_or(pred_binary,  target_binary).sum()
    return float(intersection / union) if union > 0 else 1.0


def compute_batch_miou(pred_logits, gt_masks):
    """
    Compute global mIoU over a batch using intersection/union accumulation.

    Args:
        pred_logits : float32 (B, H, W, 1)
        gt_masks    : float32 (B, H, W, 1)

    Returns:
        (total_intersection, total_union) — accumulate across batches,
        then compute mIoU = total_intersection / total_union * 100
    """
    if hasattr(pred_logits, 'numpy'):
        pred_logits = pred_logits.numpy()
    if hasattr(gt_masks, 'numpy'):
        gt_masks = gt_masks.numpy()

    pred_binary = (1.0 / (1.0 + np.exp(-pred_logits)) >= 0.5)
    gt_binary   = (gt_masks > 0.5)

    total_intersection = np.logical_and(pred_binary, gt_binary).sum()
    total_union        = np.logical_or(pred_binary,  gt_binary).sum()
    return int(total_intersection), int(total_union)