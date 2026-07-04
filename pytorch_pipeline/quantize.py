
import os
import sys
import glob
import argparse
import random
import itertools
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Import from your existing modules ────────────────────────────────────────
from model   import PicoSAM3
from dataset import PicoSAMDataset, custom_collate
from utils   import bce_dice_loss, area_loss, steeper_sigmoid
from config  import (
    COCO_ROOT, CACHE_DIR_SAM3, IMAGE_SIZE, BATCH_SIZE,
    NUM_WORKERS, LR, DEVICE, SUBSET_FRACTION, CHECKPOINT_DIR,
    TAU, RHO, AREA_WEIGHT,
)

# ── Quantization config ───────────────────────────────────────────────────────
EXPORT_DIR      = os.path.join(os.path.dirname(CHECKPOINT_DIR), "exports/pruned_p10")
CALIB_SIZES     = [100, 640, 1000]   # calibration image sweep for PTQ
CALIB_BATCHES   = 10                 # paper uses 10 batches for calibration
CALIB_BATCH_SZ  = 64                 # paper uses batch size 64

# QAT config
QAT_STEPS       = 4000               # ~0.3 epoch on 50% COCO
QAT_LR          = 1e-5               # low LR for fine-tuning
QAT_BATCH_SIZE  = 16                 # smaller batch for QAT overhead

os.makedirs(EXPORT_DIR, exist_ok=True)


# =============================================================================
# UTILITIES
# =============================================================================

# ORIGINAL

# def load_model(checkpoint_path):
#     """Load PicoSAM3 from a .pth checkpoint."""
#     ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
#     model = PicoSAM3()
#     state_dict = ckpt.get("model_state", ckpt)
#     model.load_state_dict(state_dict)
#     model.eval()
#     return model

# UPDATED

def load_model(checkpoint_path):
    """
    Load PicoSAM3 from a .pth checkpoint.
    Handles both standard and pruned checkpoints automatically.
    For pruned checkpoints, reconstructs the pruned architecture
    before loading weights using torch's flexible state_dict loading.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state", ckpt)

    # Check if this is a pruned checkpoint by inspecting the state dict
    # A pruned model will have different channel sizes than the standard model
    standard_model = PicoSAM3()
    standard_state = standard_model.state_dict()

    is_pruned = False
    for key in state_dict:
        if key in standard_state:
            if state_dict[key].shape != standard_state[key].shape:
                is_pruned = True
                break

    if not is_pruned:
        # Standard checkpoint — load directly
        standard_model.load_state_dict(state_dict)
        standard_model.eval()
        return standard_model
    else:
        # Pruned checkpoint — need to reconstruct the pruned architecture
        # Import prune_picosam3 from prune.py to rebuild the architecture
        print(f"  Detected pruned checkpoint — reconstructing pruned architecture...")
        try:
            from prune import prune_picosam3, load_model as prune_load_model
            # We can't call prune_picosam3 without knowing the ratio,
            # so we use a workaround: load with strict=False won't work for
            # shape mismatches. Instead, detect ratio from state dict shape.
            
            # Detect prune ratio from encoder_stage1 pointwise conv output channels
            # Standard: 48 channels, pruned: fewer
            key = "encoder_stage1.3.weight"
            pruned_ch = state_dict[key].shape[0]
            standard_ch = 48
            # Approximate ratio from channel reduction
            approx_ratio = round(1.0 - pruned_ch / standard_ch, 1)
            approx_ratio = max(0.1, min(0.3, approx_ratio))  # clamp to valid range
            
            print(f"  Detected ~{approx_ratio:.0%} pruning ratio (encoder_stage1: {pruned_ch} channels)")
            
            # Reconstruct the pruned architecture using a dummy baseline
            baseline_model = PicoSAM3()
            pruned_model = prune_picosam3(baseline_model, approx_ratio)
            pruned_model.load_state_dict(state_dict)
            pruned_model.eval()
            return pruned_model

        except Exception as e:
            raise RuntimeError(
                f"Failed to load pruned checkpoint: {e}\n"
                f"Make sure prune.py is in the same directory as quantize.py."
            )


def export_to_onnx(model, output_path):
    """Export a PyTorch model to ONNX fp32."""
    model.eval()
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names        = ["input"],
        output_names       = ["logits"],
        opset_version      = 13,
        dynamic_axes       = {"input": {0: "batch"}, "logits": {0: "batch"}},
        do_constant_folding = True,
    )
    size_mb = os.path.getsize(output_path) / 1024**2
    print(f"  ✓ ONNX fp32 → {output_path}  ({size_mb:.2f} MB)")
    return output_path


def export_to_onnx_fp16(onnx_fp32_path, output_path):
    """Convert an fp32 ONNX model to fp16 using onnx utilities."""
    try:
        from onnxconverter_common import float16
        import onnx
        model_fp32 = onnx.load(onnx_fp32_path)
        model_fp16 = float16.convert_float_to_float16(model_fp32)
        onnx.save(model_fp16, output_path)
        size_mb = os.path.getsize(output_path) / 1024**2
        print(f"  ✓ ONNX fp16 → {output_path}  ({size_mb:.2f} MB)")
    except ImportError:
        print("  Warning: onnxconverter-common not installed.")
        print("  Install with: pip install onnxconverter-common")
        print("  Skipping fp16 export.")
    return output_path


# =============================================================================
# REPRESENTATIVE DATASET GENERATOR  (matches paper's calibration setup)
# =============================================================================

def build_representative_dataset_gen(n_images=None, n_batches=None, batch_size=64):
    """
    Builds a representative dataset generator for MCT PTQ calibration.
    
    Paper uses 10 batches from COCO val2017 (Section IV.D).
    For the calibration size sweep, we use n_images to control total samples.

    Args:
        n_images   : total number of images (used for calibration sweep)
        n_batches  : number of batches (used for paper-default mode)
        batch_size : images per batch
    
    Preprocessing matches training exactly (ImageNet normalization).
    """
    coco    = COCO(os.path.join(COCO_ROOT, "annotations", "instances_val2017.json"))
    img_dir = os.path.join(COCO_ROOT, "val2017")

    all_anns = [
        ann for ann in coco.loadAnns(coco.getAnnIds())
        if ann.get("iscrowd", 0) == 0
    ]

    # Determine how many annotations to use
    if n_images is not None:
        total = n_images
    elif n_batches is not None:
        total = n_batches * batch_size
    else:
        total = CALIB_BATCHES * CALIB_BATCH_SZ   # paper default: 10 × 64 = 640

    rng      = random.Random(42)
    selected = rng.sample(all_anns, min(total, len(all_anns)))

    # ImageNet normalization — identical to training
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def _preprocess_ann(ann):
        img_info  = coco.loadImgs(ann["image_id"])[0]
        img_path  = os.path.join(img_dir,
                        img_info.get("file_name", f"{img_info['id']:012d}.jpg"))
        img       = Image.open(img_path).convert("RGB")
        W, H      = img.size

        # Same crop as training
        from utils import pad_bbox_to_square
        x1, y1, x2, y2 = pad_bbox_to_square(ann["bbox"], W, H, padding=0.1)
        crop = img.crop((x1, y1, x2, y2))
        crop = crop.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)

        arr = np.array(crop, dtype=np.float32) / 255.0
        arr = (arr - mean) / std                         # (96, 96, 3)
        arr = np.transpose(arr, (2, 0, 1))               # (3, 96, 96) CHW
        return arr

    def generator():
        """Yields batches of tensors for MCT calibration."""
        batch = []
        for ann in selected:
            try:
                arr = _preprocess_ann(ann)
                batch.append(arr)
                if len(batch) == batch_size:
                    yield [torch.tensor(np.stack(batch), dtype=torch.float32)]
                    batch = []
            except Exception:
                continue
        # Yield remaining partial batch
        if batch:
            yield [torch.tensor(np.stack(batch), dtype=torch.float32)]

    return generator


# =============================================================================
# EVALUATION  —  mIoU on COCO val using ONNX Runtime
# =============================================================================

def evaluate_onnx_miou(onnx_path, n_eval=2000):
    """
    Evaluate an ONNX model on COCO val2017 using ONNXRuntime.
    Returns mIoU (%) computed via global intersection/union accumulation.
    """
    import onnxruntime as ort

    print(f"  Evaluating: {os.path.basename(onnx_path)}")

    ######### ORIGINAL

    # Create inference session
    # sess_options = ort.SessionOptions()
    # sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # session = ort.InferenceSession(
    #     onnx_path,
    #     sess_options,
    #     providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    # )

    ######### UPDATED

    # Register MCT custom ops for int8 quantized models
    # MCT exports use ActivationPOTQuantizer and other custom ops
    # that standard ONNXRuntime doesn't know about — must register first
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Try to register MCT quantizer ops
    try:
        import mct_quantizers
        mct_quantizers.get_ort_session_options  # check attribute exists
        sess_options = mct_quantizers.get_ort_session_options()
    except Exception:
        try:
            # Older MCT versions use a different registration path
            from mct_quantizers import QuantizationMethod
            import mct_quantizers.pytorch.load_pytorch_quantization_node as reg
            reg.register_all_nodes()
        except Exception:
            pass
    
    try:
        session = ort.InferenceSession(
            onnx_path,
            sess_options,
            providers=["CPUExecutionProvider"]
        )
    except Exception as e:
        print(f"    Cannot load {os.path.basename(onnx_path)}: {e}")
        print(f"    MCT quantized ONNX requires mct-quantizers ORT extension.")
        print(f"    Install: pip install mct-quantizers")
        print(f"    Then re-run evaluation.")
        return 0.0

    input_name  = session.get_inputs()[0].name

    # Load val annotations
    coco    = COCO(os.path.join(COCO_ROOT, "annotations", "instances_val2017.json"))
    img_dir = os.path.join(COCO_ROOT, "val2017")
    all_anns = [
        ann for ann in coco.loadAnns(coco.getAnnIds())
        if ann.get("iscrowd", 0) == 0
    ]
    rng      = random.Random(42)
    eval_anns = rng.sample(all_anns, min(n_eval, len(all_anns)))

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    from utils import pad_bbox_to_square

    total_intersection = 0
    total_union        = 0

    for ann in tqdm(eval_anns, desc=f"    mIoU eval", leave=False):
        try:
            img_info  = coco.loadImgs(ann["image_id"])[0]
            img_path  = os.path.join(img_dir,
                            img_info.get("file_name", f"{img_info['id']:012d}.jpg"))
            img       = Image.open(img_path).convert("RGB")
            W, H      = img.size
            x1, y1, x2, y2 = pad_bbox_to_square(ann["bbox"], W, H, padding=0.1)
            crop      = img.crop((x1, y1, x2, y2))
            crop      = crop.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)

            ########### ORIGINAL ###########

            # arr = np.array(crop, dtype=np.float32) / 255.0
            # arr = (arr - mean) / std
            # arr = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # (1,3,96,96)

            # logit = session.run(None, {input_name: arr})[0]       # (1,1,96,96)

            ########### UPDATED ###########

            arr = np.array(crop, dtype=np.float32) / 255.0
            arr = (arr - mean) / std
            arr = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # (1,3,96,96)

            # fp16 models require float16 input — detect from session metadata
            input_dtype = session.get_inputs()[0].type
            if "float16" in input_dtype or "fp16" in onnx_path:
                arr = arr.astype(np.float16)

            logit = session.run(None, {input_name: arr})[0]

            ###########

            pred_binary = (logit[0, 0] > 0).astype(bool)          # threshold at 0

            gt_mask = coco.annToMask(ann)
            gt_crop = gt_mask[y1:y2, x1:x2]
            gt_pil  = Image.fromarray(gt_crop)
            gt_rs   = np.array(gt_pil.resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST))
            gt_binary = (gt_rs > 0)

            total_intersection += np.logical_and(pred_binary, gt_binary).sum()
            total_union        += np.logical_or(pred_binary, gt_binary).sum()

        except Exception:
            continue

    miou = (total_intersection / total_union * 100.0) if total_union > 0 else 0.0
    return float(miou)


def evaluate_pytorch_miou(model, device="cpu"):
    """Evaluate a PyTorch model on COCO val2017. Used for QAT evaluation."""
    val_ds = PicoSAMDataset(
        image_root      = os.path.join(COCO_ROOT, "val2017"),
        annotation_file = os.path.join(COCO_ROOT, "annotations", "instances_val2017.json"),
        image_size      = IMAGE_SIZE,
        cache_dir       = CACHE_DIR_SAM3,
        require_cache   = False,
        subset_fraction = None,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=True, collate_fn=custom_collate,
    )

    model.eval()
    total_intersection = 0
    total_union        = 0

    with torch.no_grad():
        for imgs, masks, _, _ in tqdm(val_loader, desc="  Evaluating", leave=False):
            imgs  = imgs.to(device)
            masks = masks.to(device)
            logits = model(imgs)
            probs  = steeper_sigmoid(logits)
            pred_binary = (probs  > 0.5).cpu().numpy()
            gt_binary   = (masks  > 0.5).cpu().numpy()
            total_intersection += np.logical_and(pred_binary, gt_binary).sum()
            total_union        += np.logical_or(pred_binary, gt_binary).sum()

    miou = (total_intersection / total_union * 100.0) if total_union > 0 else 0.0
    return float(miou)


# =============================================================================
# STEP 1: Q-1 — Export fp32 ONNX
# =============================================================================

def step_export(checkpoint_path):
    """Q-1: Export trained model to ONNX fp32."""
    print(f"\n{'='*62}")
    print(f"  Q-1: fp32 ONNX Export")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"{'='*62}\n")

    model = load_model(checkpoint_path)
    name  = os.path.basename(checkpoint_path).replace(".pth", "")

    onnx_fp32_path = os.path.join(EXPORT_DIR, f"{name}_fp32.onnx")
    export_to_onnx(model, onnx_fp32_path)

    # Verify
    import onnx
    onnx.checker.check_model(onnx.load(onnx_fp32_path))
    print(f"  ONNX model check passed ✓")

    return onnx_fp32_path, name


# =============================================================================
# STEP 2: Q-2 + Q-3 — PTQ (fp16 + INT8 calibration sweep)
# =============================================================================

def step_ptq(checkpoint_path):
    """
    Q-2: fp16 PTQ via ONNX fp16 conversion
    Q-3: INT8 PTQ via Sony MCT with calibration size sweep
    
    Paper method: MCT PTQ with symmetric per-channel weights,
    per-tensor activations, calibrated on 10 batches of COCO val2017.
    """
    print(f"\n{'='*62}")
    print(f"  Q-2 + Q-3: PTQ Experiments")
    print(f"{'='*62}\n")

    try:
        import model_compression_toolkit as mct
    except ImportError:
        raise ImportError(
            "model-compression-toolkit not installed.\n"
            "Install with: pip install model-compression-toolkit"
        )

    # First export fp32 ONNX
    onnx_fp32_path, name = step_export(checkpoint_path)

    # ── Q-2: fp16 ────────────────────────────────────────────────────────────
    print(f"\n--- Q-2: fp16 PTQ ---")
    onnx_fp16_path = os.path.join(EXPORT_DIR, f"{name}_fp16.onnx")
    export_to_onnx_fp16(onnx_fp32_path, onnx_fp16_path)

    # ── Q-3: INT8 PTQ — paper default (10 batches × 64 = 640 images) ─────────
    print(f"\n--- Q-3: INT8 PTQ (paper method — 10 batches) ---")
    model = load_model(checkpoint_path)

    # Paper-faithful PTQ configuration
    # Symmetric per-channel for weights, per-tensor for activations
    # target_platform_cap = mct.get_target_platform_capabilities(
    #     fw_name              = "pytorch",
    #     target_platform_name = "default",
    # )
    target_platform_cap = mct.get_target_platform_capabilities('pytorch', 'imx500')

    rep_gen = build_representative_dataset_gen(
        n_batches  = CALIB_BATCHES,
        batch_size = CALIB_BATCH_SZ,
    )

    quantized_model, quant_info = mct.ptq.pytorch_post_training_quantization(
        in_module                   = model,
        representative_data_gen     = rep_gen,
        target_platform_capabilities = target_platform_cap,
    )

    onnx_int8_paper_path = os.path.join(EXPORT_DIR, f"{name}_int8_ptq_paper.onnx")
    mct.exporter.pytorch_export_model(
        model            = quantized_model,
        save_model_path  = onnx_int8_paper_path,
        repr_dataset     = rep_gen,
    )
    size_mb = os.path.getsize(onnx_int8_paper_path) / 1024**2
    print(f"  ✓ INT8 PTQ (paper) → {onnx_int8_paper_path}  ({size_mb:.2f} MB)")

    # ── Q-3 calibration size sweep ────────────────────────────────────────────
    print(f"\n--- Q-3: INT8 PTQ calibration size sweep {CALIB_SIZES} ---")
    for n_calib in CALIB_SIZES:
        print(f"\n  Calibrating with {n_calib} images...")
        out_path = os.path.join(EXPORT_DIR, f"{name}_int8_ptq_calib{n_calib}.onnx")

        if os.path.exists(out_path):
            print(f"  Already exists, skipping → {out_path}")
            continue

        # Reload fresh model for each calibration run
        model_fresh = load_model(checkpoint_path)

        rep_gen_n = build_representative_dataset_gen(
            n_images   = n_calib,
            batch_size = min(64, n_calib),
        )

        q_model, _ = mct.ptq.pytorch_post_training_quantization(
            in_module                   = model_fresh,
            representative_data_gen     = rep_gen_n,
            target_platform_capabilities = target_platform_cap,
        )

        mct.exporter.pytorch_export_model(
            model            = q_model,
            save_model_path  = out_path,
            repr_dataset     = rep_gen_n,
        )
        size_mb = os.path.getsize(out_path) / 1024**2
        print(f"  ✓ INT8 PTQ (calib={n_calib}) → {out_path}  ({size_mb:.2f} MB)")

    print(f"\n✓ PTQ experiments complete. Files in {EXPORT_DIR}/")


# =============================================================================
# STEP 3: Q-4 — QAT fine-tuning
# =============================================================================

def step_qat(checkpoint_path):
    """
    Q-4: Quantization-Aware Training.
    
    Fine-tunes the pretrained model with fake quantization nodes inserted,
    then applies MCT PTQ on the adapted weights. This gives the model a 
    chance to adapt to quantization noise during training.
    
    Runs for QAT_STEPS steps (~0.3 epoch) at a reduced learning rate.
    Uses GT-only loss (no distillation needed for QAT adaptation).
    """
    print(f"\n{'='*62}")
    print(f"  Q-4: QAT Fine-tuning")
    print(f"  Starting from: {checkpoint_path}")
    print(f"  Steps: {QAT_STEPS}  LR: {QAT_LR}  Batch: {QAT_BATCH_SIZE}")
    print(f"{'='*62}\n")

    try:
        import model_compression_toolkit as mct
    except ImportError:
        raise ImportError(
            "model-compression-toolkit not installed.\n"
            "Install with: pip install model-compression-toolkit"
        )

    # ── Load pretrained model ─────────────────────────────────────────────────
    model = load_model(checkpoint_path)

    # ── Insert fake quantization nodes (PyTorch native QAT) ──────────────────
    # QAT must run on CPU — PyTorch quantization is CPU-only
    qat_device = "cpu"

    model.qconfig = torch.quantization.get_default_qat_qconfig("qnnpack")
    model.train()

    # Fuse Conv + BN + ReLU before inserting fake quant nodes
    # Critical: fused layers quantize together, preserving more accuracy
    def _fuse_sequential(module):
        for name, child in module.named_children():
            if isinstance(child, nn.Sequential):
                layers = list(child.named_children())
                i = 0
                while i < len(layers) - 2:
                    n1, l1 = layers[i]
                    n2, l2 = layers[i+1]
                    n3, l3 = layers[i+2]
                    if (isinstance(l1, nn.Conv2d) and
                        isinstance(l2, nn.BatchNorm2d) and
                        isinstance(l3, nn.ReLU)):
                        try:
                            torch.quantization.fuse_modules(
                                child, [n1, n2, n3], inplace=True
                            )
                        except Exception:
                            pass
                    i += 1
            _fuse_sequential(child)

    _fuse_sequential(model)
    torch.quantization.prepare_qat(model, inplace=True)
    model = model.to(qat_device)
    model.train()
    print("  Fake quantization nodes inserted ✓\n")

    # ── Dataloader — GT only, no distillation needed for QAT ─────────────────
    train_ds = PicoSAMDataset(
        image_root      = os.path.join(COCO_ROOT, "train2017"),
        annotation_file = os.path.join(COCO_ROOT, "annotations", "instances_train2017.json"),
        image_size      = IMAGE_SIZE,
        cache_dir       = CACHE_DIR_SAM3,
        require_cache   = False,
        subset_fraction = SUBSET_FRACTION if SUBSET_FRACTION < 1.0 else None,
    )
    train_loader = DataLoader(
        train_ds, batch_size=QAT_BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=False,   # pin_memory=False for CPU
        drop_last=True, collate_fn=custom_collate,
    )

    optimizer = optim.AdamW(model.parameters(), lr=QAT_LR, weight_decay=1e-4)
    # data_iter = itertools.cycle(train_loader)
    t_start = time.time()

    step = 0
    pbar = tqdm(total=QAT_STEPS, desc="  QAT fine-tuning")
    while step < QAT_STEPS:
        for imgs, masks, _, _ in train_loader:
            if step >= QAT_STEPS:
                break

            imgs  = imgs.to(qat_device)
            masks = masks.to(qat_device)

            pred_logits = model(imgs)

            L_gt   = bce_dice_loss(pred_logits, masks, tau=TAU)
            L_area = area_loss(pred_logits, masks, min_ratio=RHO)
            loss   = L_gt + AREA_WEIGHT * L_area

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if step == 1000:
                model.apply(torch.quantization.disable_observer)
                print("\n  Observers frozen at step 1000")

            step += 1
            pbar.update(1)

            if step % 200 == 0:
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    pbar.close()

    elapsed = (time.time() - t_start) / 60
    print(f"\n  QAT fine-tuning complete in {elapsed:.1f} minutes")

    # ORIGINAL

    # # ── Convert to fully quantized INT8 model ─────────────────────────────────
    # model.eval()
    # torch.quantization.convert(model, inplace=True)
    # print("  Converted to fully quantized INT8 ✓")

    # # ── Save QAT checkpoint ───────────────────────────────────────────────────
    # name = os.path.basename(checkpoint_path).replace(".pth", "")
    # qat_ckpt_path = os.path.join(CHECKPOINT_DIR, f"{name}_qat.pth")
    # torch.save({"model_state": model.state_dict(), "qat_steps": QAT_STEPS}, qat_ckpt_path)
    # print(f"  QAT checkpoint → {qat_ckpt_path}")

    # MODIFIED

    # ── Save float weights BEFORE convert() — MCT needs these ────────────────
    # After convert() the float weights are gone and can't be loaded into
    # a standard PicoSAM3(). Save them now while they're still float.
    model.eval()
    name = os.path.basename(checkpoint_path).replace(".pth", "")
    float_adapted_path = os.path.join(CHECKPOINT_DIR, f"{name}_qat_float_adapted.pth")

    # Filter out fake_quant and observer buffers — keep only the adapted weights
    
    # clean_state = {
    #     k: v for k, v in model.state_dict().items()
    #     if "fake_quant" not in k and "observer" not in k
    # }

    clean_state = {
    k: v for k, v in model.state_dict().items()
    if "activation_post_process" not in k
    and "fake_quant" not in k
    and "observer" not in k
    }
    torch.save({"model_state": clean_state, "qat_steps": QAT_STEPS}, float_adapted_path)
    print(f"  Float-adapted weights saved → {float_adapted_path}")

    # Now convert (only needed if you want to verify the int8 model directly)
    torch.quantization.convert(model, inplace=True)
    print("  Converted to fully quantized INT8 ✓")

    # ── Now apply MCT PTQ on the QAT-adapted model ────────────────────────────
    # Re-load the original pretrained weights but now fine-tune with MCT PTQ
    # This gives a cleaner quantization than PyTorch-native QAT alone
    print(f"\n  Applying MCT PTQ on QAT-adapted model...")
    model_for_mct = load_model(float_adapted_path)  # Load the QAT-adapted weights for MCT PTQ

    # The QAT fine-tuning adapted the weights; now quantize with MCT
    # target_platform_cap = mct.get_target_platform_capabilities(
    #     fw_name              = "pytorch",
    #     target_platform_name = "default",
    # )
    target_platform_cap = mct.get_target_platform_capabilities('pytorch', 'imx500')
    rep_gen = build_representative_dataset_gen(
        n_batches  = CALIB_BATCHES,
        batch_size = CALIB_BATCH_SZ,
    )

    q_model, _ = mct.ptq.pytorch_post_training_quantization(
        in_module                   = model_for_mct,
        representative_data_gen     = rep_gen,
        target_platform_capabilities = target_platform_cap,
    )

    onnx_qat_path = os.path.join(EXPORT_DIR, f"{name}_int8_qat.onnx")
    mct.exporter.pytorch_export_model(
        model           = q_model,
        save_model_path = onnx_qat_path,
        repr_dataset    = rep_gen,
    )
    size_mb = os.path.getsize(onnx_qat_path) / 1024**2
    print(f"  ✓ INT8 QAT → {onnx_qat_path}  ({size_mb:.2f} MB)")

    return onnx_qat_path


# =============================================================================
# STEP 4: Evaluate all exported ONNX models
# =============================================================================

def step_evaluate(n_eval=2000, checkpoint_path=None):

    # NEWLY ADDED (JUST A CHECK)
    try:
        import mct_quantizers
    except ImportError:
        print("  Warning: mct-quantizers not installed.")
        print("  INT8 ONNX models cannot be evaluated without it.")
        print("  Install: pip install mct-quantizers")

    """
    Evaluate all ONNX models in EXPORT_DIR and print a comparison table.
    Uses global intersection/union accumulation for correct mIoU.
    """
    print(f"\n{'='*62}")
    print(f"  Evaluation — all ONNX variants")
    print(f"  Eval samples: {n_eval}")
    print(f"{'='*62}\n")

    onnx_files = sorted(glob.glob(os.path.join(EXPORT_DIR, "*.onnx")))
    if not onnx_files:
        print(f"No ONNX files found in {EXPORT_DIR}/")
        return {}

    # results = {}
    # for onnx_path in onnx_files:
    #     name    = os.path.basename(onnx_path).replace(".onnx", "")
    #     size_mb = os.path.getsize(onnx_path) / 1024**2
    #     try:
    #         miou = evaluate_onnx_miou(onnx_path, n_eval=n_eval)
    #         results[name] = {"miou": miou, "size_mb": size_mb}
    #         print(f"  {name:<55} mIoU: {miou:.2f}%  Size: {size_mb:.2f} MB")
    #     except Exception as e:
    #         print(f"  {name:<55} ERROR: {e}")

    results = {}
    for onnx_path in onnx_files:
        name    = os.path.basename(onnx_path).replace(".onnx", "")
        size_mb = os.path.getsize(onnx_path) / 1024**2
        miou    = evaluate_onnx_miou(onnx_path, n_eval=n_eval)

        if miou == 0.0 and "int8" in name and checkpoint_path is not None:
            print(f"    ONNX load failed — falling back to PyTorch MCT evaluation...")
            try:
                import model_compression_toolkit as mct
                ckpt = (checkpoint_path.replace(".pth", "_qat_float_adapted.pth")
                        if "qat" in name else checkpoint_path)
                if not os.path.exists(ckpt):
                    ckpt = checkpoint_path
                model_fresh = load_model(ckpt)
                if "calib" in name:
                    n_calib = int(''.join(filter(str.isdigit, name.split("calib")[-1])))
                    rep_gen = build_representative_dataset_gen(
                        n_images=n_calib, batch_size=min(64, n_calib))
                else:
                    rep_gen = build_representative_dataset_gen(
                        n_batches=CALIB_BATCHES, batch_size=CALIB_BATCH_SZ)
                
                # These 4 lines must be OUTSIDE the if/else — run for ALL int8 variants
                target_platform_cap = mct.get_target_platform_capabilities('pytorch', 'imx500')
                q_model, _ = mct.ptq.pytorch_post_training_quantization(
                    in_module=model_fresh,
                    representative_data_gen=rep_gen,
                    target_platform_capabilities=target_platform_cap,
                )

                # miou = evaluate_pytorch_miou(q_model, device="cpu")

                eval_device = "cuda" if torch.cuda.is_available() else "cpu"
                q_model = q_model.to(eval_device)
                miou = evaluate_pytorch_miou(q_model, device=eval_device)

                print(f"    PyTorch fallback mIoU: {miou:.2f}%")
            except Exception as e2:
                print(f"    Fallback also failed: {e2}")

        results[name] = {"miou": miou, "size_mb": size_mb}
        print(f"  {name:<55} mIoU: {miou:.2f}%  Size: {size_mb:.2f} MB")

    # ── Comparison table ──────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"  QUANTIZATION EXPERIMENT RESULTS")
    print(f"{'='*80}")
    print(f"  {'Variant':<45} {'Precision':<12} {'mIoU':>8} {'Size':>9} {'Δ mIoU':>8}")
    print(f"  {'─'*45} {'─'*12} {'─'*8} {'─'*9} {'─'*8}")

    # Find fp32 baseline for delta
    fp32_miou = None
    for name, r in results.items():
        if "fp32" in name and "ptq" not in name and "qat" not in name:
            fp32_miou = r["miou"]
            break

    for name, r in results.items():
        if   "fp32" in name and "ptq" not in name: prec = "fp32"
        elif "fp16" in name:                        prec = "fp16 PTQ"
        elif "qat"  in name:                        prec = "int8 QAT"
        elif "paper" in name:                       prec = "int8 PTQ"
        elif "calib" in name:
            c    = name.split("calib")[-1]
            prec = f"int8 PTQ c={c}"
        else:                                       prec = "unknown"

        delta = f"{r['miou'] - fp32_miou:+.2f}%" if fp32_miou else "N/A"
        print(f"  {name:<45} {prec:<12} {r['miou']:>7.2f}%  {r['size_mb']:>7.2f} MB  {delta:>8}")

    print(f"\n  Paper reference (int8 PTQ, full dataset): 65.34% mIoU, 1.31 MB")
    print(f"{'='*80}\n")
    return results


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PicoSAM3 Quantization Experiments")
    parser.add_argument(
        "--step",
        choices=["export", "ptq", "qat", "evaluate", "all"],
        required=True,
        help=(
            "export   : Q-1 fp32 ONNX export\n"
            "ptq      : Q-2 fp16 + Q-3 INT8 PTQ calibration sweep\n"
            "qat      : Q-4 INT8 QAT fine-tuning\n"
            "evaluate : mIoU evaluation of all ONNX variants\n"
            "all      : run all steps in sequence"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to .pth checkpoint file.",
    )
    parser.add_argument(
        "--eval_samples",
        type=int,
        default=2000,
        help="Number of val annotations for evaluation (default: 2000)",
    )
    args = parser.parse_args()

    # Auto-detect checkpoint if not provided
    if args.checkpoint is None:
        candidates = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, "*_best.pth")))
        if candidates:
            args.checkpoint = candidates[-1]
            print(f"Auto-detected checkpoint: {args.checkpoint}")
        else:
            parser.error("--checkpoint required. Train a model first.")

    if args.step == "export" or args.step == "all":
        step_export(args.checkpoint)

    if args.step == "ptq" or args.step == "all":
        step_ptq(args.checkpoint)

    if args.step == "qat" or args.step == "all":
        step_qat(args.checkpoint)

    # if args.step == "evaluate" or args.step == "all":
    #     step_evaluate(n_eval=args.eval_samples)

    if args.step == "evaluate" or args.step == "all":
        step_evaluate(n_eval=args.eval_samples, checkpoint_path=args.checkpoint)



# RUNNING THE CODE

# Run everything on your baseline model
# python quantize.py --step all --checkpoint checkpoints/picosam3_baseline_best.pth

# Or run on your SAM3 distilled model
# python quantize.py --step all --checkpoint checkpoints/picosam3_distill_sam3_tau5.0_best.pth