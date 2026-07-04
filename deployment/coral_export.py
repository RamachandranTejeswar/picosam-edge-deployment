import os
import sys
import argparse
import random
import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "pytorch_pipeline"))
from config import COCO_ROOT, IMAGE_SIZE
from utils  import pad_bbox_to_square

# ── Preprocessing ─────────────────────────────────────────────────────────────
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Paths ─────────────────────────────────────────────────────────────────────
CORAL_BASE = 'exports_coral'
N_CALIB    = 200   # calibration samples for INT8 quantization


# =============================================================================
# STEP 1: ONNX → TF SavedModel
# =============================================================================

def convert_onnx_to_savedmodel(onnx_path, saved_model_dir):
    import onnx
    from onnx_tf.backend import prepare

    if os.path.exists(os.path.join(saved_model_dir, 'saved_model.pb')):
        print(f"  SavedModel already exists → {saved_model_dir}")
        return

    print(f"  Converting ONNX → TF SavedModel...")
    onnx_model = onnx.load(onnx_path)
    tf_rep = prepare(onnx_model)
    tf_rep.export_graph(saved_model_dir)
    print(f"  ✓ SavedModel → {saved_model_dir}")


# =============================================================================
# STEP 2: TF SavedModel → TFLite fp32
# =============================================================================

def convert_savedmodel_to_tflite_fp32(saved_model_dir, tflite_fp32_path):
    import tensorflow as tf

    if os.path.exists(tflite_fp32_path):
        size_mb = os.path.getsize(tflite_fp32_path) / 1024**2
        print(f"  fp32 TFLite already exists → {os.path.basename(tflite_fp32_path)}  ({size_mb:.2f} MB)")
        return

    print(f"  Converting SavedModel → TFLite fp32...")
    converter    = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    tflite_model = converter.convert()
    with open(tflite_fp32_path, 'wb') as f:
        f.write(tflite_model)
    size_mb = os.path.getsize(tflite_fp32_path) / 1024**2
    print(f"  ✓ TFLite fp32 → {os.path.basename(tflite_fp32_path)}  ({size_mb:.2f} MB)")


# =============================================================================
# STEP 3: Build calibration data
# =============================================================================

def build_calibration_data(calib_npy_path, n=N_CALIB):
    if os.path.exists(calib_npy_path):
        calib = np.load(calib_npy_path)
        print(f"  Reusing calibration data → {os.path.basename(calib_npy_path)}  {calib.shape}")
        return calib

    print(f"  Building calibration data ({n} samples)...")
    coco     = COCO(f'{COCO_ROOT}/annotations/instances_val2017.json')
    img_dir  = f'{COCO_ROOT}/val2017'
    all_anns = [a for a in coco.loadAnns(coco.getAnnIds()) if not a.get('iscrowd', 0)]
    selected = random.Random(42).sample(all_anns, min(n, len(all_anns)))

    samples = []
    for ann in selected:
        try:
            info = coco.loadImgs(ann['image_id'])[0]
            img  = Image.open(f"{img_dir}/{info['file_name']}").convert('RGB')
            W, H = img.size
            x1, y1, x2, y2 = pad_bbox_to_square(ann['bbox'], W, H, padding=0.1)
            crop = img.crop((x1, y1, x2, y2)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
            arr  = (np.array(crop, dtype=np.float32) / 255.0 - MEAN) / STD
            arr  = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # (1, 3, 96, 96) NCHW
            samples.append(arr)
        except Exception:
            continue

    calib = np.concatenate(samples, axis=0)  # (N, 3, 96, 96)
    np.save(calib_npy_path, calib)
    print(f"  ✓ Calibration data saved → {os.path.basename(calib_npy_path)}  {calib.shape}")
    return calib


# =============================================================================
# STEP 4: TF SavedModel → TFLite INT8
# =============================================================================

def convert_savedmodel_to_tflite_int8(saved_model_dir, tflite_int8_path, calib_arr):
    import tensorflow as tf

    if os.path.exists(tflite_int8_path):
        size_mb = os.path.getsize(tflite_int8_path) / 1024**2
        print(f"  INT8 TFLite already exists → {os.path.basename(tflite_int8_path)}  ({size_mb:.2f} MB)")
        return

    print(f"  Converting SavedModel → TFLite INT8...")

    def representative_dataset_gen():
        for i in range(len(calib_arr)):
            yield [calib_arr[i:i+1]]  # (1, 3, 96, 96) NCHW float32

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations             = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset    = representative_dataset_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type      = tf.int8
    converter.inference_output_type     = tf.int8

    tflite_model = converter.convert()
    with open(tflite_int8_path, 'wb') as f:
        f.write(tflite_model)
    size_mb = os.path.getsize(tflite_int8_path) / 1024**2
    print(f"  ✓ TFLite INT8 → {os.path.basename(tflite_int8_path)}  ({size_mb:.2f} MB)")


# =============================================================================
# STEP 5: Evaluate mIoU
# =============================================================================

def evaluate_tflite_miou(tflite_path, n_eval=2000):
    import tensorflow as tf

    print(f"\n  Evaluating mIoU: {os.path.basename(tflite_path)}  ({n_eval} annotations)...")

    interp = tf.lite.Interpreter(tflite_path)
    interp.allocate_tensors()
    in_d  = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]

    is_int8_in  = in_d["dtype"]  == np.int8
    is_int8_out = out_d["dtype"] == np.int8
    in_scale    = in_d["quantization"][0]  or 1.0
    in_zp       = in_d["quantization"][1]
    out_scale   = out_d["quantization"][0] or 1.0
    out_zp      = out_d["quantization"][1]

    print(f"  Input : {in_d['dtype'].__name__} {in_d['shape']}  scale={in_scale:.6f} zp={in_zp}")
    print(f"  Output: {out_d['dtype'].__name__} {out_d['shape']}  scale={out_scale:.6f} zp={out_zp}")

    coco     = COCO(f'{COCO_ROOT}/annotations/instances_val2017.json')
    img_dir  = f'{COCO_ROOT}/val2017'
    all_anns = [a for a in coco.loadAnns(coco.getAnnIds()) if not a.get('iscrowd', 0)]
    eval_anns = random.Random(42).sample(all_anns, min(n_eval, len(all_anns)))

    total_i = 0
    total_u = 0

    for ann in tqdm(eval_anns, desc="    mIoU"):
        try:
            info = coco.loadImgs(ann['image_id'])[0]
            img  = Image.open(f"{img_dir}/{info['file_name']}").convert('RGB')
            W, H = img.size
            x1, y1, x2, y2 = pad_bbox_to_square(ann['bbox'], W, H, padding=0.1)
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            crop = img.crop((x1, y1, x2, y2)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)

            # Preprocess NCHW
            arr = np.array(crop, dtype=np.float32) / 255.0
            arr = (arr - MEAN) / STD
            arr = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # (1, 3, 96, 96)

            if is_int8_in:
                arr = np.clip(np.round(arr / in_scale + in_zp), -128, 127).astype(np.int8)

            interp.set_tensor(in_d['index'], arr)
            interp.invoke()
            out = interp.get_tensor(out_d['index'])  # (1, 1, 96, 96)

            logit = out[0, 0].astype(np.float32)
            if is_int8_out:
                logit = (logit - out_zp) * out_scale

            pred = (logit >= 0.0)

            gt      = coco.annToMask(ann)
            gt_crop = gt[y1:y2, x1:x2]
            gt_rs   = np.array(Image.fromarray(gt_crop).resize(
                          (IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST))
            gt_bin  = (gt_rs > 0)

            total_i += np.logical_and(pred, gt_bin).sum()
            total_u += np.logical_or(pred, gt_bin).sum()

        except Exception as e:
            continue

    miou = (total_i / total_u * 100.0) if total_u > 0 else 0.0
    return miou


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Coral TFLite conversion + evaluation")
    parser.add_argument("--onnx",      type=str, required=True,
                        help="Path to fp32 ONNX model")
    parser.add_argument("--name",      type=str, required=True,
                        help="Model name (used for output folder and file names)")
    parser.add_argument("--n_eval",    type=int, default=2000,
                        help="Number of COCO val annotations for mIoU evaluation (default: 2000)")
    parser.add_argument("--n_calib",   type=int, default=N_CALIB,
                        help="Number of calibration samples (default: 200)")
    parser.add_argument("--eval_only", action="store_true",
                        help="Skip conversion, only evaluate existing TFLite files")
    args = parser.parse_args()

    # ── Output paths ──────────────────────────────────────────────────────────
    out_dir          = os.path.join(CORAL_BASE, args.name)
    saved_model_dir  = os.path.join(out_dir, 'saved_model')
    tflite_fp32_path = os.path.join(out_dir, f'{args.name}_fp32.tflite')
    tflite_int8_path = os.path.join(out_dir, f'{args.name}_int8.tflite')
    calib_npy_path   = os.path.join(out_dir, f'{args.name}_calib.npy')

    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*62}")
    print(f"  Model : {args.name}")
    print(f"  ONNX  : {args.onnx}")
    print(f"  Output: {out_dir}")
    print(f"{'='*62}\n")

    if not args.eval_only:
        # Step 1: ONNX → SavedModel
        print("Step 1: ONNX → TF SavedModel")
        convert_onnx_to_savedmodel(args.onnx, saved_model_dir)

        # Step 2: SavedModel → TFLite fp32
        print("\nStep 2: SavedModel → TFLite fp32")
        convert_savedmodel_to_tflite_fp32(saved_model_dir, tflite_fp32_path)

        # Step 3: Calibration data
        print("\nStep 3: Calibration data")
        calib_arr = build_calibration_data(calib_npy_path, n=args.n_calib)

        # Step 4: SavedModel → TFLite INT8
        print("\nStep 4: SavedModel → TFLite INT8")
        convert_savedmodel_to_tflite_int8(saved_model_dir, tflite_int8_path, calib_arr)

    # Step 5: Evaluate mIoU
    print("\nStep 5: Evaluating mIoU")
    results = {}

    if os.path.exists(tflite_fp32_path):
        miou_fp32 = evaluate_tflite_miou(tflite_fp32_path, n_eval=args.n_eval)
        results['fp32'] = miou_fp32
        print(f"  fp32 mIoU : {miou_fp32:.2f}%")

    if os.path.exists(tflite_int8_path):
        miou_int8 = evaluate_tflite_miou(tflite_int8_path, n_eval=args.n_eval)
        results['int8'] = miou_int8
        print(f"  INT8 mIoU : {miou_int8:.2f}%")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*62}")
    print(f"  RESULTS: {args.name}")
    print(f"{'='*62}")
    fp32_mb = os.path.getsize(tflite_fp32_path) / 1024**2 if os.path.exists(tflite_fp32_path) else 0
    int8_mb = os.path.getsize(tflite_int8_path) / 1024**2 if os.path.exists(tflite_int8_path) else 0
    print(f"  fp32 TFLite : {fp32_mb:.2f} MB  mIoU: {results.get('fp32', 'N/A'):.2f}%")
    print(f"  INT8 TFLite : {int8_mb:.2f} MB  mIoU: {results.get('int8', 'N/A'):.2f}%")
    if 'fp32' in results and 'int8' in results:
        print(f"  INT8 degradation: {results['fp32'] - results['int8']:+.2f}%")
    print(f"\n  Next step — compile for Edge TPU:")
    print(f"      edgetpu_compiler {tflite_int8_path}")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()