

import os
import sys
import argparse
import random
import subprocess
import numpy as np
import tensorflow as tf
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config   import COCO_ROOT, IMAGE_SIZE
from utils_tf import pad_bbox_to_square

# ── Config ────────────────────────────────────────────────────────────────────
CORAL_BASE = 'exports_coral_tf'
N_CALIB    = 200

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

os.makedirs(CORAL_BASE, exist_ok=True)


# =============================================================================
# MODEL BUILDER  —  must match model_tf.py exactly
# =============================================================================

def build_picosam3(input_shape=(96, 96, 3)):

    from tensorflow.keras import layers

    def depthwise_block(x, out_channels, name_prefix):
        x = layers.DepthwiseConv2D(kernel_size=3, padding='same', use_bias=False, name=f'{name_prefix}_dw')(x)
        x = layers.BatchNormalization(name=f'{name_prefix}_dw_bn')(x)
        x = layers.ReLU(name=f'{name_prefix}_dw_relu')(x)
        x = layers.Conv2D(out_channels, kernel_size=1, use_bias=False, name=f'{name_prefix}_pw')(x)
        x = layers.BatchNormalization(name=f'{name_prefix}_pw_bn')(x)
        x = layers.ReLU(name=f'{name_prefix}_pw_relu')(x)
        return x

    inputs = tf.keras.Input(shape=(96, 96, 3), batch_size=1, name='input')

    # Encoder
    f1 = depthwise_block(inputs, 48, 'enc1')
    d1 = layers.Conv2D(48, 3, strides=2, padding='same', use_bias=False, name='down1')(f1)

    f2 = depthwise_block(d1, 96, 'enc2')
    d2 = layers.Conv2D(96, 3, strides=2, padding='same', use_bias=False, name='down2')(f2)

    f3 = depthwise_block(d2, 160, 'enc3')
    d3 = layers.Conv2D(160, 3, strides=2, padding='same', use_bias=False, name='down3')(f3)

    f4 = depthwise_block(d3, 256, 'enc4')
    d4 = layers.Conv2D(256, 3, strides=2, padding='same', use_bias=False, name='down4')(f4)

    # Bottleneck
    b = depthwise_block(d4, 320, 'btn1')
    b = depthwise_block(b, 320, 'btn2')

    # Decoder
    u1 = layers.UpSampling2D(size=2, interpolation='nearest', name='up1')(b)
    u1 = depthwise_block(u1, 192, 'dec1')
    u1 = layers.Add(name='add1')([u1, layers.Conv2D(192, 1, use_bias=True, name='skip4')(f4)])

    u2 = layers.UpSampling2D(size=2, interpolation='nearest', name='up2')(u1)
    u2 = depthwise_block(u2, 128, 'dec2')
    u2 = layers.Add(name='add2')([u2, layers.Conv2D(128, 1, use_bias=True, name='skip3')(f3)])

    u3 = layers.UpSampling2D(size=2, interpolation='nearest', name='up3')(u2)
    u3 = depthwise_block(u3, 80, 'dec3')
    u3 = layers.Add(name='add3')([u3, layers.Conv2D(80, 1, use_bias=True, name='skip2')(f2)])

    u4 = layers.UpSampling2D(size=2, interpolation='nearest', name='up4')(u3)
    u4 = depthwise_block(u4, 40, 'dec4')
    u4 = layers.Add(name='add4')([u4, layers.Conv2D(40, 1, use_bias=True, name='skip1')(f1)])

    # Refine (no ECA)
    u4 = layers.DepthwiseConv2D(kernel_size=3, padding='same', use_bias=False, name='refine_dw')(u4)
    u4 = layers.BatchNormalization(name='refine_bn')(u4)
    u4 = layers.ReLU(name='refine_relu')(u4)
    outputs = layers.Conv2D(1, kernel_size=1, name='output_logit')(u4)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name='PicoSAM3')

def build_pruned_picosam3(channel_info):

    from tensorflow.keras import layers

    def depthwise_block(x, out_channels, name_prefix):
        x = layers.DepthwiseConv2D(kernel_size=3, padding='same', use_bias=False, name=f'{name_prefix}_dw')(x)
        x = layers.BatchNormalization(name=f'{name_prefix}_dw_bn')(x)
        x = layers.ReLU(name=f'{name_prefix}_dw_relu')(x)
        x = layers.Conv2D(out_channels, kernel_size=1, use_bias=False, name=f'{name_prefix}_pw')(x)
        x = layers.BatchNormalization(name=f'{name_prefix}_pw_bn')(x)
        x = layers.ReLU(name=f'{name_prefix}_pw_relu')(x)
        return x

    c = channel_info  # shorthand

    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), batch_size=1, name='input')

    f1 = depthwise_block(inputs, c['enc1_pw'], 'enc1')
    d1 = layers.Conv2D(c['down1'], 3, strides=2, padding='same', use_bias=False, name='down1')(f1)

    f2 = depthwise_block(d1, c['enc2_pw'], 'enc2')
    d2 = layers.Conv2D(c['down2'], 3, strides=2, padding='same', use_bias=False, name='down2')(f2)

    f3 = depthwise_block(d2, c['enc3_pw'], 'enc3')
    d3 = layers.Conv2D(c['down3'], 3, strides=2, padding='same', use_bias=False, name='down3')(f3)

    f4 = depthwise_block(d3, c['enc4_pw'], 'enc4')
    d4 = layers.Conv2D(c['down4'], 3, strides=2, padding='same', use_bias=False, name='down4')(f4)

    b = depthwise_block(d4, c['btn1_pw'], 'btn1')
    b = depthwise_block(b,  c['btn2_pw'], 'btn2')

    u1 = layers.UpSampling2D(size=2, interpolation='nearest', name='up1')(b)
    u1 = depthwise_block(u1, c['dec1_pw'], 'dec1')
    u1 = layers.Add(name='add1')([u1, layers.Conv2D(c['skip4'], 1, use_bias=True, name='skip4')(f4)])

    u2 = layers.UpSampling2D(size=2, interpolation='nearest', name='up2')(u1)
    u2 = depthwise_block(u2, c['dec2_pw'], 'dec2')
    u2 = layers.Add(name='add2')([u2, layers.Conv2D(c['skip3'], 1, use_bias=True, name='skip3')(f3)])

    u3 = layers.UpSampling2D(size=2, interpolation='nearest', name='up3')(u2)
    u3 = depthwise_block(u3, c['dec3_pw'], 'dec3')
    u3 = layers.Add(name='add3')([u3, layers.Conv2D(c['skip2'], 1, use_bias=True, name='skip2')(f2)])

    u4 = layers.UpSampling2D(size=2, interpolation='nearest', name='up4')(u3)
    u4 = depthwise_block(u4, c['dec4_pw'], 'dec4')
    u4 = layers.Add(name='add4')([u4, layers.Conv2D(c['skip1'], 1, use_bias=True, name='skip1')(f1)])

    u4 = layers.DepthwiseConv2D(kernel_size=3, padding='same', use_bias=False, name='refine_dw')(u4)
    u4 = layers.BatchNormalization(name='refine_bn')(u4)
    u4 = layers.ReLU(name='refine_relu')(u4)
    outputs = layers.Conv2D(1, kernel_size=1, name='output_logit')(u4)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name='PicoSAM3_Pruned')


# =============================================================================
# STEP 1: Load weights and save as TF SavedModel with static batch=1
# =============================================================================

def save_static_savedmodel(weights_path, savedmodel_path, channels_path, keras_path, saved_model_dir, variant="baseline"):
    if os.path.exists(os.path.join(saved_model_dir, 'saved_model.pb')):
        print(f"  SavedModel already exists → {saved_model_dir}")
        return

    if savedmodel_path:
        # Load from existing SavedModel (for pruned models)
        print(f"  Loading from SavedModel...")
        loaded = tf.saved_model.load(savedmodel_path)
        infer = loaded.signatures['serving_default']

        @tf.function(input_signature=[tf.TensorSpec(shape=[1, IMAGE_SIZE, IMAGE_SIZE, 3], dtype=tf.float32)])
        def serving(x):
            return list(infer(x).values())[0]

        print(f"  Saving TF SavedModel with static batch=1...")
        tf.saved_model.save(loaded, saved_model_dir, signatures={'serving_default': serving})
        print(f"  ✓ SavedModel → {saved_model_dir}")
        return
    elif keras_path:
        print(f"  Loading .keras model directly...")
        model = tf.keras.models.load_model(keras_path)
        model.trainable = False
    elif channels_path:
        import json
        with open(channels_path) as f:
            channel_info = json.load(f)
        print(f"  Building pruned model from channel info...")
        model = build_pruned_picosam3(channel_info)
        model.load_weights(weights_path)
    else:
        from model_tf import build_picosam3, build_picosam3_narrow, build_picosam3_wide
        if variant == "narrow":
            model = build_picosam3_narrow()
        elif variant == "wide":
            model = build_picosam3_wide()
        else:
            model = build_picosam3()
        model.load_weights(weights_path)
    model.trainable = False

    @tf.function(input_signature=[tf.TensorSpec(shape=[1, IMAGE_SIZE, IMAGE_SIZE, 3], dtype=tf.float32)])
    def serving(x):
        return model(x, training=False)

    print(f"  Saving TF SavedModel with static batch=1...")
    tf.saved_model.save(model, saved_model_dir, signatures={'serving_default': serving})
    print(f"  ✓ SavedModel → {saved_model_dir}")


# =============================================================================
# STEP 2: Build calibration data (NHWC)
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
            samples.append(arr[np.newaxis, ...])  # (1, 96, 96, 3) NHWC
        except Exception:
            continue

    calib = np.concatenate(samples, axis=0)
    np.save(calib_npy_path, calib)
    print(f"  ✓ Calibration data → {os.path.basename(calib_npy_path)}  {calib.shape}")
    return calib


# =============================================================================
# STEP 3: SavedModel → TFLite INT8
# =============================================================================

def convert_to_tflite_int8(saved_model_dir, tflite_int8_path, calib_arr):
    if os.path.exists(tflite_int8_path):
        size_mb = os.path.getsize(tflite_int8_path) / 1024**2
        print(f"  INT8 TFLite already exists → {os.path.basename(tflite_int8_path)}  ({size_mb:.2f} MB)")
        return

    print(f"  Converting SavedModel → TFLite INT8...")

    def representative_dataset_gen():
        for i in range(len(calib_arr)):
            yield [calib_arr[i:i+1].astype(np.float32)]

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
# STEP 4: Compile for Edge TPU
# =============================================================================

def compile_for_edgetpu(tflite_int8_path, out_dir):
    edgetpu_path = tflite_int8_path.replace('.tflite', '_edgetpu.tflite')

    if os.path.exists(edgetpu_path):
        print(f"  Edge TPU model already exists → {os.path.basename(edgetpu_path)}")
        return edgetpu_path

    print(f"  Compiling for Edge TPU...")
    result = subprocess.run(
        ['edgetpu_compiler', tflite_int8_path, '-o', out_dir],
        capture_output=True, text=True
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"  WARNING: edgetpu_compiler failed:\n{result.stderr}")
        return None

    if os.path.exists(edgetpu_path):
        size_mb = os.path.getsize(edgetpu_path) / 1024**2
        print(f"  ✓ Edge TPU → {os.path.basename(edgetpu_path)}  ({size_mb:.2f} MB)")
        return edgetpu_path
    return None


# =============================================================================
# STEP 5: Evaluate mIoU
# =============================================================================

def evaluate_tflite_miou(tflite_path, n_eval=2000):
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

    coco      = COCO(f'{COCO_ROOT}/annotations/instances_val2017.json')
    img_dir   = f'{COCO_ROOT}/val2017'
    all_anns  = [a for a in coco.loadAnns(coco.getAnnIds()) if not a.get('iscrowd', 0)]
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

            arr = np.array(crop, dtype=np.float32) / 255.0
            arr = (arr - MEAN) / STD
            arr = arr[np.newaxis, ...]  # (1, 96, 96, 3) NHWC

            if is_int8_in:
                arr = np.clip(np.round(arr / in_scale + in_zp), -128, 127).astype(np.int8)

            interp.set_tensor(in_d['index'], arr)
            interp.invoke()
            out = interp.get_tensor(out_d['index'])  # (1, 96, 96, 1) NHWC

            logit = out[0, :, :, 0].astype(np.float32)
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

        except Exception:
            continue

    miou = (total_i / total_u * 100.0) if total_u > 0 else 0.0
    return miou


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Convert TF/Keras PicoSAM3 to TFLite INT8 for Coral Edge TPU"
    )
    # parser.add_argument("--weights",    type=str, required=True,
    #                     help="Path to .weights.h5 file (exported from .venv_train)")
    parser.add_argument("--weights", type=str, default=None,
                    help="Path to .weights.h5 file (for baseline model)")
    parser.add_argument("--savedmodel", type=str, default=None,
                    help="Path to SavedModel directory (for pruned models)")
    parser.add_argument("--channels", type=str, default=None,
                    help="Path to _channels.json file (for pruned models with --weights)")
    parser.add_argument("--keras", type=str, default=None,
                help="Path to .keras file (for narrow/wide variants trained in TF 2.15)")
    parser.add_argument("--variant", choices=["baseline", "narrow", "wide"], default="baseline",
                    help="Model variant for width scaling")
    parser.add_argument("--name",       type=str, required=True,
                        help="Model name (used for output folder and file names)")
    parser.add_argument("--n_eval",     type=int, default=2000,
                        help="Number of COCO val annotations for mIoU evaluation")
    parser.add_argument("--n_calib",    type=int, default=N_CALIB,
                        help="Number of calibration samples (default: 200)")
    parser.add_argument("--eval_only",  action="store_true",
                        help="Skip conversion, only evaluate existing TFLite files")
    parser.add_argument("--no_edgetpu", action="store_true",
                        help="Skip edgetpu_compiler step")
    args = parser.parse_args()

    out_dir          = os.path.join(CORAL_BASE, args.name)
    saved_model_dir  = os.path.join(out_dir, 'saved_model')
    tflite_int8_path = os.path.join(out_dir, f'{args.name}_int8.tflite')
    calib_npy_path   = os.path.join(out_dir, f'{args.name}_calib.npy')
    edgetpu_path     = tflite_int8_path.replace('.tflite', '_edgetpu.tflite')

    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*62}")
    print(f"  Model   : {args.name}")
    print(f"  Weights : {args.weights}")
    print(f"  Output  : {out_dir}")
    print(f"{'='*62}\n")

    if not args.eval_only:
        print("Step 1: Weights → TF SavedModel")
        # save_static_savedmodel(args.weights, saved_model_dir)
        # save_static_savedmodel(args.weights, args.savedmodel, saved_model_dir)
        # save_static_savedmodel(args.weights, args.savedmodel, args.channels, saved_model_dir)
        # save_static_savedmodel(args.weights, args.savedmodel, args.channels, args.keras, saved_model_dir)
        save_static_savedmodel(args.weights, args.savedmodel, args.channels, args.keras, saved_model_dir, variant=args.variant)

        print("\nStep 2: Calibration data")
        calib_arr = build_calibration_data(calib_npy_path, n=args.n_calib)

        print("\nStep 3: SavedModel → TFLite INT8")
        convert_to_tflite_int8(saved_model_dir, tflite_int8_path, calib_arr)

        if not args.no_edgetpu:
            print("\nStep 4: Edge TPU compilation")
            compile_for_edgetpu(tflite_int8_path, out_dir)
        else:
            print("\nStep 4: Skipping Edge TPU compilation (--no_edgetpu)")

    print("\nStep 5: Evaluating mIoU")
    results = {}

    if os.path.exists(tflite_int8_path):
        miou_int8 = evaluate_tflite_miou(tflite_int8_path, n_eval=args.n_eval)
        results['int8'] = miou_int8
        print(f"  INT8 mIoU : {miou_int8:.2f}%")

    # if os.path.exists(edgetpu_path):
    #     miou_edgetpu = evaluate_tflite_miou(edgetpu_path, n_eval=args.n_eval)
    #     results['edgetpu'] = miou_edgetpu
    #     print(f"  Edge TPU mIoU : {miou_edgetpu:.2f}%")
    
    if os.path.exists(edgetpu_path):
        edgetpu_mb = os.path.getsize(edgetpu_path) / 1024**2
        print(f"  Edge TPU model ready → {os.path.basename(edgetpu_path)}  ({edgetpu_mb:.2f} MB)")
        print(f"  Edge TPU mIoU must be measured on Coral hardware.")

    print(f"\n{'='*62}")
    print(f"  RESULTS: {args.name}")
    print(f"{'='*62}")
    if os.path.exists(tflite_int8_path):
        int8_mb = os.path.getsize(tflite_int8_path) / 1024**2
        print(f"  INT8 TFLite : {int8_mb:.2f} MB  mIoU: {results.get('int8', 'N/A'):.2f}%")
    if os.path.exists(edgetpu_path):
        edgetpu_mb = os.path.getsize(edgetpu_path) / 1024**2
        # print(f"  Edge TPU    : {edgetpu_mb:.2f} MB  mIoU: {results.get('edgetpu', 'N/A'):.2f}%")
        print(f"  Edge TPU    : {edgetpu_mb:.2f} MB  (evaluate on Coral hardware)")
    print(f"{'='*62}\n")


if __name__ == "__main__":
    main()