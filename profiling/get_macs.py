
import os
import sys
import tempfile
import numpy as np
import tensorflow as tf
from pycocotools.coco import COCO

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tf_pipeline"))
sys.path.insert(0, os.path.join(_ROOT, "deployment"))
from config import COCO_ROOT, IMAGE_SIZE
from utils_tf import pad_bbox_to_square
from PIL import Image
import random

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
N_CALIB = 50  # fewer samples just to get MACs

os.chdir(_ROOT)

MODELS = {
    'baseline_tf' : {
        'keras'   : 'checkpoints_tf/picosam3_tf_distill_sam3_tau5.0_best.keras',
        'variant' : 'baseline',
        'channels': None,
    },
    'pruned_tf_p10': {
        'weights'  : 'checkpoints_tf/pruned_tf_p10_best.weights.h5',
        'channels' : 'checkpoints_tf/pruned_tf_p10_best_channels.json',
        'variant'  : 'pruned',
    },
    'pruned_tf_p20': {
        'weights'  : 'checkpoints_tf/pruned_tf_p20_best.weights.h5',
        'channels' : 'checkpoints_tf/pruned_tf_p20_best_channels.json',
        'variant'  : 'pruned',
    },
    'pruned_tf_p30': {
        'weights'  : 'checkpoints_tf/pruned_tf_p30_best.weights.h5',
        'channels' : 'checkpoints_tf/pruned_tf_p30_best_channels.json',
        'variant'  : 'pruned',
    },
    'narrow_tf': {
        'keras'   : 'checkpoints_tf/picosam3_tf_distill_sam3_tau5.0_narrow_best.keras',
        'variant' : 'narrow',
        'channels': None,
    },
    'wide_tf': {
        'keras'   : 'checkpoints_tf/picosam3_tf_distill_sam3_tau5.0_wide_best.keras',
        'variant' : 'wide',
        'channels': None,
    },
}


def build_model(variant, weights_path=None, channels_path=None, keras_path=None):
    from model_tf import build_picosam3, build_picosam3_narrow, build_picosam3_wide
    if variant == 'narrow':
        model = build_picosam3_narrow()
    elif variant == 'wide':
        model = build_picosam3_wide()
    elif variant == 'pruned':
        import json
        from coral_convert_tf import build_pruned_picosam3
        with open(channels_path) as f:
            channel_info = json.load(f)
        model = build_pruned_picosam3(channel_info)
    else:
        model = build_picosam3()
    
    if keras_path:
        model.load_weights(keras_path, by_name=True)
    else:
        model.load_weights(weights_path, by_name=True)
    return model


def get_calib_data(n=N_CALIB):
    coco    = COCO(f'{COCO_ROOT}/annotations/instances_val2017.json')
    img_dir = f'{COCO_ROOT}/val2017'
    all_anns = [a for a in coco.loadAnns(coco.getAnnIds()) if not a.get('iscrowd', 0)]
    selected = random.Random(42).sample(all_anns, min(n, len(all_anns)))
    samples  = []
    for ann in selected:
        try:
            info = coco.loadImgs(ann['image_id'])[0]
            img  = Image.open(f"{img_dir}/{info['file_name']}").convert('RGB')
            W, H = img.size
            x1, y1, x2, y2 = pad_bbox_to_square(ann['bbox'], W, H, padding=0.1)
            crop = img.crop((x1, y1, x2, y2)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
            arr  = (np.array(crop, dtype=np.float32) / 255.0 - MEAN) / STD
            samples.append(arr[np.newaxis, ...])
        except:
            continue
    return np.concatenate(samples, axis=0)


def convert_and_get_macs(name, config):
    print(f"\n{'='*55}")
    print(f"  Processing: {name}")
    print(f"{'='*55}")

    keras_path    = config.get('keras')
    weights_path  = config.get('weights')
    channels_path = config.get('channels')
    variant       = config['variant']

    check_path = keras_path or weights_path
    if not check_path or not os.path.exists(check_path):
        print(f"  SKIPPED — model file not found")
        return None

    # Build model
    model = build_model(variant, weights_path, channels_path, keras_path)
    model.trainable = False

    # Save to temp SavedModel
    with tempfile.TemporaryDirectory() as tmpdir:
        saved_model_dir  = os.path.join(tmpdir, 'saved_model')
        tflite_path      = os.path.join(tmpdir, f'{name}_int8.tflite')

        @tf.function(input_signature=[tf.TensorSpec(shape=[1, IMAGE_SIZE, IMAGE_SIZE, 3], dtype=tf.float32)])
        def serving(x):
            return model(x, training=False)

        tf.saved_model.save(model, saved_model_dir, signatures={'serving_default': serving})

        # Get calibration data
        calib = get_calib_data()

        def representative_dataset_gen():
            for i in range(len(calib)):
                yield [calib[i:i+1].astype(np.float32)]

        # Convert to INT8 TFLite
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        converter.optimizations             = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset    = representative_dataset_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type      = tf.int8
        converter.inference_output_type     = tf.int8

        # Capture stdout to get MACs
        import io
        from contextlib import redirect_stdout
        f = io.StringIO()
        with redirect_stdout(f):
            tflite_model = converter.convert()
        output = f.getvalue()

        # Extract MACs from output
        macs = 0
        for line in output.splitlines():
            if 'equivalently' in line and 'MACs' in line:
                parts = line.split()
                for i, p in enumerate(parts):
                    if p == 'equivalently':
                        macs = float(parts[i+1]) * 1e9
                        break

        with open(tflite_path, 'wb') as f2:
            f2.write(tflite_model)

        size_mb = os.path.getsize(tflite_path) / 1024**2
        print(f"  INT8 size : {size_mb:.3f} MB")
        print(f"  MACs      : {macs/1e6:.3f} M ({macs/1e9:.3f} G)")

        return {'name': name, 'macs': macs, 'int8_size_mb': size_mb}


def main():
    all_results = []
    for name, config in MODELS.items():
        r = convert_and_get_macs(name, config)
        if r:
            all_results.append(r)

    print(f"\n{'='*55}")
    print(f"  MACs SUMMARY")
    print(f"{'='*55}")
    for r in all_results:
        print(f"  {r['name']:<18} : {r['macs']/1e6:>10.3f} M MACs  ({r['macs']/1e9:.3f} G)")
    print(f"{'='*55}")


if __name__ == '__main__':
    main()