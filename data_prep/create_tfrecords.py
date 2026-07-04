import os
import sys
import argparse
import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm
import tensorflow as tf

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tf_pipeline"))
from config import COCO_ROOT, CACHE_DIR_SAM2, CACHE_DIR_SAM3, IMAGE_SIZE
from utils_tf import pad_bbox_to_square

# ── Config ────────────────────────────────────────────────────────────────────
TFRECORD_DIR = "dataset/tfrecords"
SHARD_SIZE   = 1000   # annotations per shard file
SUBSET_FRACTION = None  # set to e.g. 0.5 to match SUBSET_FRACTION in config.py

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# =============================================================================
# SERIALIZATION HELPERS
# =============================================================================

def _bytes_feature(value):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _float_feature(value):
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))


def serialize_sample(image_arr, mask_arr, teacher_logits, teacher_score):
    feature = {
        'image':          _bytes_feature(image_arr.tobytes()),
        'mask':           _bytes_feature(mask_arr.tobytes()),
        'teacher_logits': _bytes_feature(teacher_logits.tobytes()),
        'teacher_score':  _float_feature(float(teacher_score)),
    }
    example = tf.train.Example(features=tf.train.Features(feature=feature))
    return example.SerializeToString()


# =============================================================================
# PREPROCESSING  (same as dataset_tf.py __getitem__)
# =============================================================================

def preprocess_annotation(ann, coco, img_dir, image_size, cache_dir, require_cache):
    
    img_info  = coco.loadImgs(ann["image_id"])[0]
    file_name = img_info.get("file_name", f"{img_info['id']:012d}.jpg")
    img_path  = os.path.join(img_dir, file_name)

    image = Image.open(img_path).convert("RGB")
    mask  = coco.annToMask(ann)   # numpy (H, W) 0/1

    img_w, img_h = image.size
    x1, y1, x2, y2 = pad_bbox_to_square(ann["bbox"], img_w, img_h, padding=0.1)

    image_crop = image.crop((x1, y1, x2, y2))
    mask_crop  = Image.fromarray(mask).crop((x1, y1, x2, y2))

    # Resize — bilinear for image, nearest for mask (same as PyTorch dataset.py)
    image_rs = image_crop.resize((image_size, image_size), Image.BILINEAR)
    mask_rs  = mask_crop.resize((image_size, image_size), Image.NEAREST)

    # Normalize — ImageNet (same as PyTorch transforms.Normalize)
    image_arr = np.array(image_rs, dtype=np.float32) / 255.0
    image_arr = (image_arr - MEAN) / STD             # (H, W, 3) NHWC

    mask_arr  = np.array(mask_rs, dtype=np.float32)
    mask_arr  = mask_arr[:, :, np.newaxis]            # (H, W, 1)

    # Teacher logits
    if require_cache:
        cache_path = os.path.join(cache_dir, f"ann_{ann['id']}.pt")
        cached     = torch.load(cache_path, map_location="cpu", weights_only=False)
        tl         = cached["logits"].float().numpy()          # (1, H, W) PyTorch
        tl         = np.transpose(tl, (1, 2, 0))              # (H, W, 1) NHWC
        ts         = float(cached["score"])
    else:
        tl = np.zeros((image_size, image_size, 1), dtype=np.float32)
        ts = 0.0

    return image_arr, mask_arr, tl, np.float32(ts)


# =============================================================================
# MAIN CONVERSION
# =============================================================================

def convert_to_tfrecords(split, mode, teacher_name=None, subset_fraction=None):

    require_cache = (mode == "distill") and (split == "train")

    if teacher_name == "sam2":
        cache_dir = CACHE_DIR_SAM2
    elif teacher_name == "sam3":
        cache_dir = CACHE_DIR_SAM3
    else:
        cache_dir = CACHE_DIR_SAM3   # unused in baseline mode

    # Output directory name
    if mode == "distill" and teacher_name:
        tag = f"distill_{teacher_name}_{split}"
    else:
        tag = f"baseline_{split}"

    out_dir = os.path.join(TFRECORD_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)

    # ── Load COCO annotations ─────────────────────────────────────────────────
    img_dir     = os.path.join(COCO_ROOT, f"{split}2017")
    ann_file    = os.path.join(COCO_ROOT, "annotations", f"instances_{split}2017.json")
    coco        = COCO(ann_file)

    all_image_ids   = coco.getImgIds()
    existing_images = set()
    for img_id in all_image_ids:
        info      = coco.loadImgs(img_id)[0]
        file_name = info.get("file_name", f"{info['id']:012d}.jpg")
        if os.path.exists(os.path.join(img_dir, file_name)):
            existing_images.add(img_id)

    all_anns = [
        ann for ann in coco.loadAnns(coco.getAnnIds(imgIds=all_image_ids))
        if "segmentation" in ann
        and ann.get("iscrowd", 0) == 0
        and ann["image_id"] in existing_images
    ]

    # Subset sampling — must match train_tf.py SUBSET_FRACTION
    if subset_fraction is not None and subset_fraction < 1.0:
        rng      = np.random.RandomState(42)
        n        = max(1, int(len(all_anns) * subset_fraction))
        idx      = rng.choice(len(all_anns), n, replace=False)
        all_anns = [all_anns[i] for i in idx]
        print(f"Subset {subset_fraction*100:.0f}%: {len(all_anns):,} annotations")

    # Filter by cache if distill mode
    if require_cache:
        all_anns = [
            ann for ann in all_anns
            if os.path.exists(os.path.join(cache_dir, f"ann_{ann['id']}.pt"))
        ]
        print(f"Annotations with teacher cache: {len(all_anns):,}")
    else:
        print(f"Total annotations: {len(all_anns):,}")

    # ── Write sharded TFRecord files ──────────────────────────────────────────
    n_shards    = (len(all_anns) + SHARD_SIZE - 1) // SHARD_SIZE
    n_written   = 0
    n_errors    = 0

    print(f"\nWriting {n_shards} shards to {out_dir}/ ...")

    for shard_idx in range(n_shards):
        shard_anns = all_anns[shard_idx * SHARD_SIZE : (shard_idx + 1) * SHARD_SIZE]
        shard_path = os.path.join(out_dir, f"shard_{shard_idx:04d}.tfrecord")

        # Skip if already exists
        if os.path.exists(shard_path):
            n_written += len(shard_anns)
            continue

        options = tf.io.TFRecordOptions(compression_type="GZIP")
        with tf.io.TFRecordWriter(shard_path, options=options) as writer:
            for ann in tqdm(shard_anns,
                            desc=f"  Shard {shard_idx+1}/{n_shards}",
                            leave=False):
                try:
                    image_arr, mask_arr, tl, ts = preprocess_annotation(
                        ann, coco, img_dir, IMAGE_SIZE, cache_dir, require_cache
                    )
                    serialized = serialize_sample(image_arr, mask_arr, tl, ts)
                    writer.write(serialized)
                    n_written += 1
                except Exception as e:
                    n_errors += 1
                    continue

    print(f"\n✓ Conversion complete:")
    print(f"  Written  : {n_written:,} samples")
    print(f"  Errors   : {n_errors:,} samples skipped")
    print(f"  Output   : {out_dir}/")
    print(f"  Shards   : {n_shards}")
    return out_dir


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert COCO dataset to TFRecord")
    parser.add_argument("--split",   choices=["train", "val"], required=True)
    parser.add_argument("--mode",    choices=["baseline", "distill"], default="baseline")
    parser.add_argument("--teacher", choices=["sam2", "sam3"], default=None)
    parser.add_argument("--subset",  type=float, default=None,
                        help="Subset fraction — must match SUBSET_FRACTION in config.py")
    args = parser.parse_args()

    if args.mode == "distill" and args.teacher is None:
        parser.error("--teacher required when mode=distill")

    convert_to_tfrecords(
        split           = args.split,
        mode            = args.mode,
        teacher_name    = args.teacher,
        subset_fraction = args.subset,
    )
