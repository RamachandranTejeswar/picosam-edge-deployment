

import os
import sys
import numpy as np
import torch
import tensorflow as tf
from PIL import Image
from pycocotools.coco import COCO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils_tf import pad_bbox_to_square

# ImageNet normalization constants
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# TFRecord directory — must match create_tfrecords.py
TFRECORD_DIR = "dataset/tfrecords"


# =============================================================================
# PREPROCESSING HELPERS
# =============================================================================

def preprocess_image(image_pil, image_size):
    """float32 (H, W, 3) NHWC ImageNet normalized."""
    image_rs = image_pil.resize((image_size, image_size), Image.BILINEAR)
    arr      = np.array(image_rs, dtype=np.float32) / 255.0
    return (arr - MEAN) / STD


# def preprocess_mask(mask_pil, image_size):
#     """float32 (H, W, 1) NHWC binary."""
#     mask_rs = mask_pil.resize((image_size, image_size), Image.NEAREST)
#     return np.array(mask_rs, dtype=np.float32)[:, :, np.newaxis]

def preprocess_mask(mask_pil, image_size):
    """float32 (H, W, 1) NHWC binary."""
    mask_rs = mask_pil.resize((image_size, image_size), Image.NEAREST)
    arr = np.array(mask_rs, dtype=np.float32) / 255.0   # normalize to 0/1
    return arr[:, :, np.newaxis]


# =============================================================================
# DATASET CLASS  (used by generator mode and for dataset length)
# =============================================================================

class PicoSAMDataset:

    def __init__(
        self,
        image_root,
        annotation_file,
        image_size,
        cache_dir,
        require_cache   = True,
        subset_fraction = None,
        seed            = 42,
    ):
        self.coco          = COCO(annotation_file)
        self.image_dir     = image_root
        self.image_size    = image_size
        self.cache_dir     = cache_dir
        self.require_cache = require_cache

        # ── Check which images are on disk ────────────────────────────────────
        all_image_ids   = self.coco.getImgIds()
        existing_images = set()
        for img_id in all_image_ids:
            img_info  = self.coco.loadImgs(img_id)[0]
            file_name = img_info.get("file_name", f"{img_info['id']:012d}.jpg")
            if os.path.exists(os.path.join(self.image_dir, file_name)):
                existing_images.add(img_id)

        n_missing = len(all_image_ids) - len(existing_images)
        if n_missing > 0:
            print(f"Dataset: {n_missing} image files not found — skipped")

        # ── Collect valid annotations ─────────────────────────────────────────
        all_anns = [
            ann for ann in self.coco.loadAnns(self.coco.getAnnIds(imgIds=all_image_ids))
            if "segmentation" in ann
            and ann.get("iscrowd", 0) == 0
            and ann["image_id"] in existing_images
        ]

        # ── Optional subset sampling ──────────────────────────────────────────
        if subset_fraction is not None and subset_fraction < 1.0:
            rng = np.random.RandomState(seed)
            n   = max(1, int(len(all_anns) * subset_fraction))
            idx = rng.choice(len(all_anns), n, replace=False)
            all_anns = [all_anns[i] for i in idx]
            print(f"Dataset: {subset_fraction*100:.0f}% subset → {len(all_anns):,} annotations")

        # ── Filter by cache availability ──────────────────────────────────────
        if require_cache:
            self.annotations = []
            n_missing_cache  = 0
            for ann in all_anns:
                cache_path = os.path.join(self.cache_dir, f"ann_{ann['id']}.pt")
                if os.path.exists(cache_path):
                    self.annotations.append(ann)
                else:
                    n_missing_cache += 1
            print(f"Dataset: {len(self.annotations):,} annotations with cached teacher logits")
            print(f"Dataset: {n_missing_cache:,} annotations skipped (no cache file)")
            if len(self.annotations) == 0:
                raise RuntimeError(
                    f"No cached teacher logits found in:\n  {cache_dir}\n"
                    "Run sam3_teacher_precompute.py first."
                )
        else:
            self.annotations = all_anns
            print(f"Dataset: {len(self.annotations):,} annotations (baseline mode)")

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):

        ann       = self.annotations[index]
        img_info  = self.coco.loadImgs(ann["image_id"])[0]
        file_name = img_info.get("file_name", f"{img_info['id']:012d}.jpg")
        img_path  = os.path.join(self.image_dir, file_name)

        image = Image.open(img_path).convert("RGB")
        mask  = self.coco.annToMask(ann)

        img_w, img_h = image.size
        x1, y1, x2, y2 = pad_bbox_to_square(ann["bbox"], img_w, img_h, padding=0.1)

        image_crop = image.crop((x1, y1, x2, y2))
        # mask_crop  = Image.fromarray(mask).crop((x1, y1, x2, y2))
        mask_crop  = Image.fromarray((mask * 255).astype(np.uint8)).crop((x1, y1, x2, y2))

        image_arr = preprocess_image(image_crop, self.image_size)
        mask_arr  = preprocess_mask(mask_crop,   self.image_size)

        if self.require_cache:
            cache_path     = os.path.join(self.cache_dir, f"ann_{ann['id']}.pt")
            cached         = torch.load(cache_path, map_location="cpu", weights_only=False)
            teacher_logits = cached["logits"].float().numpy()
            teacher_logits = np.transpose(teacher_logits, (1, 2, 0))  # (H,W,1) NHWC
            teacher_score  = float(cached["score"])
        else:
            teacher_logits = np.zeros((self.image_size, self.image_size, 1), dtype=np.float32)
            teacher_score  = 0.0

        return image_arr, mask_arr, teacher_logits, np.float32(teacher_score)


# =============================================================================
# TFRECORD PARSING
# =============================================================================

def _parse_tfrecord(image_size):
    """Returns a parse function for TFRecord examples."""
    feature_description = {
        'image':          tf.io.FixedLenFeature([], tf.string),
        'mask':           tf.io.FixedLenFeature([], tf.string),
        'teacher_logits': tf.io.FixedLenFeature([], tf.string),
        'teacher_score':  tf.io.FixedLenFeature([], tf.float32),
    }

    def parse_fn(serialized):
        parsed = tf.io.parse_single_example(serialized, feature_description)

        image = tf.io.decode_raw(parsed['image'],          tf.float32)
        mask  = tf.io.decode_raw(parsed['mask'],           tf.float32)
        tl    = tf.io.decode_raw(parsed['teacher_logits'], tf.float32)
        ts    = parsed['teacher_score']

        image = tf.reshape(image, (image_size, image_size, 3))
        mask  = tf.reshape(mask,  (image_size, image_size, 1))
        tl    = tf.reshape(tl,    (image_size, image_size, 1))

        return image, mask, tl, ts

    return parse_fn


def _get_tfrecord_dir(mode, teacher_name, split):
    """Get the TFRecord directory for a given mode/split."""
    if mode == "distill" and teacher_name:
        tag = f"distill_{teacher_name}_{split}"
    else:
        tag = f"baseline_{split}"
    return os.path.join(TFRECORD_DIR, tag)


def _tfrecord_files_exist(tfrecord_dir):
    """Check if TFRecord files exist in the given directory."""
    if not os.path.exists(tfrecord_dir):
        return False
    files = [f for f in os.listdir(tfrecord_dir) if f.endswith(".tfrecord")]
    return len(files) > 0


# =============================================================================
# TF DATA PIPELINE
# =============================================================================

def build_tf_dataset(
    dataset,
    batch_size,
    shuffle            = True,
    prefetch           = tf.data.AUTOTUNE,
    num_parallel_reads = tf.data.AUTOTUNE,
    num_parallel_calls = tf.data.AUTOTUNE,
    mode               = "baseline",
    teacher_name       = None,
    split              = "train",
):

    image_size   = dataset.image_size
    tfrecord_dir = _get_tfrecord_dir(mode, teacher_name, split)

    # ── TFRecord mode (fast) ──────────────────────────────────────────────────
    if _tfrecord_files_exist(tfrecord_dir):
        print(f"  Using TFRecord files from {tfrecord_dir}/")

        shard_files = sorted([
            os.path.join(tfrecord_dir, f)
            for f in os.listdir(tfrecord_dir)
            if f.endswith(".tfrecord")
        ])
        print(f"  Found {len(shard_files)} shards")

        tf_ds = tf.data.TFRecordDataset(
            shard_files,
            compression_type   = "GZIP",
            num_parallel_reads = num_parallel_reads,
        )

        if shuffle:
            tf_ds = tf_ds.shuffle(
                buffer_size              = min(10000, len(dataset)),
                seed                     = 42,
                reshuffle_each_iteration = True,
            )

        tf_ds = tf_ds.map(
            _parse_tfrecord(image_size),
            num_parallel_calls = num_parallel_calls,
        )
        tf_ds = tf_ds.batch(batch_size, drop_remainder=True)
        tf_ds = tf_ds.prefetch(prefetch)
        return tf_ds

    # ── Generator fallback (slow) ─────────────────────────────────────────────
    print(f"  WARNING: TFRecord files not found at {tfrecord_dir}/")
    print(f"  Falling back to slow Python generator.")
    print(f"  Run: python create_tfrecords.py --split {split} --mode {mode}"
          + (f" --teacher {teacher_name}" if teacher_name else ""))
    print(f"  to speed up training significantly.\n")

    def generator():
        for i in range(len(dataset)):
            yield dataset[i]

    tf_ds = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(image_size, image_size, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(image_size, image_size, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(image_size, image_size, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(),                          dtype=tf.float32),
        )
    )

    if shuffle:
        tf_ds = tf_ds.shuffle(buffer_size=2000, seed=42, reshuffle_each_iteration=True)

    tf_ds = tf_ds.batch(batch_size, drop_remainder=True)
    tf_ds = tf_ds.prefetch(prefetch)
    return tf_ds