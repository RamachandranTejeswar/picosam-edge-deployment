import os
import torch

# ── Dataset and Cache Directories ──────────────────────────────────────────────
# EDIT ME: point these at your own machine's paths before running anything.

RAW_COCO_ROOT = "/path/to/full/coco2017"  # full COCO2017 download (train2017/, annotations/)

COCO_ROOT = "/path/to/PicoSAM3/coco2017_subset_50"  # output of data_prep/create_coco_subset.ipynb

CACHE_DIR_SAM2 = os.path.join(COCO_ROOT, "teacher_data", "teacher_sam2_logits")
CACHE_DIR_SAM3 = os.path.join(COCO_ROOT, "teacher_data", "teacher_sam3_logits")

CHECKPOINT_DIR = "/path/to/PicoSAM3/checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ── Training hyper-parameters (paper defaults) ─────────────────────────────────
IMAGE_SIZE       = 96
BATCH_SIZE       = 32       # paper uses 64; reduce to 32 if OOM
NUM_WORKERS      = 4
LR               = 3e-4
WARMUP_STEPS     = 1000
NUM_EPOCHS       = 1        # paper trains for 1 epoch on full COCO
SUBSET_FRACTION  = 1        # 1.0 = full dataset; 0.1 = 10% for quick tests
SAVE_EVERY_STEPS = 1000

# ── Loss hyper-parameters (paper defaults) ─────────────────────────────────────
TAU         = 5.0   # distillation temperature (paper eq. 6)
RHO         = 0.4   # minimum area ratio (paper eq. 8)
AREA_WEIGHT = 0.4    # coefficient for L_area (paper eq. 9)

# ── Device ──────────────────────────────────────────────────────────────────────
DEVICE = (
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)
