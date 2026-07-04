

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from pycocotools.coco import COCO
from utils import pad_bbox_to_square


class PicoSAMDataset(Dataset):

    def __init__(
        self,
        image_root,
        annotation_file,
        image_size,
        cache_dir,
        require_cache  = True,
        subset_fraction = None,
        seed           = 42,
    ):
        self.coco         = COCO(annotation_file)
        self.image_dir    = image_root
        self.image_size   = image_size
        self.cache_dir    = cache_dir
        self.require_cache = require_cache

        # ── Check which images are actually on disk ───────────────────────────
        all_image_ids  = self.coco.getImgIds()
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

        # ── Optional subset sampling (before cache filtering) ─────────────────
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
                # Cache filename matches what sam3_teacher_precompute.py writes:
                #   f"ann_{ann['id']}.pt"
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

        # ── ImageNet normalisation ────────────────────────────────────────────
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        ann      = self.annotations[index]
        img_info = self.coco.loadImgs(ann["image_id"])[0]
        file_name = img_info.get("file_name", f"{img_info['id']:012d}.jpg")
        img_path  = os.path.join(self.image_dir, file_name)

        # ── FIX 1: .convert() must be called on the PIL image, not the path ──
        image = Image.open(img_path).convert("RGB")
        mask  = self.coco.annToMask(ann)           # numpy array, 0/1

        img_w, img_h = image.size
        bbox = ann["bbox"]   # COCO format: [x, y, w, h]

        # ── Centered square crop (paper Section IV.A) ─────────────────────────
        x1, y1, x2, y2 = pad_bbox_to_square(bbox, img_w, img_h, padding=0.1)

        image_crop = image.crop((x1, y1, x2, y2))
        mask_crop  = Image.fromarray(mask).crop((x1, y1, x2, y2))

        # Resize: bilinear for image, nearest-neighbour for mask (preserves binary)
        image_rs = image_crop.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask_rs  = mask_crop.resize((self.image_size, self.image_size), Image.NEAREST)
        mask_np  = np.array(mask_rs, dtype=np.float32)

        image_tensor = self.transform(image_rs)                                    # (3, 96, 96)
        mask_tensor  = torch.tensor(mask_np, dtype=torch.float32).unsqueeze(0)    # (1, 96, 96)

        # ── Teacher logits ────────────────────────────────────────────────────
        if self.require_cache:
            cache_path = os.path.join(self.cache_dir, f"ann_{ann['id']}.pt")
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)

            # ── FIX 2: the precompute script saves under key "logits",
            #           NOT "teacher_logits" ──────────────────────────────────
            teacher_logits = cached["logits"].to(torch.float32)    # (1, 96, 96)
            teacher_score  = float(cached["score"])

            assert teacher_logits.shape[-2:] == (self.image_size, self.image_size), (
                f"Teacher logits wrong shape: {teacher_logits.shape}, "
                f"expected (..., {self.image_size}, {self.image_size})"
            )
        else:
            teacher_logits = torch.zeros(1, self.image_size, self.image_size)
            teacher_score  = 0.0

        return image_tensor, mask_tensor, teacher_logits, teacher_score


# =============================================================================
# COLLATE
# =============================================================================

def custom_collate(batch):
    """Stack individual samples into tensors for DataLoader."""
    images, masks, teacher_logits, teacher_scores = zip(*batch)
    return (
        torch.stack(images),
        torch.stack(masks),
        torch.stack(teacher_logits),
        torch.tensor(teacher_scores, dtype=torch.float32),
    )