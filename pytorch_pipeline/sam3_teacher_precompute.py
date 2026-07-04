# SAM3 Precompute Script

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from PIL import Image
from pycocotools.coco import COCO
import wandb

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from utils import pad_bbox_to_square

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import COCO_ROOT, CACHE_DIR_SAM3, IMAGE_SIZE

IMG_ROOT = os.path.join(COCO_ROOT, "train2017")
ANN_FILE = os.path.join(COCO_ROOT, "annotations/instances_train2017.json")

CACHE_DIR = CACHE_DIR_SAM3
os.makedirs(CACHE_DIR, exist_ok=True)

MIN_ROI_SIZE = 4
VIS_INTERVAL = 10000  # Log visualization every N processed annotations


def cache_path_for_ann(ann_id: int):
    return os.path.join(CACHE_DIR, f"ann_{ann_id}.pt")

def visualize_wandb(image, roi, teacher_mask, ann_id, score):
    rx1, ry1, rx2, ry2 = roi
    roi_h, roi_w = ry2 - ry1, rx2 - rx1

    # Resize teacher mask to ROI size
    # Teacher_mask is in the original image size (96 x 96), we need
    # to resize it to match the ROI dimensions for visualization.
    teacher_mask_t = torch.tensor(teacher_mask).unsqueeze(0).unsqueeze(0)
    teacher_mask_resized = F.interpolate(
        teacher_mask_t,
        size=(roi_h, roi_w),
        mode="bilinear",
        align_corners=False
    ).squeeze().numpy()

    # Create a copy of the image for visualization
    overlay = image.copy().astype(np.float32)

    # Apply green mask overlay (only where mask > 0.5)
    mask_binary = teacher_mask_resized > 0.5
    overlay[ry1:ry2, rx1:rx2, 1] = np.where(
        mask_binary,
        np.clip(overlay[ry1:ry2, rx1:rx2, 1] + 100, 0, 255),
        overlay[ry1:ry2, rx1:rx2, 1]
    )

    # Draw ROI boundary in red
    overlay[ry1:ry1+2, rx1:rx2, 0] = 255  # top
    overlay[ry2-2:ry2, rx1:rx2, 0] = 255  # bottom
    overlay[ry1:ry2, rx1:rx1+2, 0] = 255  # left
    overlay[ry1:ry2, rx2-2:rx2, 0] = 255  # right

    overlay = overlay.astype(np.uint8)

    wandb.log({
        "teacher_visualization": wandb.Image(
            overlay,
            caption=f"ann_id={ann_id}, score={score:.3f}"
        ),
        "mask_only": wandb.Image(
            (teacher_mask * 255).astype(np.uint8),
            caption=f"mask ann_id={ann_id}"
        )
    })

# The bbox coordinates around RoI are in the original image space (0-96)
# We need to convert them to normalized format (0-1) for the model input.
def bbox_to_cxcywh_normalized(bbox, img_w, img_h):
    """Convert COCO bbox [x, y, w, h] to normalized [cx, cy, w, h] format."""
    x, y, w, h = bbox
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    return [cx, cy, nw, nh]

def main():

    # Create new experiment tracking session

    wandb.init(
        project="PicoSAM3-teacher-cache",
        name="sam3_binary_mask_teacher",
        config={
            "image_size": IMAGE_SIZE,
            "teacher": "sam3",
            "mask_type": "binary_image_space",
        }
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build SAM3 model
    model = build_sam3_image_model(
        device="cuda",
        eval_mode=True,
        load_from_HF=True,
        enable_segmentation=True,
    )


    # Create processor for inference
    # This wrapper takes SAM3 model, handles prompting and post-processing to get the final mask output.
    # This final mask will contain all soft probabilities for each pixel
    # (Whether it belongs to the object or not), (Not just in binary - soft probabilities).

    processor = Sam3Processor(
        model=model,
        device=device,
        # confidence_threshold is set to 0.0 to get all predictions, including low-confidence ones.
        # It tells the model how confident it should be over its prediction before caching it.
        confidence_threshold=0.0,
    )

    # Load COCO annotations (instances_train2017.json) using pycocotools
    coco = COCO (ANN_FILE)

    # For an object if (valid segmentaion && not crowded), we will consider it for teacher precomputation.
    # Include its annotation dict in the list of annotations to process.
    # anns will contain all the annotations that we want to process and cache teacher outputs for.
    anns = [
        ann for ann in coco.loadAnns(coco.getAnnIds())
        if "segmentation" in ann and ann.get("iscrowd", 0) == 0
    ]

    # anns_by_img is a dictionary grouping annotations by their image_id
    # So that we can easily access all annotations for a given image when we process it.
    anns_by_img = {}
    for ann in anns:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    ann_counter = 0
    processed_counter = 0
    skipped_cached = 0
    skipped_small = 0
    skipped_empty = 0

    print(f"Total annotations to process: {len(anns)}")
    print(f"Total images: {len(anns_by_img)}")

    wandb.log({
        "total_annotations": len(anns),
        "total_images": len(anns_by_img),
        "status": "started"
    })

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):

        # Iterate through all images and their corresponding annotations to compute and cache teacher outputs.

        for image_id, ann_list in tqdm(
            anns_by_img.items(),
            desc="Caching teacher masks"
        ):
            # Filter out already cached annotations
            anns_to_process = []
            for ann in ann_list:
                out_path = cache_path_for_ann(ann["id"])
                if os.path.exists(out_path):
                    skipped_cached += 1
                    if skipped_cached % 1000 == 0:
                        print(f"Skipped {skipped_cached} cached annotations so far...")
                        wandb.log({"skipped_cached": skipped_cached})

                # If not cached already, append to list of annotations to process for this image.
                else:
                    anns_to_process.append(ann)

            if not anns_to_process:
                continue

            # Must run once per image_id in the outer loop to load the image and set it in the processor,

            # Load the image from COCO dataset using pycocotools
            img_info = coco.loadImgs(image_id)[0]
            img_path = os.path.join(
                IMG_ROOT,
                img_info.get("file_name", f"{image_id:012d}.jpg")
            )

            # Open the image, convert it to RGB format, and convert to numpy array for processing.
            image = Image.open(img_path).convert("RGB")
            img_np = np.array(image)
            img_h, img_w = img_np.shape[:2]

            # Passes the image through the SAM3 processor to set it as the current image for prompting and mask generation.
            state = processor.set_image(image)

            for ann in anns_to_process:
                # Convert bbox to normalized cxcywh format compatible with SAM3 processor
                box_normalized = bbox_to_cxcywh_normalized(ann["bbox"], img_w, img_h)

                # Reset all existing prompts (Existing bounding boxes on the image)
                processor.reset_all_prompts(state)
                state = processor.add_geometric_prompt(
                    box = box_normalized,
                    label = True,   # positive prompt since this box definitely contains the object
                    state = state   # Contains the current image to be processed
                    )

                # Each annotation has a state variable associated with it
                # If state[masks] is empty, it means the model was not able to generate any segmentation mask for that annotation
                if "masks" not in state or len(state["masks"]) == 0:
                    skipped_empty += 1
                    continue

                # SAM3 genertes multiple segmentation masks for a single annotation, each with a confidence score in state["scores"].
                # Get the mask with highest score and use it as the teacher mask for this annotation.
                out_scores = state["scores"].float().cpu().numpy()
                best_idx = out_scores.argmax()

                # teacher_prob_full stores the best mask with the soft probabilities for each pixel (not just binary) for the current annotation.
                teacher_prob_full = state["masks_logits"][best_idx, 0].float().cpu().numpy()
                teacher_score = float(out_scores[best_idx])

                # The current segmentation masks rests on the entire image.
                # We need to crop it out to the bbox RoI region for this annotation.

                # Compute RoI
                rx1, ry1, rx2, ry2 = pad_bbox_to_square(
                    ann["bbox"], img_w, img_h, padding=0.1
                )

                if (rx2 - rx1) < MIN_ROI_SIZE or (ry2 - ry1) < MIN_ROI_SIZE:
                    skipped_small += 1
                    continue

                roi_mask = teacher_prob_full[ry1:ry2, rx1:rx2]

                if roi_mask.size == 0 or roi_mask.shape[0] == 0 or roi_mask.shape[1] == 0:
                    skipped_empty += 1
                    continue

                # Resize ROI mask to target size
                # Enlarge the cropped out ROI to the target input size (96 x 96) for the student model, using bilinear interpolation.
                # roi_mask_t = torch.tensor(roi_mask).unsqueeze(0).unsqueeze(0)
                roi_mask_t = torch.tensor(roi_mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                roi_mask_t = F.interpolate(
                    roi_mask_t,
                    size=(IMAGE_SIZE, IMAGE_SIZE),
                    mode="bilinear",
                    align_corners=False
                ).squeeze(0)

                # Convert the probability values in the RoI mask back to logits
                eps = 1e-7
                roi_mask_clamped = torch.clamp(roi_mask_t, eps, 1 - eps)
                roi_logits = torch.log(roi_mask_clamped / (1 - roi_mask_clamped))

                out_path = cache_path_for_ann(ann["id"])
                payload = {
                    "logits": roi_logits.to(torch.float16).cpu(),
                    "score": teacher_score,
                    "bbox": ann["bbox"],
                    "roi": (rx1, ry1, rx2, ry2),
                    "image_id": int(image_id),
                }

                torch.save(payload, out_path)   # Saves the teacher output for this annotation to disk as a .pt file

                processed_counter += 1      # Counts successfully processed annotations
                ann_counter += 1            # Counts total annotations processed (including skipped ones)

                # Visualization - log first 10, then every VIS_INTERVAL
                # Occassionally ocnverts the saved logits back to probabilities using sigmoid
                # Visualizes teacher mask overlayed on original image using wandb, along with the RoI box and annotation ID for reference.
                should_visualize = (
                    processed_counter <= 10 or
                    processed_counter % VIS_INTERVAL == 0
                )
                if should_visualize:
                    print(f"Creating visualization #{processed_counter} (ann_id={ann['id']}, score={teacher_score:.3f})")
                    roi_mask_vis = torch.sigmoid(roi_logits.squeeze()).cpu().numpy()
                    visualize_wandb(
                        image=img_np,
                        roi=(rx1, ry1, rx2, ry2),
                        teacher_mask=roi_mask_vis,
                        ann_id=ann["id"],
                        score=teacher_score
                    )

            # Logging per image
            total_checked = ann_counter + skipped_cached + skipped_small + skipped_empty
            if total_checked % 500 == 0:
                wandb.log({
                    "processed": processed_counter,
                    "skipped_cached": skipped_cached,
                    "skipped_small": skipped_small,
                    "skipped_empty": skipped_empty,
                    "total_checked": total_checked,
                    "progress_pct": (total_checked / len(anns)) * 100,
                })
                print(f"Progress: {processed_counter} processed, {total_checked}/{len(anns)} checked ({total_checked/len(anns)*100:.1f}%)")

    wandb.log({
        "final_processed": processed_counter,
        "final_skipped_cached": skipped_cached,
        "final_skipped_small": skipped_small,
        "final_skipped_empty": skipped_empty,
        "final_total": processed_counter + skipped_cached + skipped_small + skipped_empty,
    })

    print(f"\n=== Teacher Precompute Summary ===")
    print(f"Processed: {processed_counter}")
    print(f"Skipped (cached): {skipped_cached}")
    print(f"Skipped (too small): {skipped_small}")
    print(f"Skipped (empty ROI): {skipped_empty}")
    print(f"Total: {processed_counter + skipped_cached + skipped_small + skipped_empty}")

    wandb.finish()


if __name__ == "__main__":
    main()
