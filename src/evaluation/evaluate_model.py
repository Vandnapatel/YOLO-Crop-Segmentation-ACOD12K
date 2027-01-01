
from pathlib import Path
import csv
import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT = Path("/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice")
MODEL_PATH = PROJECT / "checkpoints/yolo11n_seg_acod12k/weights/best.pt"
IMAGE_DIR = Path("/content/ACOD12K/Test/Imgs")
REPORT_DIR = PROJECT / "reports/evaluation"

# Find the original ground-truth mask directory.
DATASET_ROOT = Path("/content/ACOD12K")
mask_candidates = [
    p for p in DATASET_ROOT.rglob("*")
    if p.is_dir() and any(
        word in p.name.lower() for word in ["gt", "mask", "ground"]
    )
]

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Test image folder not found: {IMAGE_DIR}")

if not mask_candidates:
    raise FileNotFoundError(
        "Could not automatically locate the test ground-truth mask folder. "
        "Check the ACOD12K/Test directory and set MASK_DIR manually."
    )

# Prefer a mask folder under Test.
test_mask_candidates = [
    p for p in mask_candidates
    if "test" in str(p).lower()
]
MASK_DIR = test_mask_candidates[0] if test_mask_candidates else mask_candidates[0]

REPORT_DIR.mkdir(parents=True, exist_ok=True)

image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
images = sorted(
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in image_extensions
)

if not images:
    raise RuntimeError(f"No test images found in {IMAGE_DIR}")

model = YOLO(str(MODEL_PATH))

def find_mask(image_path):
    # Match by filename stem, allowing common image extensions.
    matches = list(MASK_DIR.glob(image_path.stem + ".*"))
    return matches[0] if matches else None

def calculate_scores(prediction, ground_truth):
    pred = prediction.astype(bool)
    gt = ground_truth.astype(bool)

    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    dice_denominator = pred.sum() + gt.sum()

    iou = intersection / union if union else 1.0
    dice = (
        2 * intersection / dice_denominator
        if dice_denominator else 1.0
    )

    tp = intersection
    fp = np.logical_and(pred, np.logical_not(gt)).sum()
    fn = np.logical_and(np.logical_not(pred), gt).sum()

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    return iou, dice, precision, recall

rows = []
missing_masks = []

for index, image_path in enumerate(images, start=1):
    mask_path = find_mask(image_path)

    if mask_path is None:
        missing_masks.append(image_path.name)
        continue

    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        missing_masks.append(image_path.name)
        continue

    gt = gt > 127

    result = model.predict(
        source=str(image_path),
        conf=0.25,
        retina_masks=True,
        verbose=False
    )[0]

    # Combine all predicted instance masks into one foreground mask.
    if result.masks is not None:
        pred = result.masks.data.cpu().numpy()
        pred = np.any(pred > 0.5, axis=0)
    else:
        pred = np.zeros(gt.shape, dtype=bool)

    # Align prediction dimensions with original ground truth.
    if pred.shape != gt.shape:
        pred = cv2.resize(
            pred.astype(np.uint8),
            (gt.shape[1], gt.shape[0]),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    iou, dice, precision, recall = calculate_scores(pred, gt)

    rows.append({
        "image": image_path.name,
        "IoU": iou,
        "Dice": dice,
        "Pixel_Precision": precision,
        "Pixel_Recall": recall
    })

    if index % 50 == 0:
        print(f"Processed {index}/{len(images)} images")

    del result
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if not rows:
    raise RuntimeError(
        "No image-mask pairs were evaluated. Check the mask folder and filenames."
    )

csv_path = REPORT_DIR / "test_pixel_metrics.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

summary_path = REPORT_DIR / "test_evaluation_summary.txt"

mean_iou = np.mean([r["IoU"] for r in rows])
mean_dice = np.mean([r["Dice"] for r in rows])
mean_precision = np.mean([r["Pixel_Precision"] for r in rows])
mean_recall = np.mean([r["Pixel_Recall"] for r in rows])

with open(summary_path, "w") as file:
    file.write("YOLO11n-seg ACOD-12K Test Evaluation\n")
    file.write("===================================\n")
    file.write(f"Images evaluated: {len(rows)}\n")
    file.write(f"Images without matching masks: {len(missing_masks)}\n")
    file.write(f"Mean pixel IoU: {mean_iou:.4f}\n")
    file.write(f"Mean Dice: {mean_dice:.4f}\n")
    file.write(f"Mean pixel precision: {mean_precision:.4f}\n")
    file.write(f"Mean pixel recall: {mean_recall:.4f}\n")
    file.write("\nNote: These are pixel-level binary segmentation metrics.\n")
    file.write("They are not Ultralytics instance-segmentation mAP metrics.\n")
    file.write("Predicted instance masks are combined into one foreground mask.\n")

    if missing_masks:
        file.write("\nImages without matching masks:\n")
        for name in missing_masks:
            file.write(name + "\n")

print("\nEvaluation completed!")
print(f"Images evaluated: {len(rows)}")
print(f"Mean IoU: {mean_iou:.4f}")
print(f"Mean Dice: {mean_dice:.4f}")
print(f"Pixel precision: {mean_precision:.4f}")
print(f"Pixel recall: {mean_recall:.4f}")
print(f"CSV: {csv_path}")
print(f"Summary: {summary_path}")
print(f"Ground-truth folder used: {MASK_DIR}")
