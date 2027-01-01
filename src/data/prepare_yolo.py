from pathlib import Path
import argparse, random, shutil
import cv2, yaml
import numpy as np
from PIL import Image

SOURCE = Path("/content/ACOD12K")
OUTPUT = Path("/content/ACOD12K_YOLO")
SEED, VAL_RATIO, MIN_AREA = 42, 0.10, 20
CLASS_NAME = "concealed_object"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def mask_for(image_path, mask_dir):
    for ext in EXTS:
        candidate = mask_dir / (image_path.stem + ext)
        if candidate.exists():
            return candidate
    return None

def convert_mask(mask_path, label_path):
    mask = np.asarray(Image.open(mask_path).convert("L"))
    h, w = mask.shape
    binary = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_AREA:
            continue
        polygon = cv2.approxPolyDP(contour, 0.002 * cv2.arcLength(contour, True), True)
        points = polygon.reshape(-1, 2)
        if len(points) < 3:
            continue
        coords = [v for x, y in points for v in (x / w, y / h)]
        rows.append("0 " + " ".join(f"{v:.6f}" for v in coords))
    label_path.write_text("\n".join(rows), encoding="utf-8")
    return len(rows)

def process_pairs(pairs, split):
    image_out, label_out = OUTPUT/"images"/split, OUTPUT/"labels"/split
    image_out.mkdir(parents=True, exist_ok=True); label_out.mkdir(parents=True, exist_ok=True)
    regions = 0
    for idx, (img, mask) in enumerate(pairs, 1):
        shutil.copy2(img, image_out/img.name)
        regions += convert_mask(mask, label_out/(img.stem + ".txt"))
        if idx % 500 == 0: print(f"{split}: processed {idx}/{len(pairs)}")
    print(f"{split}: {len(pairs)} images; {regions} polygon regions")

def collect(split):
    img_dir, mask_dir = SOURCE/split/"Imgs", SOURCE/split/"GT"
    if not img_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError(f"Expected {img_dir} and {mask_dir}")
    pairs = []
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in EXTS):
        mask = mask_for(img, mask_dir)
        if mask: pairs.append((img, mask))
    if not pairs: raise RuntimeError(f"No image/mask pairs found for {split}")
    missing = sum(1 for p in img_dir.iterdir() if p.suffix.lower() in EXTS) - len(pairs)
    if missing: print(f"WARNING: {missing} {split} images have no matching mask.")
    return pairs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Rebuild and replace existing YOLO dataset.")
    args = ap.parse_args()
    if not (SOURCE/"Train").exists(): raise FileNotFoundError("Run extract_dataset.py first.")
    if OUTPUT.exists() and not args.force:
        raise FileExistsError(f"{OUTPUT} already exists. Use --force only if you intend to rebuild it.")
    if OUTPUT.exists(): shutil.rmtree(OUTPUT)
    train_all = collect("Train")
    random.Random(SEED).shuffle(train_all)
    cut = int(len(train_all) * (1 - VAL_RATIO))
    train_pairs, val_pairs = train_all[:cut], train_all[cut:]
    test_pairs = collect("Test")
    process_pairs(train_pairs, "train")
    process_pairs(val_pairs, "val")
    process_pairs(test_pairs, "test")
    data = {"path": str(OUTPUT), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": {0: CLASS_NAME}}
    with open(OUTPUT/"data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print("Dataset YAML:", OUTPUT/"data.yaml")
    print(f"Split counts: train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}")
    print("NOTE: components extracted from binary masks are candidate regions, not verified object identities.")
if __name__ == "__main__": main()
