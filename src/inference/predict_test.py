from pathlib import Path
import argparse
from ultralytics import YOLO

PROJECT = Path("/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice")
MODEL = PROJECT/"checkpoints/yolo11n_seg_acod12k/weights/best.pt"
IMAGES = Path("/content/ACOD12K/Test/Imgs")
OUT = PROJECT/"outputs/test_predictions"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if not MODEL.exists(): raise FileNotFoundError(MODEL)
    if not IMAGES.exists(): raise FileNotFoundError(IMAGES)
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    images = sorted(p for p in IMAGES.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"})
    for i, image in enumerate(images, 1):
        destination = OUT/image.name
        if destination.exists() and not args.overwrite:
            continue
        result = model.predict(source=str(image), imgsz=args.imgsz, conf=args.conf,
                               save=True, save_txt=True, save_conf=True,
                               project=str(PROJECT/"outputs"), name="test_predictions",
                               exist_ok=True, verbose=False)
        if i % 100 == 0: print(f"Processed {i}/{len(images)}")
    print("Prediction output:", OUT)
    print("Label output:", OUT/"labels")
if __name__ == "__main__": main()
