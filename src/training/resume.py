from pathlib import Path
import argparse
import torch
from ultralytics import YOLO

PROJECT = Path("/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice/checkpoints")
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=PROJECT/"yolo11n_seg_acod12k/weights/last.pt")
    args = ap.parse_args()
    if not args.checkpoint.exists(): raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not torch.cuda.is_available(): raise RuntimeError("GPU unavailable; enable GPU runtime.")
    model = YOLO(str(args.checkpoint))
    model.train(resume=True)
if __name__ == "__main__": main()
