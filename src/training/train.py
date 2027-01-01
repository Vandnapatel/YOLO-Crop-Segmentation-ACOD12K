from pathlib import Path
import argparse, time
import torch
from ultralytics import YOLO

DATA = Path("/content/ACOD12K_YOLO/data.yaml")
PROJECT = Path("/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice/checkpoints")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--name", default="yolo11n_seg_acod12k")
    args = ap.parse_args()
    if not DATA.exists(): raise FileNotFoundError(f"{DATA} missing. Run prepare_yolo.py first.")
    if not torch.cuda.is_available(): raise RuntimeError("GPU unavailable. In Colab select Runtime > Change runtime type > T4 GPU.")
    print("GPU:", torch.cuda.get_device_name(0))
    model = YOLO("yolo11n-seg.pt")
    start = time.time()
    model.train(data=str(DATA), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=0, workers=2, project=str(PROJECT), name=args.name,
                exist_ok=False, save=True, save_period=1, val=True, plots=True)
    print(f"Training duration: {(time.time()-start)/60:.1f} minutes")
if __name__ == "__main__": main()
