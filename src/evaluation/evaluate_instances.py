from pathlib import Path
import argparse
from ultralytics import YOLO

PROJECT = Path("/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice")
MODEL = PROJECT/"checkpoints/yolo11n_seg_acod12k/weights/best.pt"
DATA = Path("/content/ACOD12K_YOLO/data.yaml")
REPORTS = PROJECT/"reports/evaluation"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    if not MODEL.exists(): raise FileNotFoundError(MODEL)
    if not DATA.exists(): raise FileNotFoundError(DATA)
    REPORTS.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL))
    metrics = model.val(data=str(DATA), split="test", imgsz=args.imgsz, batch=args.batch,
                        conf=0.001, iou=0.6, device=0, plots=True,
                        project=str(REPORTS), name="yolo_test_instance_metrics", exist_ok=True)
    box, seg = metrics.box, metrics.seg
    summary = REPORTS/"instance_metrics_summary.txt"
    summary.write_text(
        "YOLO11n-seg test instance-style evaluation\n"
        f"Box: P={box.mp:.6f}, R={box.mr:.6f}, mAP50={box.map50:.6f}, mAP50-95={box.map:.6f}\n"
        f"Mask: P={seg.mp:.6f}, R={seg.mr:.6f}, mAP50={seg.map50:.6f}, mAP50-95={seg.map:.6f}\n"
        "\nCaution: ACOD-12K provides binary masks. Polygon components are derived from these masks;\n"
        "these scores are component-based instance-style metrics, not verified independent instance identity metrics.\n",
        encoding="utf-8")
    print(summary.read_text())
if __name__ == "__main__": main()
