from pathlib import Path
import importlib.util
import shutil
import sys

PROJECT_ROOT = Path("/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice")
ARCHIVE = PROJECT_ROOT / "dataset/ACOD12K_raw/ACOD-12K.zip"

def main():
    print("YOLO11n-Seg / ACOD-12K environment check")
    print("Python:", sys.version.split()[0])
    if not PROJECT_ROOT.exists():
        raise FileNotFoundError(f"Project folder not found: {PROJECT_ROOT}")
    for name in ["dataset/ACOD12K_raw", "src/data", "src/training",
                 "src/evaluation", "src/inference", "checkpoints",
                 "outputs", "reports/training", "reports/evaluation"]:
        (PROJECT_ROOT / name).mkdir(parents=True, exist_ok=True)
    print("Project folder:", PROJECT_ROOT)
    print("Dataset ZIP:", "FOUND" if ARCHIVE.exists() else f"NOT FOUND ({ARCHIVE})")
    for package in ["numpy", "PIL", "yaml", "cv2", "ultralytics", "torch"]:
        module = {"PIL": "PIL", "yaml": "yaml", "cv2": "cv2"}.get(package, package)
        print(f"{package}: {'available' if importlib.util.find_spec(module) else 'MISSING'}")
    _, _, free = shutil.disk_usage("/content")
    print(f"Colab free space: {free / 1024**3:.1f} GB")
    print("If packages are missing, run: %pip install -r requirements.txt")
    if not ARCHIVE.exists():
        print("Place ACOD-12K.zip at the Dataset ZIP path shown above.")
if __name__ == "__main__":
    main()
