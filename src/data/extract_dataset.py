from pathlib import Path
import argparse, shutil, zipfile

PROJECT = Path("/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice")
ZIP_PATH = PROJECT / "dataset/ACOD12K_raw/ACOD-12K.zip"
OUTPUT = Path("/content/ACOD12K")
STAGING = Path("/content/ACOD12K_extracting")
MARKER = OUTPUT / ".extraction_complete"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=ZIP_PATH)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.zip.exists():
        raise FileNotFoundError(f"Dataset archive not found: {args.zip}")
    if MARKER.exists() and not args.force:
        print("Extraction already completed:", OUTPUT)
        return
    if args.force:
        shutil.rmtree(OUTPUT, ignore_errors=True)
        shutil.rmtree(STAGING, ignore_errors=True)
    elif OUTPUT.exists():
        raise RuntimeError(f"{OUTPUT} exists without completion marker. Inspect it or use --force.")
    with zipfile.ZipFile(args.zip) as zf:
        required = sum(x.file_size for x in zf.infolist())
        free = shutil.disk_usage("/content").free
        print(f"Archive expands to {required/1024**3:.2f} GB; free space {free/1024**3:.2f} GB")
        if free < required * 1.10:
            raise RuntimeError("Not enough free Colab disk space for safe extraction.")
        base = STAGING.resolve()
        for item in zf.infolist():
            dest = (STAGING / item.filename).resolve()
            if not dest.is_relative_to(base):
                raise RuntimeError(f"Unsafe archive path: {item.filename}")
        STAGING.mkdir(parents=True, exist_ok=True)
        zf.extractall(STAGING)
    extracted = STAGING / "ACOD-12K"
    if not extracted.exists():
        raise RuntimeError("Expected top-level folder ACOD-12K was not found in the ZIP.")
    extracted.rename(OUTPUT)
    shutil.rmtree(STAGING, ignore_errors=True)
    MARKER.touch()
    for split in ["Train", "Test"]:
        for sub in ["Imgs", "GT"]:
            p = OUTPUT / split / sub
            if not p.exists():
                raise FileNotFoundError(f"Expected dataset folder missing: {p}")
    print("Extraction complete:", OUTPUT)
if __name__ == "__main__":
    main()
