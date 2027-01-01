
from pathlib import Path
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches

PROJECT = Path(
    "/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice"
)

RUN_DIR = PROJECT / "checkpoints/yolo11n_seg_acod12k"
REPORT_DIR = PROJECT / "reports/training"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = RUN_DIR / "results.csv"
ARGS_PATH = RUN_DIR / "args.yaml"

if not CSV_PATH.exists():
    raise FileNotFoundError(f"Missing: {CSV_PATH}")

df = pd.read_csv(CSV_PATH)

with open(ARGS_PATH, "r") as file:
    config = yaml.safe_load(file)

final = df.iloc[-1]
first = df.iloc[0]

# 1. Training loss graph
loss_columns = {
    "train/box_loss": "Box loss",
    "train/seg_loss": "Segmentation loss",
    "train/cls_loss": "Classification loss",
    "train/dfl_loss": "DFL loss"
}

plt.figure(figsize=(10, 5))

for column, label in loss_columns.items():
    plt.plot(df["epoch"], df[column], marker="o", label=label)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("YOLO11n-seg Training Loss")
plt.grid(True)
plt.legend()
plt.tight_layout()

loss_path = REPORT_DIR / "training_losses.png"
plt.savefig(loss_path, dpi=160)
plt.close()

# 2. Mask validation graph
mask_columns = {
    "metrics/precision(M)": "Mask Precision",
    "metrics/recall(M)": "Mask Recall",
    "metrics/mAP50(M)": "Mask mAP50",
    "metrics/mAP50-95(M)": "Mask mAP50-95"
}

plt.figure(figsize=(10, 5))

for column, label in mask_columns.items():
    plt.plot(df["epoch"], df[column], marker="o", label=label)

plt.xlabel("Epoch")
plt.ylabel("Metric")
plt.title("Validation Mask Metrics")
plt.ylim(0, 1)
plt.grid(True)
plt.legend()
plt.tight_layout()

metric_path = REPORT_DIR / "validation_mask_metrics.png"
plt.savefig(metric_path, dpi=160)
plt.close()

# 3. Generate Word report
doc = Document()

doc.add_heading("YOLO11n-seg Training Report", 0)

doc.add_paragraph(
    "Dataset: ACOD-12K\n"
    "Task: Concealed Object Segmentation\n"
    "Class: concealed_object"
)

doc.add_heading("Training Configuration", level=1)

settings = [
    ("Model", config.get("model")),
    ("Configured epochs", config.get("epochs")),
    ("Completed epochs", len(df)),
    ("Batch size", config.get("batch")),
    ("Image size", config.get("imgsz")),
    ("Checkpoint interval", config.get("save_period")),
    ("Validation", config.get("val"))
]

table = doc.add_table(rows=1, cols=2)
table.style = "Light Grid Accent 1"
table.rows[0].cells[0].text = "Setting"
table.rows[0].cells[1].text = "Value"

for key, value in settings:
    cells = table.add_row().cells
    cells[0].text = str(key)
    cells[1].text = str(value)

doc.add_heading("Final Validation Metrics", level=1)

metrics = [
    ("Box Precision", "metrics/precision(B)"),
    ("Box Recall", "metrics/recall(B)"),
    ("Box mAP50", "metrics/mAP50(B)"),
    ("Box mAP50-95", "metrics/mAP50-95(B)"),
    ("Mask Precision", "metrics/precision(M)"),
    ("Mask Recall", "metrics/recall(M)"),
    ("Mask mAP50", "metrics/mAP50(M)"),
    ("Mask mAP50-95", "metrics/mAP50-95(M)")
]

table = doc.add_table(rows=1, cols=2)
table.style = "Light Grid Accent 1"
table.rows[0].cells[0].text = "Metric"
table.rows[0].cells[1].text = "Epoch 20 result"

for label, column in metrics:
    cells = table.add_row().cells
    cells[0].text = label
    cells[1].text = f"{final[column]:.4f} ({final[column]*100:.2f}%)"

doc.add_heading("Training Loss Analysis", level=1)

for column, label in loss_columns.items():
    doc.add_paragraph(
        f"{label}: {first[column]:.4f} → {final[column]:.4f}"
    )

doc.add_picture(str(loss_path), width=Inches(6))
doc.add_picture(str(metric_path), width=Inches(6))

doc.add_heading("Experiment Limitations", level=1)

doc.add_paragraph(
    "The experiment completed 20 epochs out of the configured 30. "
    "The model predicts one class, concealed_object, and does not "
    "perform crop classification or plant disease detection."
)

doc.add_paragraph(
    "The reported metrics are validation metrics. A separate official "
    "test-set evaluation against ground-truth masks is required."
)

report_path = REPORT_DIR / "YOLO11n_seg_Training_Report.docx"

doc.save(report_path)

print("Report generated successfully!")
print("Report:", report_path)
print("Loss graph:", loss_path)
print("Metrics graph:", metric_path)
