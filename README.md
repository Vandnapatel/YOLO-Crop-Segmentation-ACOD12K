# YOLO11n-seg Based Concealed Object Segmentation Using ACOD-12K

## 1. Project Overview

This project explores deep-learning-based concealed object segmentation using the ACOD-12K dataset and the YOLO11n-seg model.

The objective is to identify concealed objects in dense agricultural scenes and generate pixel-level segmentation masks. Unlike traditional object detection, which predicts rectangular bounding boxes, segmentation predicts regions corresponding to foreground objects.

**Model:** YOLO11n-seg  
**Dataset:** ACOD-12K  
**Framework:** Ultralytics YOLO  
**Platform:** Google Colab with GPU  
**Task:** Concealed Object Segmentation  
**Class:** `concealed_object`

This repository documents the experiment from environment preparation and dataset processing through training, inference and evaluation.

> This YOLO experiment is a separate practice experiment. It should not be confused with the primary RepViT concealed crop segmentation project.

## 2. Dataset Information

### ACOD-12K

ACOD-12K is an agricultural concealed-object dataset containing RGB images, ground-truth masks and depth information.

Dataset source: https://huggingface.co/datasets/komeii/ACOD-12K

Expected extracted structure:

```text
ACOD12K/
├── Train/
│   ├── Imgs/
│   ├── GT/
│   └── Depth/
└── Test/
    ├── Imgs/
    ├── GT/
    └── Depth/
```

- `Imgs`: original RGB images.
- `GT`: ground-truth segmentation masks.
- `Depth`: corresponding depth maps.

### Dataset split

The original training pool was divided into training and validation subsets. The official test set was kept separate for final evaluation.

| Split | Images |
|---|---:|
| Training | 4,140 |
| Validation | 460 |
| Official test | 1,492 |
| **Total** | **6,092** |

The validation subset represents 10% of the original 4,600-image training pool.

## 3. Technologies and Libraries

The experiment used:

- Python
- Google Colab
- PyTorch
- Ultralytics YOLO
- YOLO11n-seg
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Pillow
- PyYAML
- python-docx

Google Colab provided GPU resources for model training and evaluation.

## 4. Project Directory Structure

The project was organised broadly as follows. Generated files and large data directories may be excluded from the public GitHub repository.

```text
YOLO_Crop_Segmentation_Practice/
├── README.md
├── requirements.txt
├── setup_env.py
├── dataset/
│   ├── ACOD12K_raw/
│   ├── images/
│   ├── masks/
│   ├── yolo_annotations/
│   ├── manifests/
│   └── reports/
├── src/
│   ├── data/
│   │   ├── README.md
│   │   ├── extract_dataset.py
│   │   └── prepare_yolo.py
│   ├── training/
│   │   ├── README.md
│   │   ├── train.py
│   │   └── resume.py
│   ├── inference/
│   │   └── predict_test.py
│   ├── evaluation/
│   │   ├── evaluate_model.py
│   │   ├── evaluate_instances.py
│   │   └── generate_training_report.py
│   └── utils/
├── configs/
├── checkpoints/
│   └── yolo11n_seg_acod12k/
│       ├── weights/
│       │   ├── best.pt
│       │   ├── last.pt
│       │   └── epoch*.pt
│       ├── args.yaml
│       └── results.csv
├── outputs/
│   └── test_predictions/
│       ├── annotated images
│       └── labels/
└── reports/
    ├── training/
    └── evaluation/
```

## 5. Environment Setup

The experiment was executed in Google Colab using a GPU-enabled runtime.

### Step 1: Mount Google Drive

Google Drive was mounted to preserve project files and training checkpoints between Colab sessions.

```python
from google.colab import drive
drive.mount('/content/drive')
```

### Step 2: Install dependencies

```python
%pip install -r requirements.txt
```

The requirements file records the Python packages needed by the project. For strict reproducibility, package versions should be pinned to the versions used in the original successful environment.

### Step 3: Verify the environment

```python
!python setup_env.py
```

**Script: `setup_env.py`**

**What it does:** Checks that the project directory is accessible in Google Drive, creates required project subdirectories, checks for selected Python packages, reports the dataset archive location and displays available Colab disk space.

**Purpose:** Environment and project-folder verification. It does not train the model or extract the dataset.

> Check the archive path in the version of `setup_env.py` committed to GitHub. The audited version checked `/content/ACOD12K_raw/ACOD-12K.zip`; another prepared version may use a Drive project path. Document and use the path that matches the committed script.

## 6. Dataset Extraction and Preparation

### Step 1: Extract the dataset

```bash
python src/data/extract_dataset.py
```

**Script: `src/data/extract_dataset.py`**

**What it does:** Extracts the downloaded ACOD-12K ZIP archive into the Colab working directory. It prepares access to the RGB images, ground-truth masks and depth maps and includes checks for missing archives, disk space and extraction problems.

**Output:** An extracted ACOD-12K directory, expected to contain `Train/Imgs`, `Train/GT`, `Train/Depth`, `Test/Imgs`, `Test/GT` and `Test/Depth`.

### Step 2: Prepare the YOLO segmentation dataset

```bash
python src/data/prepare_yolo.py
```

**Script: `src/data/prepare_yolo.py`**

**What it does:** Converts the original dataset into a structure compatible with Ultralytics YOLO segmentation training. It processes binary ground-truth masks, extracts foreground contours and writes polygon-based segmentation labels. It prepares train, validation and test folders and generates the YOLO dataset YAML configuration.

The dataset configuration uses one class:

```yaml
path: /content/ACOD12K_YOLO
train: images/train
val: images/val
test: images/test
names:
  0: concealed_object
```

**Important annotation note:** The polygon annotations are derived from connected foreground regions in binary masks. These components do not necessarily represent independently verified physical object identities. Touching regions may be merged.

## 7. Model Training

### Model used

YOLO11n-seg was used for the experiment. The `n` variant is the nano-sized model configuration. The segmentation model produces object detections and corresponding segmentation masks.

### Training configuration

| Parameter | Configuration |
|---|---|
| Model | YOLO11n-seg |
| Pretrained weights | `yolo11n-seg.pt` |
| Input image size | 640 × 640 |
| Batch size | 8 |
| Configured epochs | 30 |
| Completed epochs | 20 |
| Number of classes | 1 |
| Checkpoint saving | Every epoch |
| Device | Google Colab GPU |

### Training command

```bash
python src/training/train.py
```

**Script: `src/training/train.py`**

**What it does:** Loads the pretrained YOLO11n-seg model, checks that the prepared dataset YAML exists and verifies GPU availability. It starts training with the configured dataset, image size, batch size, epoch count and checkpoint-saving settings.

**Outputs:** Model checkpoints, training history (`results.csv`), configuration (`args.yaml`) and training plots in the checkpoint run directory.

The run was configured for 30 epochs and completed 20 epochs. This README records the actual completed run rather than claiming that all 30 epochs were completed.

### Checkpoints

- `best.pt`: checkpoint associated with the best validation performance.
- `last.pt`: checkpoint from the last completed training epoch.
- `epoch*.pt`: periodic epoch checkpoints.

### Resuming an interrupted run

```bash
python src/training/resume.py
```

**Script: `src/training/resume.py`**

**What it does:** Loads the existing `last.pt` checkpoint and calls the Ultralytics training resume functionality to continue an interrupted training run.

**Purpose:** Recovery after a disconnected or interrupted Colab session. This is an optional recovery script; the completed experiment does not need to be retrained.

## 8. Model Inference

```bash
python src/inference/predict_test.py
```

**Script: `src/inference/predict_test.py`**

**What it does:** Loads the trained model checkpoint and performs segmentation inference on test images. It saves annotated prediction images and predicted segmentation labels. Processing images individually helps limit GPU memory use.

**Output location:** `outputs/test_predictions/`

The exact output directory and skip/overwrite behaviour should be checked against the committed version of the script.

## 9. Model Evaluation

Two evaluation approaches were used to analyse model performance. They measure different aspects of the predictions and should be reported separately.

### 9.1 Pixel-level evaluation

```bash
python src/evaluation/evaluate_model.py
```

**Script: `src/evaluation/evaluate_model.py`**

**What it does:** Compares predicted segmentation masks with the original binary ground-truth masks at pixel level. It calculates mean Intersection over Union (IoU), Dice coefficient, pixel precision and pixel recall.

**Outputs:**

- `reports/evaluation/test_pixel_metrics.csv`
- `reports/evaluation/test_evaluation_summary.txt`

### 9.2 Component-derived instance evaluation

```bash
python src/evaluation/evaluate_instances.py
```

**Script: `src/evaluation/evaluate_instances.py`**

**What it does:** Uses connected components derived from binary ground-truth masks to construct segmentation instances and runs Ultralytics validation on the test split. It reports box and mask precision, recall, mAP50 and mAP50-95.

**Output:** `reports/evaluation/instance_metrics_summary.txt` and the associated Ultralytics evaluation plots under `reports/evaluation/yolo_test_instance_metrics/`.

**Evaluation limitation:** These are component-derived instance metrics. Connected components in a binary mask are not necessarily independently annotated physical objects. Therefore, these metrics must not be described as verified object-identity performance.

### 9.3 Training report generation

```bash
python src/evaluation/generate_training_report.py
```

**Script: `src/evaluation/generate_training_report.py`**

**What it does:** Reads the epoch-wise training history from `results.csv` and training configuration from `args.yaml`. It generates training-loss and validation-mask-metric graphs and creates a Word training report.

**Outputs:**

- `reports/training/YOLO11n_seg_Training_Report.docx`
- `reports/training/training_losses.png`
- `reports/training/validation_mask_metrics.png`

## 10. Experimental Results

### Pixel-level test results

The model was evaluated on 1,492 official test images.

| Metric | Result |
|---|---:|
| Mean IoU | 65.51% |
| Mean Dice | 77.76% |
| Pixel precision | 77.47% |
| Pixel recall | 80.19% |

### Component-derived instance results

| Metric | Result |
|---|---:|
| Box precision | 66.60% |
| Box recall | 52.00% |
| Box mAP50 | 57.00% |
| Box mAP50-95 | 32.40% |
| Mask precision | 69.12% |
| Mask recall | 52.65% |
| Mask mAP50 | 59.12% |
| Mask mAP50-95 | 32.74% |

### Inference speed

| Stage | Average time per image |
|---|---:|
| Preprocessing | 1.3 ms |
| Inference | 8.1 ms |
| Postprocessing | 3.8 ms |

These timings are specific to the recorded evaluation environment and should not be treated as hardware-independent benchmarks.

### Results interpretation

The pixel-level evaluation achieved a mean IoU of 65.51% and a mean Dice coefficient of 77.76%. The component-derived evaluation produced a mask mAP50 of 59.12%.

These metrics use different evaluation procedures and should not be compared as if they were the same measurement.

## 11. Reproducing the Workflow

The repository preserves the scripts and configuration used in the experiment. A new run can follow this general sequence:

1. Open Google Colab and select a GPU runtime.
2. Mount Google Drive.
3. Install the project dependencies.
4. Download ACOD-12K and place the archive at the path expected by the scripts.
5. Run the environment check.
6. Extract the dataset.
7. Prepare the YOLO segmentation dataset.
8. Train the model.
9. Run test inference.
10. Run pixel-level and component-derived evaluation.
11. Generate the training report.

For inference and evaluation using an existing trained checkpoint, training can be skipped. The checkpoint and prepared test data must be available at the paths expected by the relevant scripts.

The commands above document the workflow; they do not mean the completed experiment needs to be executed again.

## 12. Limitations

- The recorded experiment completed 20 epochs out of the configured 30.
- Only one segmentation class, `concealed_object`, was used.
- Component-derived instance evaluation does not establish independently verified physical object identities.
- The experiment does not perform crop classification, pest detection or plant disease diagnosis.
- Results apply to the recorded model, dataset split and configuration.
- Exact reproduction may depend on the original package versions, random seeds, GPU and runtime environment.

## 13. Important Files to Preserve

| File | Purpose |
|---|---|
| `best.pt` | Best validation checkpoint |
| `last.pt` | Last completed checkpoint |
| `results.csv` | Epoch-wise training history |
| `args.yaml` | Training configuration |
| `data.yaml` | YOLO dataset configuration |
| `test_pixel_metrics.csv` | Pixel-level test results |
| `instance_metrics_summary.txt` | Component-derived instance metrics |
| Training report DOCX | Training analysis |
| Final evaluation report DOCX | Final evaluation documentation |

## 14. References

- ACOD-12K dataset: https://huggingface.co/datasets/komeii/ACOD-12K
- Ultralytics documentation: https://docs.ultralytics.com/
- Ultralytics segmentation documentation: https://docs.ultralytics.com/tasks/segment/
- PyTorch documentation: https://pytorch.org/docs/stable/

---

**Project status:** Training, inference and evaluation completed. Repository documentation and GitHub preparation are ongoing.
