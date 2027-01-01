# Data Preparation

## prepare_yolo.py

Purpose:
- Read original images from Train/Imgs.
- Read matching masks from Train/GT.
- Split matching pairs into 90% training and 10% validation.
- Convert white mask regions into YOLO segmentation labels.
- Create data.yaml.

### What is a YOLO segmentation label?

You do not need to create it manually.

The script traces the boundary of each connected white mask region
and writes the boundary coordinates into a text file. YOLO reads
these files during training.

### Run

```python
%run "/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice/src/data/prepare_yolo.py"
```

Output:
`/content/ACOD12K_YOLO`
