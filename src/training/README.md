# Model Training

## train.py
Starts training using the YOLO11n segmentation model.

Settings are at the top of the script:
- EPOCHS
- IMAGE_SIZE
- BATCH_SIZE
- MODEL

Validation runs during training. Checkpoints are saved to Google Drive.

## resume.py
Use this after a Colab interruption, provided the checkpoint is
still available in Google Drive.

It loads `last.pt` and asks Ultralytics to resume training.

## Run training

```python
%run "/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice/src/training/train.py"
```

## Resume training

```python
%run "/content/drive/MyDrive/YOLO_Crop_Segmentation_Practice/src/training/resume.py"
```

Do not start a new training run if you intend to resume an existing one.
