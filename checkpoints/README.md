# Model Checkpoints

## Purpose
This directory stores trained model weights and checkpoints generated during YOLO11n-seg training.

## Important files
- best.pt: Checkpoint associated with the best validation performance.
- last.pt: Checkpoint from the last completed training epoch.
- epoch*.pt: Periodic training checkpoints.

## Why this folder may be empty on GitHub
Model checkpoint files can be large.

The trained weights are retained in Google Drive and excluded from the normal GitHub upload to keep the repository lightweight.

The recorded experiment completed 20 out of the configured 30 epochs.
