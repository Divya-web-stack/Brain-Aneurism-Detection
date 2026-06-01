# Brain Aneurysm Detection

This project adapts a PyTorch UNet++ implementation for brain aneurysm detection from DICOM series. The aneurysm-specific workflow lives in `pytorch-nested-unet/` and uses a multitask model that predicts:

- a slice-level segmentation mask
- an aneurysm location class

## Project Layout

```text
pytorch-nested-unet/
  archs.py                  Model architectures
  newdataset.py             DICOM/NIfTI aneurysm dataset loader
  newtrain.py               Multitask aneurysm training script
  predict.py                Prediction script for one DICOM series
  data/
    train.csv               Scan-level labels
    train_localizers.csv    Coordinate labels used to create point masks
    subset_data/
      series/               DICOM series folders
  models/
    NestedUnetWithClassifier_multitask/model.pth
```

## Setup

Create and activate a Python environment, then install dependencies:

```sh
pip install -r pytorch-nested-unet/requirements.txt
```

If you use a GPU, install the PyTorch build that matches your CUDA version from the official PyTorch instructions.

## Required Data

The repository currently contains CSV metadata and a subset of DICOM series under:

```text
pytorch-nested-unet/data/subset_data/series/
```

This project does not require `.nii.gz` segmentation files. Instead, `newdataset.py` uses `train_localizers.csv` to generate small circular point masks on the matching DICOM slice.

```text
pytorch-nested-unet/data/train_localizers.csv
```

These point masks are weak labels: they mark the approximate aneurysm coordinate, not a full manual segmentation boundary.

## Train

From inside `pytorch-nested-unet/`:

```sh
python newtrain.py
```

The default paths are:

```text
data/train.csv
data/train_localizers.csv
data/subset_data/
```

You can override them:

```sh
python newtrain.py ^
  --data_root C:/path/to/subset_data ^
  --train_csv C:/path/to/train.csv ^
  --localize_csv C:/path/to/train_localizers.csv
```

## Predict

From inside `pytorch-nested-unet/`:

```sh
python predict.py ^
  --model_path models/NestedUnetWithClassifier_multitask/model.pth ^
  --image_dir data/subset_data/series/<SeriesInstanceUID>
```

Outputs are saved to `outputs/`:

- `predicted_mask.nii.gz`
- `prediction_visualization.png`

## Notes

The original UNet++ scripts (`train.py`, `val.py`, `preprocess_dsb2018.py`) are still present, but they expect the older image/mask folder format under `inputs/`. For the brain aneurysm DICOM workflow, use `newtrain.py`, `newdataset.py`, and `predict.py`.
