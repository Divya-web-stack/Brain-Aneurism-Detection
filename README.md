# 🧠 Brain Aneurysm Detection & Segmentation with Multi-Task UNet 

A deep learning framework for the automated detection and segmentation of intracranial aneurysms from 3D neuroimaging data using a multi-task Nested U-Net (UNet++).

---

## 📖 Abstract

Intracranial aneurysms pose a significant neurological risk, with early and accurate detection being critical for preventing rupture. This project introduces a novel deep learning model, **NestedUnetWithClassifier**, which performs two critical tasks simultaneously:

- **Classification** – Identifies the aneurysm location type (14 classes including background) in the scan.
- **Segmentation** – Produces a precise pixel-level map of the aneurysm's location.

By leveraging a powerful **Nested U-Net (UNet++)** architecture, this framework provides a comprehensive, automated analysis of neuroimaging data, paving the way for faster and more accurate clinical diagnostics.

---

## ✨ Key Features

- 🧠 **Multi-Task Learning** – Simultaneously classifies and segments aneurysms in a single forward pass, creating an efficient and holistic model.
- 🚀 **Advanced Architecture** – Implements a Nested U-Net (UNet++), a state-of-the-art architecture known for superior performance in medical image segmentation.
- 🔬 **Slice-Level Analysis** – Processes complex 3D DICOM/NIfTI volumes on a 2D slice-by-slice basis, making it trainable on consumer hardware.
- ▶️ **End-to-End Pipeline** – Complete scripts for training, validation, and prediction on new, unseen patient scans.
- 🔖 **Checkpoint & Resuming** – Training automatically saves the best model and supports resuming from the last saved checkpoint.

---

## 🏗️ Model Architecture

The core of this project is **`NestedUnetWithClassifier`**. It enhances the standard UNet++ by adding a classification head at the model's bottleneck.

- **Segmentation Path (🎨)** – The full UNet++ decoder path produces a high-resolution segmentation mask.
- **Classification Path (🕵️)** – A small series of fully connected layers are attached to the most compressed feature map (`x4_0`), which contains the richest high-level information. This allows the model to make an accurate classification prediction across **14 aneurysm location classes**.

---

## 📁 File Structure & Descriptions

This project is organized within the `pytorch-nested-unet/` directory. Below is a detailed breakdown of each file.

| File | Description |
|------|-------------|
| **`archs.py`** | Defines all neural network architectures: `VGGBlock` (basic convolutional block), `UNet` (standard U-Net), `NestedUNet` (UNet++ with optional deep supervision), and `NestedUnetWithClassifier` (multi-task model combining segmentation + classification). |
| **`dataset.py`** | Original PyTorch `Dataset` for standard segmentation tasks (e.g., DSB2018). Loads images and per-class masks from a folder structure. |
| **`newdataset.py`** | **Core dataset for brain aneurysm.** `MultiTaskAneurysmDataset` loads DICOM series, builds weak segmentation masks from localization CSV coordinates (using circular point masks), handles positive/negative sampling, applies windowing, and returns `(image, mask, class_label)` tuples. |
| **`train.py`** | Original training script for standard UNet/NestedUNet segmentation models with argparse config, augmentation pipelines, and logging. |
| **`newtrain.py`** | **Multi-task training script** for `NestedUnetWithClassifier`. Trains both segmentation (BCEWithLogitsLoss) and classification (CrossEntropyLoss) heads simultaneously. Saves best model checkpoints and logs metrics (loss, Dice score, classification accuracy). |
| **`val.py`** | Validation script that loads a trained model and config from `models/<name>/`, runs inference on the validation set, computes IoU scores, and saves output masks. |
| **`predict.py`** | **Inference script** for running a trained model on new patient DICOM scans. Loads a DICOM series, processes slice-by-slice, aggregates predictions via majority voting, saves the 3D mask as NIfTI, and generates a visualization PNG. |
| **`losses.py`** | Custom loss functions: `BCEDiceLoss` (hybrid binary cross-entropy + Dice loss) and `LovaszHingeLoss` (for IoU-optimized segmentation). |
| **`metrics.py`** | Evaluation metrics: `iou_score` (Intersection over Union), `dice_coef` (Dice coefficient), and `accuracy` (classification accuracy). |
| **`utils.py`** | Utility helpers: `AverageMeter` (tracks running averages during training), `str2bool` (argparse boolean parser), and `count_params` (counts trainable parameters). |
| **`preprocess_dsb2018.py`** | Preprocessing script for the DSB2018 dataset. Resizes images/masks to 96×96 and restructures them into the expected input format. |
| **`inspect_weights.py`** | Utility to inspect the state dictionary of a saved `.pth` model file. Prints all layer names, their parameter shapes, and example filter statistics. |
| **`requirements.txt`** | Python dependencies: PyTorch, torchvision, pydicom, nibabel, OpenCV, pandas, scikit-learn, scipy, albumentations, matplotlib, tqdm, PyYAML. |

### Folder Structure

```
pytorch-nested-unet/
├── archs.py                  ← Model architectures
├── dataset.py                ← Original segmentation dataset
├── newdataset.py             ← Multi-task DICOM dataset
├── train.py                  ← Original training script
├── newtrain.py               ← Multi-task training script
├── val.py                    ← Validation script
├── predict.py                ← Inference/prediction script
├── losses.py                 ← Custom loss functions
├── metrics.py                ← Evaluation metrics
├── utils.py                  ← Utility functions
├── preprocess_dsb2018.py     ← DSB2018 preprocessor
├── inspect_weights.py        ← Weight inspection tool
├── requirements.txt          ← Dependencies
├── data/                     ← Training CSV files
├── inputs/                   ← Raw input datasets
├── models/                   ← Saved model checkpoints & logs
└── outputs/                  ← Prediction outputs
```

---

## 🛠️ Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Key libraries include: `torch`, `torchvision`, `pydicom`, `nibabel`, `opencv-python`, `pandas`, `scikit-learn`, `scipy`, `albumentations`, `matplotlib`, `tqdm`, `PyYAML`.

---

## 📁 Dataset Structure

The model expects data organized as follows:

```
your_main_data_folder/
├── series/
│   ├── PATIENT_UID_01/       ← Folder with .dcm files for one patient
│   │   ├── 1-01.dcm
│   │   ├── 1-02.dcm
│   │   └── ...
│   └── PATIENT_UID_02/
│
├── segmentations/
│   ├── PATIENT_UID_01.nii.gz ← 3D segmentation mask
│   └── PATIENT_UID_02.nii.gz
│
├── train.csv                 ← CSV with classification labels
└── train_localizers.csv      ← CSV with aneurysm localization coordinates
```

---

## 🚀 How to Use

### 1. Training the Model

To start training from scratch (multi-task classification + segmentation):

```bash
python newtrain.py
```

The script automatically saves the best model and a log file in the `models/` directory. You can adjust hyperparameters such as `--epochs`, `--batch_size`, `--lr`, etc.

### 2. Running Validation

To evaluate a trained model on the validation set:

```bash
python val.py --name <model_name>
```

### 3. Making Predictions

To run inference on a new, unseen patient DICOM scan:

```bash
python predict.py \
    --model_path "models/NestedUnetWithClassifier_multitask/model.pth" \
    --image_dir "C:/path/to/new/patient/dicom_folder/" \
    --output_dir "outputs"
```

The prediction script will:
- Load and preprocess the DICOM series
- Run the model slice-by-slice
- Aggregate classification via majority voting
- Save the 3D segmentation mask as a NIfTI file (`.nii.gz`)
- Generate a visualization PNG with mask overlays

---

## 📊 Classification Labels (14 Classes)

| Index | Location |
|-------|----------|
| 0 | Left Infraclinoid Internal Carotid Artery |
| 1 | Right Infraclinoid Internal Carotid Artery |
| 2 | Left Supraclinoid Internal Carotid Artery |
| 3 | Right Supraclinoid Internal Carotid Artery |
| 4 | Left Middle Cerebral Artery |
| 5 | Right Middle Cerebral Artery |
| 6 | Anterior Communicating Artery |
| 7 | Left Anterior Cerebral Artery |
| 8 | Right Anterior Cerebral Artery |
| 9 | Left Posterior Communicating Artery |
| 10 | Right Posterior Communicating Artery |
| 11 | Basilar Tip |
| 12 | Other Posterior Circulation |
| 13 | Background |

---

## 📄 License

This project is provided for research and educational purposes.