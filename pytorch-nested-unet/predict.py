import argparse
import os
import numpy as np
import torch
import pydicom
import nibabel as nib
import cv2
from scipy import stats
import matplotlib.pyplot as plt

# --- Ensure you have the necessary architecture and helper functions ---
# It's best to have these in your project structure
from archs import NestedUnetWithClassifier
from newdataset import apply_window, load_dicom_volume


def parse_args():
    parser = argparse.ArgumentParser()
    
    # --- THIS SECTION IS NOW CORRECTED ---
    # The arguments are now named correctly with '--'
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the saved model.pth file')
    parser.add_argument('--image_dir', type=str, required=True,
                        help='Path to the directory containing DICOM slices for a single patient')

    # --- OPTIONAL ARGUMENTS ---
    parser.add_argument('--output_dir', default='outputs',
                        help='Directory to save the prediction outputs (mask and visualization)')
    parser.add_argument('--image_size', default=256, type=int,
                        help='The image size the model was trained on')
    
    args = parser.parse_args()
    return args

def main():
    args = parse_args()

    # --- Create output directory if it doesn't exist ---
    os.makedirs(args.output_dir, exist_ok=True)

    # --- 1. Load the Trained Model ---
    print("=> Loading model...")
    # These are the parameters your model was trained with
    num_classes_cls = 14 
    input_channels = 1
    
    model = NestedUnetWithClassifier(
        num_classes_cls=num_classes_cls,
        input_channels=input_channels
    )
    
    model.load_state_dict(torch.load(args.model_path, map_location=torch.device('cpu')))
    
    # Set up device (CPU or GPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval() # Set model to evaluation mode

    print(f"=> Model loaded successfully. Using device: {device}")

    # --- 2. Load and Preprocess the New Image ---
    print(f"=> Loading DICOM series from: {args.image_dir}")
    try:
        volume = load_dicom_volume(args.image_dir)
    except Exception as e:
        print(f"Error loading DICOM series: {e}")
        return

    # --- 3. Make Predictions Slice by Slice ---
    predicted_mask_volume = []
    predicted_class_labels = []

    print("=> Making predictions slice by slice...")
    for slice_idx in range(volume.shape[0]):
        image_slice = volume[slice_idx, :, :]

        # Ensure the slice is 2D
        while image_slice.ndim > 2:
            image_slice = image_slice[0]
        
        # Preprocess the slice exactly as in the dataset.py
        image_slice_float = image_slice.astype(np.float32)
        resized_slice = cv2.resize(image_slice_float, (args.image_size, args.image_size), interpolation=cv2.INTER_AREA)
        windowed_slice = apply_window(resized_slice)
        
        # Convert to tensor and add batch/channel dimensions
        input_tensor = torch.from_numpy(windowed_slice.copy()).float().unsqueeze(0).unsqueeze(0)
        input_tensor = input_tensor.to(device)

        with torch.no_grad():
            mask_pred, class_pred = model(input_tensor)

        # Process segmentation output
        mask_pred_prob = torch.sigmoid(mask_pred)
        # Convert to a binary mask (0 or 1)
        binary_mask = (mask_pred_prob > 0.5).cpu().numpy().squeeze()
        # Resize back to original slice size
        original_size_mask = cv2.resize(binary_mask.astype(np.uint8), (image_slice.shape[1], image_slice.shape[0]), interpolation=cv2.INTER_NEAREST)
        predicted_mask_volume.append(original_size_mask)

        # Process classification output
        predicted_label = torch.argmax(class_pred, dim=1).cpu().item()
        predicted_class_labels.append(predicted_label)

    # --- 4. Aggregate and Interpret Results ---
    # Stack the 2D masks into a 3D volume
    final_3d_mask = np.stack(predicted_mask_volume, axis=0)

    # Determine the final classification by majority vote (mode)
    final_class_prediction = stats.mode(predicted_class_labels, keepdims=False).mode
    
    # Define your class names (must match the order from training)
    class_names = [
        'Left Infraclinoid Internal Carotid Artery', 'Right Infraclinoid Internal Carotid Artery',
        'Left Supraclinoid Internal Carotid Artery', 'Right Supraclinoid Internal Carotid Artery',
        'Left Middle Cerebral Artery', 'Right Middle Cerebral Artery', 'Anterior Communicating Artery',
        'Left Anterior Cerebral Artery', 'Right Anterior Cerebral Artery', 'Left Posterior Communicating Artery',
        'Right Posterior Communicating Artery', 'Basilar Tip', 'Other Posterior Circulation',
        'Background' # The 14th class
    ]
    predicted_class_name = class_names[final_class_prediction]

    print("\n--- Prediction Complete ---")
    print(f"Overall Scan Classification: {predicted_class_name}")

    # --- 5. Save the Outputs ---
    # Save the 3D mask as a NIfTI file
    nifti_img = nib.Nifti1Image(final_3d_mask.astype(np.uint8), affine=np.eye(4))
    mask_save_path = os.path.join(args.output_dir, 'predicted_mask.nii.gz')
    nib.save(nifti_img, mask_save_path)
    print(f"Predicted 3D mask saved to: {mask_save_path}")

    # Save a visualization of a few slices
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    plt.suptitle(f'Prediction: {predicted_class_name}', fontsize=16)
    
    # Find some slices with a positive prediction, if any
    slices_with_aneurysm = np.where(final_3d_mask.sum(axis=(1, 2)) > 10)[0]
    if len(slices_with_aneurysm) > 0:
        slice_indices_to_show = np.linspace(min(slices_with_aneurysm), max(slices_with_aneurysm), 9, dtype=int)
    else: # If no aneurysm found, show middle slices
        slice_indices_to_show = np.linspace(0, volume.shape[0] - 1, 9, dtype=int)

    for i, slice_idx in enumerate(slice_indices_to_show):
        ax = axes.flatten()[i]
        ax.imshow(volume[slice_idx], cmap='gray')
        # Overlay the mask
        ax.imshow(final_3d_mask[slice_idx], cmap='jet', alpha=0.3)
        ax.set_title(f'Slice {slice_idx}')
        ax.axis('off')

    vis_save_path = os.path.join(args.output_dir, 'prediction_visualization.png')
    plt.tight_layout()
    plt.savefig(vis_save_path)
    print(f"Visualization saved to: {vis_save_path}")
    print("-------------------------\n")


if __name__ == '__main__':
    main()