import os
import ast
import numpy as np
import pandas as pd
import torch
import torch.utils.data
import pydicom
import cv2  # We'll use OpenCV for fast image resizing

# ==================================================================
#  Helper Functions (Unchanged)
# ==================================================================

def load_dicom_series(dir_path):
    """Loads a DICOM series and returns the volume plus SOPInstanceUID index map."""
    slices = [pydicom.dcmread(os.path.join(dir_path, s)) for s in os.listdir(dir_path)]
    slices.sort(key=lambda x: int(x.InstanceNumber))
    image_volume = np.stack([s.pixel_array for s in slices])
    sop_to_index = {str(s.SOPInstanceUID): i for i, s in enumerate(slices)}
    return image_volume, sop_to_index

def load_dicom_index(dir_path):
    """Indexes DICOM paths without loading pixel data."""
    slices = []
    for file_name in os.listdir(dir_path):
        path = os.path.join(dir_path, file_name)
        dicom = pydicom.dcmread(path, stop_before_pixels=True)
        slices.append((int(dicom.InstanceNumber), str(dicom.SOPInstanceUID), path))

    slices.sort(key=lambda item: item[0])
    slice_paths = [path for _, _, path in slices]
    sop_to_index = {sop_uid: i for i, (_, sop_uid, _) in enumerate(slices)}
    return slice_paths, sop_to_index

def load_dicom_volume(dir_path):
    """Loads a DICOM series from a folder into a 3D numpy array."""
    image_volume, _ = load_dicom_series(dir_path)
    return image_volume

def apply_window(image, center=400, width=1000):
    """Applies a windowing function to raw DICOM pixel data."""
    image_min = center - width // 2
    image_max = center + width // 2
    windowed_image = np.clip(image, image_min, image_max)
    windowed_image = (windowed_image - image_min) / (image_max - image_min)
    return windowed_image

# ==================================================================
#  The Main Dataset Class (Updated for Speed)
# ==================================================================

class MultiTaskAneurysmDataset(torch.utils.data.Dataset):
    def __init__(self, train_csv_path, localize_csv_path, data_root, image_size=256, slices_per_negative_scan=20, slice_padding=5, mask_radius=8):
        """
        Dataset that builds weak segmentation masks from train_localizers.csv.

        Args:
            image_size (int): The size to resize all images to (e.g., 256 for 256x256).
            slices_per_negative_scan (int): Number of random slices to use from healthy patients.
            slice_padding (int): Number of slices to include on either side of an aneurysm slice.
            mask_radius (int): Radius, in original image pixels, for circular point masks.
        """
        self.data_root = data_root
        self.image_size = image_size # For resizing
        self.mask_radius = mask_radius

        df_train = pd.read_csv(train_csv_path)
        df_localize = pd.read_csv(localize_csv_path)

        self.localizers = self._build_localizer_lookup(df_localize)
        series_root = os.path.join(self.data_root, 'series')
        available_series = set(os.listdir(series_root)) if os.path.exists(series_root) else set()
        self.master_df = df_train[df_train['SeriesInstanceUID'].isin(available_series)].copy()
        skipped_count = len(df_train) - len(self.master_df)
        if skipped_count:
            print(f"Using {len(self.master_df)} available series; skipped {skipped_count} rows not present in {series_root}.")
        self.location_columns = df_train.columns[4:-1]
        
        self.series_files = {}
        self.sop_to_indices = {}
        self.samples = []

        print("Indexing DICOM series and creating localizer-based point-mask dataset...")
        for _, row in self.master_df.iterrows():
            series_uid = row['SeriesInstanceUID']
            
            if series_uid not in self.series_files:
                volume_path = os.path.join(self.data_root, 'series', series_uid)
                if os.path.exists(volume_path):
                    slice_paths, sop_to_index = load_dicom_index(volume_path)
                    self.series_files[series_uid] = slice_paths
                    self.sop_to_indices[series_uid] = sop_to_index
                else:
                    print(f"Warning: DICOM folder not found: {volume_path}")
                    continue

            if row['Aneurysm Present'] == 1:
                class_label = np.argmax(row[self.location_columns].values)
            else:
                class_label = len(self.location_columns)
            
            if row['Aneurysm Present'] == 1:
                positive_slice_indices = self._localized_slice_indices(series_uid)
                if not positive_slice_indices:
                    print(f"Warning: Positive series has no matching localizer slice: {series_uid}")
                    continue

                slices_to_add = set()
                for slice_idx in positive_slice_indices:
                    start = max(0, slice_idx - slice_padding)
                    end = min(len(self.series_files[series_uid]), slice_idx + slice_padding + 1)
                    for i in range(start, end):
                        slices_to_add.add(i)
                
                for slice_idx in sorted(list(slices_to_add)):
                    self.samples.append({'series_uid': series_uid, 'slice_idx': slice_idx, 'class_label': class_label})
            
            elif series_uid in self.series_files:
                num_slices = len(self.series_files[series_uid])
                slice_indices = np.random.choice(num_slices, min(num_slices, slices_per_negative_scan), replace=False)
                for slice_idx in slice_indices:
                    self.samples.append({'series_uid': series_uid, 'slice_idx': slice_idx, 'class_label': class_label})
        
        print(f"Dataset ready. Using a smaller, smarter sample of {len(self.samples)} slices.")

    def _build_localizer_lookup(self, df_localize):
        localizers = {}
        for _, row in df_localize.iterrows():
            try:
                coordinates = ast.literal_eval(row['coordinates'])
                point = (float(coordinates['x']), float(coordinates['y']))
            except (ValueError, SyntaxError, KeyError, TypeError):
                print(f"Warning: Invalid coordinates skipped: {row.get('coordinates')}")
                continue

            series_uid = row['SeriesInstanceUID']
            sop_uid = str(row['SOPInstanceUID'])
            localizers.setdefault(series_uid, {}).setdefault(sop_uid, []).append(point)
        return localizers

    def _localized_slice_indices(self, series_uid):
        slice_indices = []
        sop_to_index = self.sop_to_indices.get(series_uid, {})
        for sop_uid in self.localizers.get(series_uid, {}):
            if sop_uid in sop_to_index:
                slice_indices.append(sop_to_index[sop_uid])
        return sorted(set(slice_indices))

    def _make_point_mask(self, series_uid, slice_idx, image_shape):
        mask = np.zeros(image_shape, dtype=np.uint8)
        index_to_sop = {idx: sop for sop, idx in self.sop_to_indices.get(series_uid, {}).items()}
        sop_uid = index_to_sop.get(slice_idx)
        if sop_uid is None:
            return mask

        for x, y in self.localizers.get(series_uid, {}).get(sop_uid, []):
            center = (int(round(x)), int(round(y)))
            cv2.circle(mask, center, self.mask_radius, 1, thickness=-1)
        return mask

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_info = self.samples[idx]
        series_uid = sample_info['series_uid']
        slice_idx = sample_info['slice_idx']
        class_label = sample_info['class_label']

        dicom = pydicom.dcmread(self.series_files[series_uid][slice_idx])
        image_slice = dicom.pixel_array
    
        # --- NEW FIX: Ensure the slice is a 2D image ---
        # Some DICOMs might be multiframe or have color channels.
        # This loop will take the first 2D slice from any higher-dimensional array.
        while image_slice.ndim > 2:
            image_slice = image_slice[0]
        # --------------------------------------------------

        mask_slice = self._make_point_mask(series_uid, slice_idx, image_slice.shape)

        # Ensure the image data type is compatible with OpenCV before resizing.
        image_slice = image_slice.astype(np.float32)

        # --- Resizing Step ---
        image_slice = cv2.resize(image_slice, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        mask_slice = cv2.resize(mask_slice, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        image_slice_processed = apply_window(image_slice)
        
        image_tensor = torch.from_numpy(image_slice_processed.copy()).float().unsqueeze(0)
        mask_tensor = torch.from_numpy(mask_slice.copy()).float().unsqueeze(0)
        label_tensor = torch.tensor(class_label, dtype=torch.long)
        
        return image_tensor, mask_tensor, label_tensor

