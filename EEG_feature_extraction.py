# ===============================
# EEG Feature Extraction Script
# Author: Sanika's ADHD EEG Project
# ===============================

import pandas as pd
import numpy as np
from scipy.signal import welch

# -------- Step 1: Settings --------
file_path = "cleaned_eeg.csv"   # Use the cleaned EEG file from preprocessing
fs = 250                        # Sampling frequency in Hz (check your dataset info!)
freq_bands = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30)
}

# -------- Step 2: Load Cleaned EEG --------
print("[INFO] Loading cleaned EEG data from:", file_path)
df = pd.read_csv(file_path)

# Separate labels if present
labels = None
if 'label' in df.columns:
    labels = df['label']
    df = df.drop(columns=['label'])

# -------- Step 3: Function to compute band power --------
def bandpower(data, sf, band):
    """Compute average power of EEG signal in a specific frequency band."""
    low, high = band
    freqs, psd = welch(data, sf, nperseg=1024)
    # Find indexes of band
    idx_band = np.logical_and(freqs >= low, freqs <= high)
    return np.trapz(psd[idx_band], freqs[idx_band])

# -------- Step 4: Extract Features --------
features = []
for ch in df.columns:
    ch_data = df[ch].values
    ch_features = {}
    for band_name, band_range in freq_bands.items():
        ch_features[f"{ch}_{band_name}"] = bandpower(ch_data, fs, band_range)
    features.append(ch_features)

# Convert to DataFrame
features_df = pd.DataFrame(features)

# Add labels back if present
if labels is not None:
    features_df['label'] = labels.values

# -------- Step 5: Save Features --------
output_file = "eeg_features.csv"
features_df.to_csv(output_file, index=False)
print(f"[INFO] Feature extraction complete! Saved to {output_file}")
