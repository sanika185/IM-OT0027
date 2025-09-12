import pandas as pd
import numpy as np
from scipy.signal import welch

# ===== Load cleaned EEG CSV =====
csv_file = "cleaned_eeg.csv"
df = pd.read_csv(csv_file)

# EEG channel names
eeg_channels = [ch for ch in df.columns if ch not in ['Subject', 'Class']]

# Sampling frequency
fs = 250  # Hz

# EEG bands
bands = {
    'Delta': (0.5, 4),
    'Theta': (4, 8),
    'Alpha': (8, 13),
    'Beta': (13, 30),
    'Gamma': (30, 45)
}

# ===== Feature extraction =====
features_list = []

subject_ids = df['Subject'].unique()

for sid in subject_ids:
    df_sub = df[df['Subject'] == sid]
    feature_dict = {'Subject': sid, 'Class': df_sub['Class'].iloc[0]}

    # Band power features
    for ch in eeg_channels:
        data = df_sub[ch].values
        f, psd = welch(data, fs=fs, nperseg=fs*2)
        for band_name, (fmin, fmax) in bands.items():
            idx = np.logical_and(f >= fmin, f <= fmax)
            band_power = np.sum(psd[idx])
            feature_dict[f'{ch}_{band_name}_power'] = band_power

    features_list.append(feature_dict)

# ===== Convert to DataFrame and save =====
features_df = pd.DataFrame(features_list)
features_df.to_csv("eeg_bandpower_features.csv", index=False)
print("[INFO] Band power features extracted and saved to eeg_bandpower_features.csv")
