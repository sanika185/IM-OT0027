"""
EEG_preprocessing.py
Step 1: Load raw EEG CSV -> preprocess per subject (filter, notch, rereference, ICA) -> save cleaned EEG .fif files
"""

import os
import pandas as pd
import numpy as np
import mne

# ===== USER SETTINGS =====
csv_file = "adhdata.csv"     # your raw EEG CSV file
output_folder = "cleaned_data" # where to save cleaned .fif files
fs = 250                       # sampling frequency (Hz) — change if needed
bandpass = (0.5, 45)           # Hz
notch_freq = 50                # Hz for powerline removal
ica_n_components = 15          # adjust if needed

os.makedirs(output_folder, exist_ok=True)

# ===== Load dataset =====
print("[INFO] Reading CSV...")
df = pd.read_csv(csv_file)

if 'Class' not in df.columns or 'ID' not in df.columns:
    raise ValueError("CSV must contain 'Class' and 'ID' columns.")

subject_ids = df['ID'].unique()
print(f"[INFO] Found {len(subject_ids)} unique subjects.")

for sid in subject_ids:
    print(f"[INFO] Processing subject: {sid}")
    df_sub = df[df['ID'] == sid].reset_index(drop=True)
    
    # Drop non-EEG columns
    drop_cols = ['Class', 'ID']
    if 'time' in df_sub.columns:
        drop_cols.append('time')
    eeg_df = df_sub.drop(columns=drop_cols)
    
    # Convert to numpy array
    data = eeg_df.values.T.astype(float)  # shape: (n_channels, n_samples)
    ch_names = list(eeg_df.columns)
    info = mne.create_info(ch_names=ch_names, sfreq=fs, ch_types=['eeg'] * len(ch_names))
    raw = mne.io.RawArray(data, info, verbose=False)
    
    # Montage (channel positions)
    montage = mne.channels.make_standard_montage('standard_1020')
    raw.set_montage(montage, on_missing='ignore', verbose=False)
    
    # 1) Bandpass filter
    raw.filter(l_freq=bandpass[0], h_freq=bandpass[1], verbose=False)
    
    # 2) Notch filter
    raw.notch_filter(freqs=[notch_freq], verbose=False)
    
    # 3) Re-reference to average
    raw.set_eeg_reference('average', projection=False)
    
    # 4) ICA artifact removal
    try:
        ica = mne.preprocessing.ICA(n_components=min(ica_n_components, raw.info['nchan'] - 1), random_state=42)
        ica.fit(raw, verbose=False)
        eog_chs = [ch for ch in ['Fp1', 'Fp2'] if ch in raw.ch_names]
        if eog_chs:
            eog_inds, _ = ica.find_bads_eog(raw, ch_name=eog_chs[0])
            ica.exclude = eog_inds
        ica.apply(raw)
    except Exception as e:
        print(f"[WARN] ICA failed for {sid}: {e}")
    
    # Save cleaned file
    save_path = os.path.join(output_folder, f"{sid}_cleaned.fif")
    raw.save(save_path, overwrite=True)
    print(f"[INFO] Saved cleaned EEG to {save_path}")

print("[INFO] Preprocessing complete!")
