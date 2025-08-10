import mne
import pandas as pd
import os

input_folder = r"D:\ADHD\cleaned_data"
output_csv = "cleaned_eeg.csv"

all_data = []

for file in os.listdir(input_folder):
    if file.endswith(".fif"):
        file_path = os.path.join(input_folder, file)
        print(f"[INFO] Loading {file_path}")
        raw = mne.io.read_raw_fif(file_path, preload=True)
        data, times = raw.get_data(return_times=True)
        df = pd.DataFrame(data.T, columns=raw.ch_names)
        all_data.append(df)

# Combine all subjects into one CSV
combined_df = pd.concat(all_data, ignore_index=True)
combined_df.to_csv(output_csv, index=False)
print(f"[INFO] Saved combined CSV to {output_csv}")
