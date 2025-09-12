import mne
import pandas as pd
import os

# ===== USER SETTINGS =====
input_folder = r"D:\San-programming\IM-OT0027\cleaned_data"  # folder with .fif files
output_csv = "cleaned_eeg.csv"

# Map subject ID to Class (update with your actual data)
id_to_class = {
    "v107": "Control",
    "v108": "ADHD",
    "v109": "Control",
    # add all your subjects here
}

all_data = []

# ===== Process each .fif file =====
for file in os.listdir(input_folder):
    if file.endswith(".fif"):
        file_path = os.path.join(input_folder, file)
        print(f"[INFO] Loading {file_path} for subject {file.split('_')[0]}")
        
        # Load raw EEG
        raw = mne.io.read_raw_fif(file_path, preload=True, verbose=False)
        
        # Get data
        data, times = raw.get_data(return_times=True)
        df = pd.DataFrame(data.T, columns=raw.ch_names)
        
        # Extract subject ID from filename
        subject_id = file.split("_")[0]  # e.g., "v107"
        df["Subject"] = subject_id
        
        # Add Class column based on subject
        df["Class"] = id_to_class.get(subject_id, "Unknown")
        
        all_data.append(df)

# ===== Combine all subjects and save CSV =====
combined_df = pd.concat(all_data, ignore_index=True)
combined_df.to_csv(output_csv, index=False)
print(f"[INFO] Saved combined CSV to {output_csv}")
