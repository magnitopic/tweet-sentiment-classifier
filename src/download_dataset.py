import os
import kagglehub
import glob
import shutil

# Download latest version
path = kagglehub.dataset_download("tusharpaul2001/brand-sentiment-analysis-dataset")

dest_dir = os.path.join(os.getcwd(), "data")
os.makedirs(dest_dir, exist_ok=True)

for csv_file in glob.glob(os.path.join(path, "*.csv")):
    full_dest_path = os.path.join(dest_dir, os.path.basename(csv_file))
    print(f"Copying {os.path.basename(csv_file)} to {full_dest_path}")
    shutil.copy(csv_file, full_dest_path)
print("Dataset downloaded and copied to data/ folder.")
