import os
from pathlib import Path
def download_dataset():
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    if (data_dir / "chest_xray").exists():
        print("Dataset already exists.")
        return
    import kaggle
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files('paultimothymooney/chest-xray-pneumonia', path=str(data_dir), unzip=True)
    print("Download complete.")
if __name__ == "__main__":
    download_dataset()
