import os
import shutil
import kagglehub

def download_and_setup_data():
    print("Downloading dataset from Kaggle...")
    cache_path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
    print(f"Dataset downloaded to cache: {cache_path}")

    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(data_dir, exist_ok=True)

    source_file = os.path.join(cache_path, "creditcard.csv")
    destination_file = os.path.join(data_dir, "creditcard.csv")

    if os.path.exists(source_file):
        shutil.copy2(source_file, destination_file)
        print(f"Success! Data copied to project folder: {destination_file}")
    else:
        print("Error: creditcard.csv not found in the downloaded files.")


if __name__ == "__main__":
    download_and_setup_data()