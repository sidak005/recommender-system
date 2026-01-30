"""
Download MovieLens 25M dataset.
~25M ratings, 62K movies, 1995–2019. Extracts movies.csv and ratings.csv to data/.
"""
import os
import shutil
import urllib.request
import zipfile

DATA_DIR = "data"
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
EXTRACTED_SUBDIR = "ml-25m"


def download_movielens():
    os.makedirs(DATA_DIR, exist_ok=True)

    zip_path = os.path.join(DATA_DIR, "ml-25m.zip")
    print("Downloading MovieLens 25M (this may take a few minutes)...")
    urllib.request.urlretrieve(DATA_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(DATA_DIR)

    # Move movies.csv and ratings.csv from ml-25m/ to data/
    extracted_dir = os.path.join(DATA_DIR, EXTRACTED_SUBDIR)
    for name in ("movies.csv", "ratings.csv"):
        src = os.path.join(extracted_dir, name)
        dst = os.path.join(DATA_DIR, name)
        if os.path.isfile(src):
            shutil.move(src, dst)

    # Remove extracted dir and zip
    for f in os.listdir(extracted_dir):
        os.remove(os.path.join(extracted_dir, f))
    os.rmdir(extracted_dir)
    os.remove(zip_path)

    print(f"Dataset downloaded and extracted to {DATA_DIR}/")
    print("Files: movies.csv, ratings.csv")


if __name__ == "__main__":
    download_movielens()
