
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

# Official MovieLens-100K download URL
DATA_URL = (
    "https://files.grouplens.org/datasets/"
    "movielens/ml-100k.zip"
)

# Determine project root automatically
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = DATA_DIR / "ml-100k"
ZIP_PATH = DATA_DIR / "ml-100k.zip"


def download_movielens():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Avoid downloading again if the required files exist
    required_files = ["u.data", "u1.base", "u1.test"]

    if not all((DATASET_DIR / f).exists()
               for f in required_files):

        print("Downloading MovieLens-100K...")

        if not ZIP_PATH.exists():
            try:
                urlretrieve(DATA_URL, ZIP_PATH)
            except Exception as exc:
                ZIP_PATH.unlink(missing_ok=True)
                raise RuntimeError(
                    "Download failed. Download ml-100k.zip from " + DATA_URL +
                    " and place it in data/, then rerun this script."
                ) from exc

        print("Extracting dataset...")

        with ZipFile(ZIP_PATH, "r") as zip_file:
            # Check archive paths before extraction
            for name in zip_file.namelist():
                parts = Path(name).parts
                if (not parts or parts[0] != "ml-100k"
                        or ".." in parts or Path(name).is_absolute()):
                    raise ValueError("Unexpected archive path")

            zip_file.extractall(DATA_DIR)

    # Verify the dataset
    ratings_file = DATASET_DIR / "u.data"

    with ratings_file.open("r", encoding="utf-8") as f:
        num_ratings = sum(1 for line in f if line.strip())

    if num_ratings != 100000:
        raise ValueError(
            f"Expected 100000 ratings, got {num_ratings}"
        )

    print("\nDataset ready!")
    print("Location:", DATASET_DIR)
    print("Total ratings:", num_ratings)
    print("Training file:", DATASET_DIR / "u1.base")
    print("Testing file:", DATASET_DIR / "u1.test")


if __name__ == "__main__":
    download_movielens()
