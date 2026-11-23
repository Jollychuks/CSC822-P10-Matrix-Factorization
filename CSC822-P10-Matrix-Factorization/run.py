"""One-command dataset download and experiment. See README for setup."""
from scripts.download_data import download_movielens
from experiments.compare_models import main

if __name__ == "__main__":
    download_movielens()
    main()
