Place the three public datasets here (or run `bash scripts/download_data.sh`):

- `fsdd/recordings/*.wav` — Free Spoken Digit Dataset, https://github.com/Jakobovski/free-spoken-digit-dataset
- `fm_train-images-idx3-ubyte.gz`, `fm_train-labels-idx1-ubyte.gz`, `fm_t10k-images-idx3-ubyte.gz`, `fm_t10k-labels-idx1-ubyte.gz` — Fashion-MNIST, https://github.com/zalandoresearch/fashion-mnist
- `UCI HAR Dataset/` — UCI Human Activity Recognition Using Smartphones, https://archive.ics.uci.edu/dataset/240

If the UCI download link in the script changes, download the dataset manually from the page above and unzip it here so that `data/UCI HAR Dataset/` exists. A different location can be used by setting the environment variable `BEACON_DATA`.
