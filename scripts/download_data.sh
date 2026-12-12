#!/usr/bin/env bash
# Downloads the three public datasets into ./data
set -e
cd "$(dirname "$0")/../data"
git clone --depth 1 https://github.com/Jakobovski/free-spoken-digit-dataset.git fsdd
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl -L -o "fm_$f" "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/$f"
done
curl -L -o har.zip "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
python3 - <<'PY'
import zipfile, os
z = zipfile.ZipFile('har.zip')
inner = [n for n in z.namelist() if n.endswith('.zip')]
if inner:                      # the UCI archive wraps "UCI HAR Dataset.zip"
    z.extract(inner[0], '.'); zipfile.ZipFile(inner[0]).extractall('.'); os.remove(inner[0])
else:
    z.extractall('.')
PY
rm -f har.zip
echo "Data ready in $(pwd)"
