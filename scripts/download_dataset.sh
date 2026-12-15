#!/bin/bash
set -e
cd "$(dirname "$0")/.."
echo "Before proceeding: sign in to Kaggle, open the competition page, and accept its rules."
echo "Configure Kaggle CLI credentials at ~/.kaggle/kaggle.json (chmod 600)."
python3 -m pip install kaggle
kaggle competitions download -c house-prices-advanced-regression-techniques -p dataset
unzip -o dataset/house-prices-advanced-regression-techniques.zip -d dataset
echo "Dataset files downloaded. Run ./scripts/train.sh"
