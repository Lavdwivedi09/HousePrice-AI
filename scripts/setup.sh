#!/bin/bash
set -e
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3}
$PYTHON -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
if [ ! -f dataset/train.csv ]; then
  echo "Kaggle dataset missing. See dataset/DATASET_SOURCE.md; download files into dataset/."
  echo "After download, run: source .venv/bin/activate && python -m ml.train"
else
  python -m ml.train
fi
cd frontend
npm install
cd ..
echo "Setup complete. Run ./scripts/start.sh"
