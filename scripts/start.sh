#!/bin/bash
set -e
cd "$(dirname "$0")/.."
if [ ! -d .venv ]; then echo "Run ./scripts/setup.sh first"; exit 1; fi
source .venv/bin/activate
if [ ! -f ml/artifacts/best_model.joblib ]; then echo "Model artifact missing. Add Kaggle dataset and run ./scripts/train.sh"; exit 1; fi
(uvicorn backend.main:app --host 0.0.0.0 --port 8000) &
API_PID=$!
trap 'kill $API_PID 2>/dev/null || true' EXIT INT TERM
cd frontend
npm run dev
