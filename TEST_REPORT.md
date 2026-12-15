# Test report

## Checks executed in the packaging environment

- Python syntax compilation: **11 Python files passed**.
- Automated tests: **2 passed** (`tests/test_features.py`, `tests/test_api.py`).
- ZIP integrity: **passed**; required project files are present.
- Model training, real prediction, and frontend production build: **not executed**.

## Why model training was not executed

This environment has no outbound internet access and no Kaggle authentication/competition files. The official Ames dataset could not be downloaded. The project therefore does not contain a trained model artifact or invented metrics. Add the official Kaggle `train.csv` and run `./scripts/train.sh`; training then creates the fitted model and reports. Until training is complete, the API deliberately returns HTTP 503 rather than a mock prediction.

## Remaining local verification

After adding the dataset and running setup:
```bash
source .venv/bin/activate
pytest -q
python -m ml.train
cd frontend && npm install && npm run build
```
