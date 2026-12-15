# HousePrice AI

End-to-end Ames, Iowa house-sale-price regression project. The application trains a real scikit-learn model on Kaggle's **House Prices: Advanced Regression Techniques** dataset; it does not fabricate predictions or dataset records.

> **Important market limitation:** this dataset contains historical sales in Ames, Iowa (USD). It is an educational model and is not suitable for valuing homes in India or any other market without an appropriate local dataset and retraining.

## Quick start (macOS / Apple Silicon)

1. Download `train.csv`, `test.csv`, and `data_description.txt` from https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data after accepting the competition rules.
2. Put those files in `dataset/`.
3. From the project root run:
   ```bash
   chmod +x scripts/*.sh
   ./scripts/setup.sh
   ```
   Setup creates `.venv`, installs backend dependencies, trains and evaluates the model, then installs frontend packages.
4. Start the app:
   ```bash
   ./scripts/start.sh
   ```
   Frontend: http://localhost:5173 · API: http://localhost:8000 · Swagger: http://localhost:8000/docs

The dataset is not bundled because Kaggle requires account access and acceptance of competition rules. `scripts/download_dataset.sh` documents the Kaggle CLI route. No synthetic data is substituted.

## What it does

- Trains and compares Linear Regression, Ridge, Lasso, Random Forest and Gradient Boosting regressors.
- Uses a reproducible validation split and cross-validation; selects the model by validation RMSE.
- Handles missing values and categorical variables in a scikit-learn pipeline.
- Engineers total bathrooms, total square footage, house age, years since remodeling and garage capacity.
- Saves the complete fitted pipeline to `ml/artifacts/best_model.joblib`.
- Exposes real predictions through FastAPI and displays metrics/analytics in React.

## ML workflow

`ml/train.py` loads Kaggle's training data, drops `Id`, separates `SalePrice`, creates features, builds preprocessing pipelines, evaluates models and writes the selected pipeline and metadata. The target and post-sale fields are never part of the prediction form. Features such as `YrSold`, `MoSold`, `SaleCondition`, `SaleType`, `MiscVal`, `PoolArea`, `Fence`, `MiscFeature`, `GarageYrBlt`, `GarageFinish`, `GarageQual`, and `GarageCond` are excluded from inference to avoid relying on sale-time/post-sale context or obscure fields unavailable in the simplified form.

### Algorithms (beginner explanation)

- **Linear Regression:** fits a weighted linear relationship between input features and price.
- **Ridge:** linear regression with an L2 penalty to reduce overly large coefficients.
- **Lasso:** linear regression with an L1 penalty that can shrink some coefficients to zero.
- **Random Forest:** averages many decision trees trained on varied samples/features.
- **Gradient Boosting:** builds trees sequentially, each correcting errors made by earlier trees.

### Metrics

- **MAE:** average absolute prediction error in USD.
- **RMSE:** square-root mean squared error; penalizes large errors more strongly.
- **R²:** proportion of validation-target variance explained by the model.
- **CV RMSE:** average root-mean-square error across training folds.

## API

- `GET /api/health`
- `GET /api/model-info`
- `GET /api/model-metrics`
- `POST /api/predict`

`POST /api/predict` expects fields documented in Swagger. All estimates are model outputs, not guaranteed valuations.

## Folder map

- `dataset/`: user-downloaded Kaggle source files
- `ml/`: feature engineering, training, inference
- `ml/artifacts/`: generated fitted model and metadata (created after training)
- `backend/`: FastAPI application
- `frontend/`: Vite + React dashboard
- `reports/`: generated metrics and plots
- `tests/`: pytest API/model checks
- `scripts/`: setup, train, start and dataset download helpers

## Troubleshooting

- **Dataset missing:** download the three required Kaggle files and put them in `dataset/`.
- **Kaggle CLI:** install with `pip install kaggle`, configure your Kaggle API token in `~/.kaggle/kaggle.json`, and accept competition rules on the Kaggle page first.
- **Python:** Python 3.11 is recommended. On macOS use `python3.11`; Python 3.10+ should work.
- **Port busy:** stop the process using port 8000 or 5173, or change the relevant configuration.
- **CORS:** set `FRONTEND_ORIGIN` in the environment for deployment.

## Deployment

Backend is prepared for Render via `render.yaml`; frontend is prepared for Vercel via `frontend/vercel.json`. Deploy backend first, then set `VITE_API_URL` to its public URL in Vercel. Configure `FRONTEND_ORIGIN` on Render to the Vercel origin. Local usage requires no paid service.

## Limitations and future work

The source dataset is small, geographically narrow and historical. The training dataset contains sale records, not live listings. Model performance can vary by neighborhood and property type. Improve with recent, licensed local transaction data, temporal validation, calibrated uncertainty intervals, drift monitoring and stronger data governance.
