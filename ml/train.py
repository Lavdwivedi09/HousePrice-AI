import json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from ml.preprocessing import prepare_frame, make_preprocessor

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"dataset/train.csv"; ART=ROOT/"ml/artifacts"; REPORT=ROOT/"reports"
def main():
    if not DATA.exists(): raise SystemExit("dataset/train.csv missing. Download the official Kaggle dataset; see dataset/DATASET_SOURCE.md.")
    df=pd.read_csv(DATA)
    if "SalePrice" not in df: raise SystemExit("train.csv must contain SalePrice.")
    y=np.log1p(df["SalePrice"].astype(float))
    X=prepare_frame(df.drop(columns=["SalePrice"]))
    Xtr,Xv,ytr,yv=train_test_split(X,y,test_size=.2,random_state=42)
    models={
      "Linear Regression":LinearRegression(),
      "Ridge":Ridge(alpha=10.0),
      "Lasso":Lasso(alpha=.0005,max_iter=10000),
      "Random Forest":RandomForestRegressor(n_estimators=220,min_samples_leaf=2,max_features=.8,n_jobs=-1,random_state=42),
      "Gradient Boosting":GradientBoostingRegressor(n_estimators=250,learning_rate=.04,max_depth=2,loss="huber",random_state=42)
    }
    # Tune the tree ensemble on training data only; validation rows remain held out.
    forest_pipe=Pipeline([("prep",make_preprocessor(Xtr)),("model",RandomForestRegressor(random_state=42,n_jobs=-1))])
    search=RandomizedSearchCV(
        forest_pipe,
        {"model__n_estimators":[160,220,300], "model__max_depth":[None,12,20],
         "model__min_samples_leaf":[1,2,3], "model__max_features":[0.6,0.8,1.0]},
        n_iter=5, cv=3, scoring="neg_root_mean_squared_error", random_state=42, n_jobs=1
    )
    search.fit(Xtr,ytr)
    models["Random Forest (tuned)"] = search.best_estimator_.named_steps["model"]
    rows=[]; fitted={}
    for name,est in models.items():
        pipe=Pipeline([("prep",make_preprocessor(Xtr)),("model",est)])
        cv=-cross_val_score(pipe,Xtr,ytr,cv=5,scoring="neg_root_mean_squared_error",n_jobs=1)
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xv)
        actual=np.expm1(yv); predicted=np.maximum(0,np.expm1(pred))
        row={"model":name,"MAE":float(mean_absolute_error(actual,predicted)),
             "RMSE":float(mean_squared_error(actual,predicted)**.5),"R2":float(r2_score(actual,predicted)),
             "CV_RMSE_log_mean":float(cv.mean()),"CV_RMSE_log_std":float(cv.std())}
        rows.append(row); fitted[name]=pipe
    results=pd.DataFrame(rows).sort_values("RMSE")
    best_name=str(results.iloc[0]["model"])
    # Fit selected estimator on all labeled training rows; keep preprocessing inside the persisted pipeline.
    best=fitted[best_name]
    best.fit(X,y)
    ART.mkdir(parents=True,exist_ok=True); REPORT.mkdir(parents=True,exist_ok=True)
    joblib.dump(best,ART/"best_model.joblib")
    results.to_csv(REPORT/"model_comparison.csv",index=False)
    metrics={"selected_model":best_name,"validation":results.iloc[0].to_dict(),"models":rows}
    (ART/"metrics.json").write_text(json.dumps(metrics,indent=2))
    metadata={"model_name":best_name,"target_transform":"log1p(SalePrice)","training_rows":len(df),
              "feature_count":X.shape[1],"dataset":"Kaggle Ames Housing","training_date":pd.Timestamp.utcnow().isoformat(),
              "market":"Ames, Iowa, USA","currency":"USD","features":X.columns.tolist()}
    (ART/"model_metadata.json").write_text(json.dumps(metadata,indent=2))
    # Persist held-out predictions for transparent analytics.
    pd.DataFrame({"actual_usd":np.expm1(yv),"predicted_usd":np.maximum(0,np.expm1(best.predict(Xv))) }).to_csv(REPORT/"validation_predictions.csv",index=False)
    print(f"Selected {best_name}; validation RMSE ${results.iloc[0]['RMSE']:,.0f}")
if __name__=="__main__": main()
