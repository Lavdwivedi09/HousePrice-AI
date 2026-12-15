import json, joblib, numpy as np
from pathlib import Path
from ml.preprocessing import prepare_frame
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/"ml/artifacts/best_model.joblib"
META=ROOT/"ml/artifacts/model_metadata.json"
def load_model():
    if not MODEL.exists(): raise FileNotFoundError("Trained model not found. Run: python -m ml.train")
    return joblib.load(MODEL)
def predict_one(model, payload):
    import pandas as pd
    frame=prepare_frame(pd.DataFrame([payload]))
    # Match the complete training schema; unprovided optional features are imputed by the fitted pipeline.
    if META.exists():
        schema=json.loads(META.read_text()).get("features", [])
        if schema: frame=frame.reindex(columns=schema)
    value=float(np.expm1(model.predict(frame)[0]))
    if not np.isfinite(value) or value<=0: raise ValueError("Model returned an invalid estimate.")
    return value
