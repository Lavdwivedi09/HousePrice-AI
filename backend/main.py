import json, os, time
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.schemas import HouseInput
from ml.predict import load_model, predict_one
ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title="HousePrice AI API",version="1.0.0",description="Ames, Iowa historical house-price regression estimates.")
origins=os.getenv("FRONTEND_ORIGIN","http://localhost:5173").split(",")
app.add_middleware(CORSMiddleware,allow_origins=origins,allow_credentials=True,allow_methods=["*"],allow_headers=["*"])
model=None
@app.on_event("startup")
def startup():
    global model
    try: model=load_model()
    except FileNotFoundError: model=None
@app.get("/api/health")
def health(): return {"status":"ok","model_loaded":model is not None}

@app.get("/api/model-info")
def model_info():
    p = ROOT / "ml/artifacts/model_metadata.json"

    if not p.exists():
        return {
            "trained": False,
            "message": "Train the model first"
        }

    data = json.loads(p.read_text())
    data["trained"] = model is not None

    return data

@app.get("/api/model-metrics")
def model_metrics():
    p=ROOT/"ml/artifacts/metrics.json"
    if not p.exists(): raise HTTPException(404,"Metrics unavailable; train model first.")
    return json.loads(p.read_text())
@app.post("/api/predict")
def predict(payload:HouseInput):
    if model is None: raise HTTPException(503,"Model not trained. Add Kaggle dataset and run python -m ml.train.")
    start=time.perf_counter()
    try: value=predict_one(model,payload.model_payload())
    except Exception as e: raise HTTPException(422,str(e))
    return {"predicted_price_usd":round(value,2),"currency":"USD","response_time_ms":round((time.perf_counter()-start)*1000,2),
            "disclaimer":"Educational estimate for historical Ames, Iowa sales; not a guaranteed valuation or an Indian property estimate.",
            "property":payload.model_payload()}
