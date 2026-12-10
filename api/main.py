# api/main.py

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
import pandas as pd
import joblib

from api.schemas import Customer
from src.predict import predict_new_customer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "bank_marketing_pipeline.joblib"

app = FastAPI(title="Bank Marketing Prediction API")
model = joblib.load(MODEL_PATH) # you need to store the model in models folder

@app.get("/")
def home():
    return {
        "message": "Welcome to Bank Marketing Prediction API"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(customer: Customer):
    try:
        customer_data = pd.DataFrame([customer.model_dump(by_alias=True)])
        prediction,probability = predict_new_customer(customer_data)
        probability = float(probability)
        threshold = 0.30
        prediction = int(probability >= threshold)
        return {
            "prediction": prediction,
            "subscription_probability": probability,
            "threshold": threshold,
            "message": (
                "Potential subscriber"
                if prediction == 1
                else "Low subscription likelihood"
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )