# api/main.py

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
import pandas as pd
import joblib

from api.schemas import Customer
from src.predict import predict_new_customer

app = FastAPI(title="Bank Marketing Prediction API")
model = joblib.load(Path("models/bank_marketing_pipeline.joblib")) # you need to store the model in models folder

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(customer: Customer):
    try:
        customer_data = pd.DataFrame([customer.model_dump(by_alias=True)])
        prediction,probability = predict_new_customer(customer_data)
        probability = float(probability)
        #float(model.predict_proba(customer_data)[0, 1])
        # Illustrative threshold only.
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