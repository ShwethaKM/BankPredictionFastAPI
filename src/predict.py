from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.validation import validate_customer_data
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "bank_marketing_pipeline.joblib"


def load_model():

    model = joblib.load(MODEL_PATH)
    return model

def predict_new_customer(new_customer):
    model = load_model()
    np.set_printoptions(suppress=True, precision=17)
    customer_df = validate_customer_data(new_customer)
    prediction = model.predict(customer_df)
    probability = model.predict_proba(customer_df)[0, 1]
    print(prediction)
    print(probability) 
    return prediction,probability