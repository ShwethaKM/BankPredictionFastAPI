from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.validation import validate_customer_data

def load_model():

    model = joblib.load(Path("models/bank_marketing_pipeline.joblib"))
    return model


def predict_new_customer(new_customer):
    model = load_model()
    # new_customer = pd.DataFrame([{
    #     'age': 56,
    #     'job': 'housemaid',
    #     'marital': 'married',
    #     'education': 'basic.4y',
    #     'default': 'no',
    #     'housing': 'no',
    #     'loan': 'no',
    #     'contact': 'telephone',
    #     'month': 'may',
    #     'day_of_week': 'mon',
    #     'campaign': 261,
    #     'pdays': 999,
    #     'previous': 0,
    #     'poutcome': 'nonexistent',
    #     'emp.var.rate': 1.1,
    #     'cons.price.idx': 93.994,
    #     'cons.conf.idx': -36.4,
    #     'euribor3m': 4.857,
    #     'nr.employed': 5191.0
    # }])
    np.set_printoptions(suppress=True, precision=17)
    customer_df = validate_customer_data(new_customer)
    prediction = model.predict(customer_df)
    probability = model.predict_proba(customer_df)[0, 1]
    #probability = model.predict_proba(customer_df)[:, 1]
    print(prediction)
    print(probability)    
    return prediction,probability