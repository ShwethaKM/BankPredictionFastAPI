from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocessing import build_pipeline
from src.evaluate import cross_validate_model, evaluate_model
from src.validation import validate_training_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"

#Load data
data = pd.read_csv(DATA_PATH,sep=';')

#Validate data
data = validate_training_data(data)

#Separate features and Target
X = data.drop(columns=['y'])

y = data['y'].map({'no': 0, 'yes': 1})

# stratify=y: maintains approximately the same target-class distribution in both training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#assert X_train.shape[0] == y_train.shape[0]

#Build Imbalanced-learn pipeline
pipeline = build_pipeline(X_train)

#Perform Cross-validation on the 80% training data
cv_results = cross_validate_model(
    pipeline,
    X_train,
    y_train
)

# Fit pipeline on 80% training data
pipeline.fit(X_train, y_train)

# Save the model
joblib.dump(pipeline, Path("models/bank_marketing_pipeline.joblib"))

#evaluate the model on 20% test data
evaluated_model = evaluate_model(
    pipeline,
    X_test,
    y_test
)