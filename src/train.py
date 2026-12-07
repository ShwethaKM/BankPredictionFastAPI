from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocessing import build_pipeline
from src.evaluate import evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"

data = pd.read_csv(DATA_PATH,sep=';')

X = data.drop(columns=['y'])

y = data['y'].map({'no': 0, 'yes': 1})

# stratify=y: maintains approximately the same target-class distribution in both training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#assert X_train.shape[0] == y_train.shape[0]

pipeline = build_pipeline(X_train)

# Train the complete pipeline
pipeline.fit(X_train, y_train)

# Save the model
joblib.dump(pipeline, Path("models/bank_marketing_pipeline.joblib"))

#evaluate the model
evaluated_model = evaluate_model(
    pipeline,
    X_test,
    y_test
)