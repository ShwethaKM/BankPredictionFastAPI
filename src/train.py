from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocessing import build_pipeline
from src.validation import validate_training_data
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from src.evaluate import evaluate_calibration,plot_calibration_curve,cross_validate_model,evaluate_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "bank_marketing_pipeline.joblib"

#Load data
data = pd.read_csv(DATA_PATH,sep=';')

#Validate data
data = validate_training_data(data)

#Separate features and Target
X = data.drop(columns=['y'])

y = data['y'].map({'no': 0, 'yes': 1})

# stratify=y: maintains approximately the same target-class distribution in both training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#Build Imbalanced-learn pipeline
pipeline = build_pipeline(X_train)

#Perform Cross-validation on the 80% training data
cross_validate_model(pipeline,X_train,y_train)

# Fit pipeline on 80% training data
pipeline.fit(X_train, y_train)

#Perform cross validation for calibrated model
caliberation_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Build calibrated model
calibrated_model = CalibratedClassifierCV(
    estimator=build_pipeline(X_train),
    method="sigmoid",
    cv = caliberation_cv
 )

#Fit caliberated model
calibrated_model.fit(X_train,y_train)

# Compare calibration on the test set
uncalibrated_results = evaluate_calibration(
    pipeline,
    X_test,
    y_test,
    model_name="Uncalibrated"
)

# Compare calibration on the test set
calibrated_results = evaluate_calibration(
    calibrated_model,
    X_test,
    y_test,
    model_name="Calibrated"
)

# Plot calibration curves
plot_calibration_curve(
    {
        "Uncalibrated": pipeline,
        "Calibrated": calibrated_model
    },
    X_test,
    y_test
)

#evaluate the caliberted model on 20% test data
evaluated_model = evaluate_model(
    calibrated_model,
    X_test,
    y_test
)

# Save the caliberated model
joblib.dump(calibrated_model, MODEL_PATH)
#joblib.dump(pipeline, Path("models/bank_marketing_pipeline.joblib"))

#evaluate the model on 20% test data
#evaluated_model = evaluate_model(
#    pipeline,
#    X_test,
#    y_test
#)