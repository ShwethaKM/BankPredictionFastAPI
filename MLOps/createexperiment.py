
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from MLOps.experiment import build_experiment_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
     PROJECT_ROOT / "data" / "raw" / "bank-full.csv"
 )

MODEL_PATH = (
    PROJECT_ROOT / "models" / "bank_marketing_pipeline.joblib"
)

def evaluate_model(pipeline, X_test, y_test):

    predictions = pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    # Calculate ROC-AUC
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, probabilities)
        pr_auc = average_precision_score(y_test, probabilities)

    else:
        roc_auc = 0.0
        pr_auc = 0.0

    metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc
        }

    return metrics
   

def run_experiment(
    name,
    X_train,
    y_train,
    X_val,
    y_val,
    sampling=None,
    class_weight=None
):

    with mlflow.start_run(run_name=name):

        pipeline = build_experiment_pipeline(
            X_train,
            sampling=sampling,
            class_weight=class_weight
        )

        # Train
        pipeline.fit(X_train, y_train)

        # Validate
        metrics = evaluate_model(
            pipeline,
            X_val,
            y_val
        )

        # Log parameters
        mlflow.log_params({
            "model": "LogisticRegression",
            "sampling": sampling or "none",
            "class_weight": class_weight or "none",
            "max_iter": 1000,
            "random_state": 42
        })

        # Log validation metrics
        mlflow.log_metrics({
            f"val_{key}": value
            for key, value in metrics.items()
        })

        # Log model artifact
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            skops_trusted_types=[
                "imblearn.pipeline.Pipeline",
                "numpy.dtype",
                "src.preprocessing.BankAdditionalPreprocessor",
                "imblearn.over_sampling._smote.base.SMOTE",
                "imblearn.over_sampling._smote.base.SMOTENC",
                "scipy.sparse._csr.csr_matrix"
    ]
        )

        print(f"\n{name}")
        print(metrics)

        return pipeline, metrics

def main():

    PROJECT_ROOT = Path(__file__).resolve().parents[1]

    DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"

    # Load data
    data = pd.read_csv(DATA_PATH,sep=';')

    X = data.drop(columns=['y'])

    y = data['y'].map({'no': 0, 'yes': 1})

    # First split: 80% development, 20% final test
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Second split: 60% train, 20% validation overall
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=42,
        stratify=y_dev
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Bank-Marketing-Classification")

    experiments = [
        {
            "name": "LR-No-Sampling",
            "sampling": None,
            "class_weight": None
        },
        {
            "name": "LR-Class-Weights",
            "sampling": None,
            "class_weight": "balanced"
        },
        {
            "name": "LR-SMOTE",
            "sampling": "smote",
            "class_weight": None
        },
        {
            "name": "LR-SMOTENC",
            "sampling": "smotenc",
            "class_weight": None
        }
    ]

    results = []

    # Run four experiments
    for config in experiments:

        model, metrics = run_experiment(
            name=config["name"],
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            sampling=config["sampling"],
            class_weight=config["class_weight"]
        )

        results.append({
            "name": config["name"],
            "model": model,
            "metrics": metrics,
            "config": config
        })

    # Compare validation PR-AUC
    best_result = max(
        results,
        key=lambda result: result["metrics"]["pr_auc"]
    )

    print("\nBest experiment:", best_result["name"])

    # Refit selected configuration on train + validation
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])

    best_config = best_result["config"]

    final_model = build_experiment_pipeline(
        X_train_val,
        sampling=best_config["sampling"],
        class_weight=best_config["class_weight"]
    )

    final_model.fit(X_train_val, y_train_val)

    # Evaluate only once on final test set
    test_metrics = evaluate_model(
        final_model,
        X_test,
        y_test
    )

    print("\nFinal test metrics:")
    print(test_metrics)

    y_test_pred = final_model.predict(X_test)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred))

    # Log final test metrics in a separate MLflow run
    with mlflow.start_run(run_name="Final-Selected-Model-Test"):

        mlflow.log_param(
            "selected_experiment",
            best_result["name"]
        )

        mlflow.log_metrics({
            f"test_{key}": value
            for key, value in test_metrics.items()
        })

        mlflow.sklearn.log_model(
            sk_model=final_model,
            artifact_path="model",
            skops_trusted_types=[
                "imblearn.pipeline.Pipeline",
                "numpy.dtype",
                "src.preprocessing.BankAdditionalPreprocessor",
                "imblearn.over_sampling._smote.base.SMOTE",
                "imblearn.over_sampling._smote.base.SMOTENC",
                "scipy.sparse._csr.csr_matrix"
        ]            
        )

    # Save final model for FastAPI
    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(final_model, MODEL_PATH)

    print("\nFinal model saved:", MODEL_PATH)

    # Display validation comparison
    comparison = pd.DataFrame([
        {
            "experiment": result["name"],
            **result["metrics"]
        }
        for result in results
    ])

    print("\nValidation comparison:")
    print(comparison.to_string(index=False))

if __name__ == "__main__":
    main()