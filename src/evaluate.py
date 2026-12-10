from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score

from sklearn.model_selection import cross_validate, StratifiedKFold

from sklearn.calibration import calibration_curve

from sklearn.metrics import brier_score_loss,log_loss

import matplotlib.pyplot as plt
import numpy as np

def cross_validate_model(pipeline, X_train, y_train):

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    scores = cross_validate(pipeline, X_train, y_train,
        cv=cv,
        scoring=[
            'accuracy',
            'precision',
            'recall',
            'f1',
            'roc_auc',
            'average_precision'
        ],
        n_jobs=-1
    )

    for metric in ['test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'test_roc_auc','test_average_precision']:
        print(metric, scores[metric].mean(), scores[metric].std())



def evaluate_model(pipeline,X_test,y_test):

    y_pred = pipeline.predict(X_test)

    # Get probability estimates
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("Accuracy:", accuracy_score(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nROC-AUC Score:")
    print(roc_auc_score(y_test, y_proba))

def expected_calibration_error(y_true,y_probability,n_bins=10):
    """  Calculate ECE """

    y_true = np.asarray(y_true)
    y_probability = np.asarray(y_probability)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (
                (y_probability >= bin_edges[i])
                & (y_probability <= bin_edges[i + 1])
            )
        else:
            mask = (
                (y_probability >= bin_edges[i])
                & (y_probability < bin_edges[i + 1])
            )

        if np.any(mask):
            accuracy = np.mean(y_true[mask])
            confidence = np.mean(y_probability[mask])
            bin_weight = np.mean(mask)

            ece += bin_weight * abs(accuracy - confidence)

    return ece


def evaluate_calibration(model,X_test,y_test,model_name="Model"):

    """Evaluate probability calibration on untouched test data."""

    y_probability = model.predict_proba(X_test)[:, 1]

    # Brier Score
    brier = brier_score_loss(
        y_test,
        y_probability
    )

    # Log Loss
    logloss = log_loss(
        y_test,
        y_probability,
        labels=[0, 1]
    )

    # Expected Calibration Error
    ece = expected_calibration_error(
        y_test,
        y_probability,
        n_bins=10
    )

    print(f"\n{model_name} Calibration Results")
    print("--------------------------------")
    print(f"Brier Score: {brier:.4f}")
    print(f"Log Loss: {logloss:.4f}")
    print(f"ECE: {ece:.4f}")

    return {
        "brier_score": brier,
        "log_loss": logloss,
        "ece": ece
    }


def plot_calibration_curve(
    models,
    X_test,
    y_test,
    n_bins=10
):
    """
    Plot reliability diagrams for one or more models.
    """

    plt.figure(figsize=(8, 6))

    # Perfect calibration reference line
    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    for name, model in models.items():

        y_probability = model.predict_proba(X_test)[:, 1]

        fraction_positive, mean_predicted = calibration_curve(
            y_test,
            y_probability,
            n_bins=n_bins,
            strategy="uniform"
        )

        plt.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            label=name
        )

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positive observations")
    plt.title("Probability Calibration Curve")
    plt.legend()
    plt.grid(True)
    plt.show()