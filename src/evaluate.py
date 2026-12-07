from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score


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