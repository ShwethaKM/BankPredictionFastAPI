from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score

from sklearn.model_selection import cross_validate, StratifiedKFold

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