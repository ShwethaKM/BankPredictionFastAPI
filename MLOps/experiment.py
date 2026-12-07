from pathlib import Path

from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from imblearn.pipeline import Pipeline as ImbPipeline
from src.preprocessing import BankAdditionalPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank-full.csv"

data = pd.read_csv(DATA_PATH,sep=';')

X = data.drop(columns=['y'])

y = data['y'].map({'no': 0, 'yes': 1})

# stratify=y: maintains approximately the same target-class distribution in both training and testing datasets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


mlflow.set_experiment("Bank-Marketing-Classification")

def run_experiment(
    experiment_name,
    pipeline,
    X_train,
    y_train,
    X_test,
    y_test,
    params=None):

    with mlflow.start_run(run_name=experiment_name):

        # Train model
        pipeline.fit(X_train, y_train)

        # Predictions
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

        # Log parameters
        mlflow.log_params(params or {})

        # Log evaluation metrics
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "pr_auc" : pr_auc
        })

        # Log trained model
        mlflow.sklearn.log_model(
            sk_model= pipeline,
            #artifact_path="model",
            name="bank_marketing_pipeline",
            serialization_format="cloudpickle"
        )

        print(f"Experiment: {experiment_name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"Average Precesion Score: {pr_auc:.4f}")

#build pipeline for experiment
def build_experiment_pipeline(X_train,sampling=None,class_weight=None):

    # Numerical pipeline
    num_pipeline = Pipeline([('imputer', SimpleImputer(strategy='median')), 
                            ('scaler', StandardScaler())])

    # Categorical pipeline
    cat_pipeline = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                    ('ordinal', OrdinalEncoder(
                        handle_unknown='use_encoded_value',
                        unknown_value=-1))                              
                    ])

    cleanedData = BankAdditionalPreprocessor(
            drop_cols=['duration'],
            impute_unknown=True
        )

    num_cols, cat_cols = cleanedData.get_num_cat_columns(X_train)

    pre_smote_col_Transformer = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ], remainder='drop',
    sparse_threshold=0)

    numofnumericalcols = len(num_cols)
    numberofcatcols = len(cat_cols)

    cat_indices = list(range(numofnumericalcols, numofnumericalcols + numberofcatcols))

    #Select sampling method
    if sampling == "smote":

        sampler = SMOTE(
            sampling_strategy="auto",
            random_state=42
        )

    elif sampling == "smotenc":

        sampler = SMOTENC(
            categorical_features=cat_indices,
            sampling_strategy=0.15 / 0.85,
            random_state=42
        )

    else:
        sampler = "passthrough"


    pipeline = ImbPipeline([
        ('clean', cleanedData),

        ('preprocess', pre_smote_col_Transformer),

        ('sampler', sampler),

        ('encoder', ColumnTransformer([
        ('num', 'passthrough', list(range(numofnumericalcols))),

        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_indices)
        ], remainder='drop')),
        
        ('classifier', LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=42
        ))
    ])

    return pipeline    

    # cleaner = BankAdditionalPreprocessor(
    #     drop_cols=["duration"],
    #     impute_unknown=True
    # )

    # # Identify feature types after cleaning
    # X_clean = cleaner.transform(X_train)

    # num_cols = X_clean.select_dtypes(
    #     include=np.number
    # ).columns.tolist()

    # cat_cols = X_clean.select_dtypes(
    #     include=["object", "category"]
    # ).columns.tolist()

    # # Numerical preprocessing
    # num_pipeline = Pipeline([
    #     ("imputer", SimpleImputer(strategy="median")),
    #     ("scaler", StandardScaler())
    # ])

    # # Categorical preprocessing
    # cat_pipeline = Pipeline([
    #     ("imputer", SimpleImputer(strategy="most_frequent")),
    #     ("ordinal", OrdinalEncoder(
    #         handle_unknown="use_encoded_value",
    #         unknown_value=-1
    #     ))
    # ])

    # preprocess = ColumnTransformer([
    #     ("num", num_pipeline, num_cols),
    #     ("cat", cat_pipeline, cat_cols)
    # ], remainder="drop")

    # n_num = len(num_cols)
    # n_cat = len(cat_cols)

    # cat_indices = list(range(n_num, n_num + n_cat))

    # # Select sampling method
    # if sampling == "smote":

    #     sampler = SMOTE(
    #         sampling_strategy="auto",
    #         random_state=42
    #     )

    # elif sampling == "smotenc":

    #     sampler = SMOTENC(
    #         categorical_features=cat_indices,
    #         sampling_strategy=0.15 / 0.85,
    #         random_state=42
    #     )

    # else:
    #     sampler = "passthrough"

    # # One-hot encode categorical features after sampling
    # encoder = ColumnTransformer([
    #     ("num", "passthrough", list(range(n_num))),
    #     ("cat", OneHotEncoder(
    #         handle_unknown="ignore"
    #     ), cat_indices)
    # ])

    # classifier = LogisticRegression(
    #     max_iter=1000,
    #     class_weight=class_weight,
    #     random_state=42
    # )

    # pipeline = ImbPipeline([
    #     ("clean", cleaner),
    #     ("preprocess", preprocess),
    #     ("sampler", sampler),
    #     ("encoder", encoder),
    #     ("classifier", classifier)
    # ])

    # return pipeline
run_experiment("LogisticRegression",
            build_experiment_pipeline(X_train,sampling=None,class_weight=None),
            X_train,
            y_train,
            X_test,
            y_test,
            params=({
                "model": "LogisticRegression",
                "sampler": "SMOTENC",
                "sampling_strategy": 0.15 / 0.85,
                "max_iter": 2000,
                "threshold": 0.5
            })   
            )
