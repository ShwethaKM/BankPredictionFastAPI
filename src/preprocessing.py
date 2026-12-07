
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder
)
from sklearn.linear_model import LogisticRegression

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC
from sklearn.model_selection import train_test_split
from pathlib import Path

# BankAdditionalPreprocessing transformer
class BankAdditionalPreprocessor(BaseEstimator, TransformerMixin):

    def __init__(self, drop_cols=None, impute_unknown=True):
        self.drop_cols = drop_cols
        self.impute_unknown = impute_unknown

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Handle pdays sentinel value
        if "pdays" in X.columns:

            X["was_contacted_before"] = np.where(
                X["pdays"].isna(),
                np.nan,
                (X["pdays"] != 999).astype(int)
            )

            X["pdays"] = X["pdays"].replace(999, 0)

        # Replace unknown with NaN
        if self.impute_unknown:
            X = X.replace("unknown", np.nan)

        # Drop unwanted columns
        if self.drop_cols:
            X = X.drop(
                columns=self.drop_cols,
                errors="ignore"
            )

        # Consolidate education categories
        if "education" in X.columns:

            X["education"] = X["education"].replace({
                "basic.4y": "Basic",
                "basic.6y": "Basic",
                "basic.9y": "Basic"
            })
        return X    
    
    def get_num_cat_columns(self,X):
        X_train_cleanedData = self.transform(X)

        cat_cols = X_train_cleanedData.select_dtypes(
            include=['object']
        ).columns.tolist()

        num_cols = X_train_cleanedData.select_dtypes(
            include=np.number
        ).columns.tolist()

        print("Categorical columns:", cat_cols)
        print("Numerical columns:", num_cols)

        return num_cols,cat_cols
 
        


# Build complete pipeline

def build_pipeline(X_train):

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

    pipeline = ImbPipeline([
        ('clean', cleanedData),

        ('preprocess', pre_smote_col_Transformer),

        ('smote', SMOTENC(
            categorical_features=cat_indices,
            sampling_strategy=0.15 / 0.85,
            random_state=42
        )),

        ('encoder', ColumnTransformer([
        ('num', 'passthrough', list(range(numofnumericalcols))),

        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_indices)
        ], remainder='drop')),
        
        ('classifier', LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

    return pipeline