
import pandas as pd


REQUIRED_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed"
]

TARGET_COLUMN = "y"

NUMERIC_COLUMNS = [
    "age",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed"
]


ALLOWED_CATEGORIES = {

    "job": [
        "admin.", "blue-collar", "entrepreneur", "housemaid",
        "management", "retired", "self-employed", "services",
        "student", "technician", "unemployed", "unknown"
    ],

    "marital": [
        "divorced", "married", "single", "unknown"
    ],

    "education": [
        "basic.4y", "basic.6y", "basic.9y",
        "high.school", "illiterate",
        "professional.course", "university.degree",
        "unknown"
    ],

    "default": ["yes", "no", "unknown"],

    "housing": ["yes", "no", "unknown"],

    "loan": ["yes", "no", "unknown"],

    "contact": ["cellular", "telephone"],

    "month": [
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec"
    ],

    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],

    "poutcome": ["failure", "nonexistent", "success"]
}


def validate_customer_data(data):

    df = pd.DataFrame(data).copy()

    if df.empty:
        raise ValueError("Customer data cannot be empty")

    # Check missing and unexpected columns
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    unexpected = set(df.columns) - set(REQUIRED_COLUMNS)

    if missing:
        raise ValueError(f"Columns are missing: {missing}")

    if unexpected:
        raise ValueError(f"Unexpected columns: {unexpected}")

    # Maintain the original dataset column order
    df = df[REQUIRED_COLUMNS]

    # Check missing values
    if df.isnull().any().any():
        raise ValueError("Customer data contains missing values")

    # Convert numeric columns
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    # Validate numeric ranges
    if (df["age"] <= 0).any():
        raise ValueError("Age must be greater than zero")

    if (df["duration"] < 0).any():
        raise ValueError("Duration cannot be negative")

    if (df["campaign"] < 1).any():
        raise ValueError("Campaign must be at least 1")

    if (df["pdays"] < 0).any():
        raise ValueError("Pdays cannot be negative")

    if (df["previous"] < 0).any():
        raise ValueError("Previous cannot be negative")

    # Validate categorical columns
    for col, allowed_values in ALLOWED_CATEGORIES.items():

        df[col] = df[col].astype(str).str.strip().str.lower()

        invalid = set(df[col].unique()) - set(allowed_values)

        if invalid:
            raise ValueError(
                f"Invalid values in {col}: {invalid}"
            )

    return df

def validate_columns(data, expected_columns):
    """Check missing and unexpected columns."""

    missing = set(expected_columns) - set(data.columns)
    extra = set(data.columns) - set(expected_columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if extra:
        raise ValueError(f"Unexpected columns: {sorted(extra)}")


def validate_training_data(data):
    """
    Validate Bank Additional training dataset.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Training data must be a DataFrame.")

    if data.empty:
        raise ValueError("Training dataset is empty.")

    expected_columns = REQUIRED_COLUMNS + [TARGET_COLUMN]

    validate_columns(data, expected_columns)

    # Check target column
    if data[TARGET_COLUMN].isna().any():
        raise ValueError("Target column contains missing values.")

    invalid_targets = (
        set(data[TARGET_COLUMN].unique()) - {"yes", "no"}
    )

    if invalid_targets:
        raise ValueError(
            f"Invalid target values: {invalid_targets}"
        )

    # Validate features
    validate_customer_data(data[REQUIRED_COLUMNS])

    print("Training data validation successful.")

    return data