from typing import Dict, List

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_COL = "customer_satisfaction"

ID_COLS = ["customer_id", "order_id"]
DROP_COLS = ["order_date", "order_time", "store_id"]


def load_and_feature_engineer(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["order_hour"] = pd.to_datetime(df["order_time"], format="%H:%M", errors="coerce").dt.hour
    df["month"] = df["order_date"].dt.month
    df["is_weekend"] = df["day_of_week"].isin(["Sat", "Sun"])

    return df


def build_features(df: pd.DataFrame) -> Dict[str, object]:
    X = df.drop(columns=ID_COLS + DROP_COLS + [TARGET_COL])
    y = df[TARGET_COL].astype(float).copy()

    categorical_cols = X.select_dtypes(include=["object", "bool", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()

    return {
        "X": X,
        "y": y,
        "feature_cols": X.columns.tolist(),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
    }


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric_cols),
            ("cat", cat_pipeline, categorical_cols),
        ]
    )


def default_input_values(X: pd.DataFrame) -> Dict[str, object]:
    defaults = {}
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            defaults[col] = float(X[col].median())
        else:
            mode = X[col].mode(dropna=True)
            defaults[col] = mode.iloc[0] if not mode.empty else X[col].iloc[0]
    return defaults
