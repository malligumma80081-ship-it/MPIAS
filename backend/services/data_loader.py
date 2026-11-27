
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from backend.services.preprocessing import (
    clean_features,
    fit_preprocessor,
    transform_features,
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    BASE_DIR
    / "datasets"
    / "tabular"
    / "diabetes.csv"
)

def load_and_split_data():

    df = pd.read_csv(DATA_PATH)

    X = clean_features(df)

    y = df["Outcome"].astype("int64")

    # First split: 70% train, 30% remaining
    X_train, X_remaining, y_train, y_remaining = (
        train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=42,
            stratify=y,
        )
    )

    # Split remaining 30% into 15% validation, 15% test
    X_val, X_test, y_val, y_test = (
        train_test_split(
            X_remaining,
            y_remaining,
            test_size=0.50,
            random_state=42,
            stratify=y_remaining,
        )
    )

    imputer, scaler, X_train_scaled = fit_preprocessor(
        X_train
    )

    X_val_scaled = transform_features(
        X_val,
        imputer,
        scaler,
    )

    X_test_scaled = transform_features(
        X_test,
        imputer,
        scaler,
    )

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,

        "y_train": y_train.to_numpy(),
        "y_val": y_val.to_numpy(),
        "y_test": y_test.to_numpy(),

        "imputer": imputer,
        "scaler": scaler,
    }