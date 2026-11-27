
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# FEATURES = [
#     "preg",
#     "plas",
#     "pres",
#     "skin",
#     "insu",
#     "mass",
#     "pedi",
#     "age",
# ]

# ZERO_AS_MISSING = [
#     "plas",
#     "pres",
#     "skin",
#     "insu",
#     "mass",
# ]
FEATURES = [
    "preg",
    "plas",
    "pres",
    "skin",
    "insu",
    "mass",
    "pedi",
    "age"
]

COLUMN_MAPPING = {
    "Pregnancies": "preg",
    "Glucose": "plas",
    "BloodPressure": "pres",
    "SkinThickness": "skin",
    "Insulin": "insu",
    "BMI": "mass",
    "DiabetesPedigreeFunction": "pedi",
    "Age": "age"
}

def clean_features(df: pd.DataFrame) -> pd.DataFrame:

    data = df.rename(columns=COLUMN_MAPPING)[FEATURES].copy()

    data = data.apply(
        pd.to_numeric,
        errors="coerce",
    )

    # Physiologically invalid zero measurements
    for column in COLUMN_MAPPING.values():

        data.loc[
            data[column] == 0,
            column
        ] = np.nan

    # Convert infinite values to missing
    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return data

def fit_preprocessor(X_train):

    imputer = SimpleImputer(
        strategy="median",
    )

    scaler = StandardScaler()

    X_imputed = imputer.fit_transform(
        X_train,
    )

    X_scaled = scaler.fit_transform(
        X_imputed,
    )

    return imputer, scaler, X_scaled

def transform_features(
    X,
    imputer,
    scaler,
):

    X_imputed = imputer.transform(X)

    X_scaled = scaler.transform(
        X_imputed,
    )

    return X_scaled