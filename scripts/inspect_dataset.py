
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "datasets"
    / "tabular"
    / "diabetes.csv"
)

df = pd.read_csv(DATA_PATH)

print("\nFIRST FIVE RECORDS")

print(df.head())

print("\nDATASET INFORMATION")

print(df.info())

print("\nSTATISTICAL SUMMARY")

print(df.describe())

print("\nMISSING VALUES")

print(df.isnull().sum())

print("\nDUPLICATE RECORDS")

print(df.duplicated().sum())

print("\nTARGET DISTRIBUTION")

print(df["Outcome"].value_counts())