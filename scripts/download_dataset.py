
# from pathlib import Path

# import pandas as pd
# from ucimlrepo import fetch_ucirepo

# # Project root
# BASE_DIR = Path(__file__).resolve().parents[1]

# DATA_DIR = BASE_DIR / "datasets" / "tabular"

# DATA_DIR.mkdir(
#     parents=True,
#     exist_ok=True,
# )

# def download_diabetes_dataset():

#     print("Downloading UCI Diabetes dataset...")

#     dataset = fetch_ucirepo(id=34)

#     data = dataset.data
#     if data is None:
#         raise ValueError("The downloaded dataset does not contain data.")

#     features = data.features

#     target = data.targets

#     # Normalize feature names
#     features.columns = [
#         str(column).strip()
#         for column in features.columns
#     ]

#     # Normalize target labels
#     target_series = target.iloc[:, 0]

#     if not pd.api.types.is_numeric_dtype(target_series):

#         target_series = (
#             target_series
#             .astype(str)
#             .str.strip()
#             .str.lower()
#             .map({
#                 "tested_positive": 1,
#                 "tested_negative": 0,
#             })
#         )

#     if target_series.isna().any():
#         raise ValueError(
#             "Unknown or missing target labels."
#         )

#     target_series = target_series.astype(int)

#     if not set(target_series.unique()).issubset({0, 1}):
#         raise ValueError("Target must contain only 0 and 1.")

#     df = features.copy()

#     df["Outcome"] = target_series

#     output_path = DATA_DIR / "diabetes.csv"

#     df.to_csv(
#         output_path,
#         index=False,
#     )

#     print("\nDataset downloaded successfully!")

#     print("Shape:", df.shape)

#     print("\nColumns:")
#     print(df.columns.tolist())

#     print("\nTarget distribution:")
#     print(df["Outcome"].value_counts())

#     print("\nSaved at:")
#     print(output_path)

# if __name__ == "__main__":

#     download_diabetes_dataset()




from pathlib import Path

import pandas as pd


def download_diabetes_dataset():
    print("Downloading Pima Indians Diabetes dataset...")

    url = (
        "https://raw.githubusercontent.com/"
        "jbrownlee/Datasets/master/"
        "pima-indians-diabetes.data.csv"
    )

    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome",
    ]

    try:
        dataset = pd.read_csv(url, names=columns)

        # Create project data directory
        project_root = Path(__file__).resolve().parent.parent
        data_dir = project_root / "datasets" / "tabular"
        data_dir.mkdir(parents=True, exist_ok=True)

        # Save dataset
        output_path = data_dir / "diabetes.csv"
        dataset.to_csv(output_path, index=False)

        print("Dataset downloaded successfully!")
        print(f"Total records: {len(dataset)}")
        print(f"Total columns: {len(dataset.columns)}")
        print(f"Saved at: {output_path}")

        print("\nDataset preview:")
        print(dataset.head())

        print("\nDataset information:")
        print(dataset.info())

        return dataset

    except Exception as e:
        print(f"Dataset download failed: {e}")
        raise


if __name__ == "__main__":
    download_diabetes_dataset()
