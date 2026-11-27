import pandas as pd

from backend.services.preprocessing import FEATURES, clean_features


def test_clean_features_maps_dataset_column_names():
    df = pd.DataFrame(
        [
            {
                "Pregnancies": 1,
                "Glucose": 100,
                "BloodPressure": 70,
                "SkinThickness": 20,
                "Insulin": 0,
                "BMI": 25.0,
                "DiabetesPedigreeFunction": 0.5,
                "Age": 30,
            }
        ]
    )

    features = clean_features(df)

    assert list(features.columns) == FEATURES
    assert features.loc[0, "preg"] == 1
    assert features.loc[0, "plas"] == 100
    assert pd.isna(features.loc[0, "insu"])
