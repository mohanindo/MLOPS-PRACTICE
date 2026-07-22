"""Split validated data and fit the numerical preprocessor."""

import pickle
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "Churn"
SCALE_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]


class DataTransformation:
    def __init__(self, validation_output):
        if not getattr(validation_output, "status", False):
            raise ValueError("Data must pass validation before transformation")
        self.data_uri = validation_output.data_uri
        self.output_folder = Path(__file__).resolve().parent
        self.models_folder = Path(__file__).resolve().parents[2] / "models"

    @staticmethod
    def read_s3_csv(uri):
        parsed = urlparse(uri)
        response = boto3.client("s3").get_object(
            Bucket=parsed.netloc, Key=parsed.path.lstrip("/")
        )
        return pd.read_csv(BytesIO(response["Body"].read()))

    def run(self):
        dataframe = self.read_s3_csv(self.data_uri)
        train_df, temporary_df = train_test_split(
            dataframe,
            test_size=0.30,
            random_state=42,
            stratify=dataframe[TARGET_COLUMN],
        )
        validation_df, test_df = train_test_split(
            temporary_df,
            test_size=0.50,
            random_state=42,
            stratify=temporary_df[TARGET_COLUMN],
        )

        scaler = StandardScaler()
        train_df = train_df.copy()
        validation_df = validation_df.copy()
        test_df = test_df.copy()
        train_df[SCALE_COLUMNS] = scaler.fit_transform(train_df[SCALE_COLUMNS])
        validation_df[SCALE_COLUMNS] = scaler.transform(validation_df[SCALE_COLUMNS])
        test_df[SCALE_COLUMNS] = scaler.transform(test_df[SCALE_COLUMNS])

        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.models_folder.mkdir(parents=True, exist_ok=True)
        train_path = self.output_folder / "train.csv"
        validation_path = self.output_folder / "validation.csv"
        test_path = self.output_folder / "test.csv"
        preprocessor_path = self.models_folder / "preprocessor.pkl"
        train_df.to_csv(train_path, index=False)
        validation_df.to_csv(validation_path, index=False)
        test_df.to_csv(test_path, index=False)
        with preprocessor_path.open("wb") as file:
            pickle.dump(scaler, file)

        return {
            "train_path": str(train_path),
            "validation_path": str(validation_path),
            "test_path": str(test_path),
            "preprocessor_path": str(preprocessor_path),
        }

