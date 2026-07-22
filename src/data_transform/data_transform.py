"""Split validated data and fit the numerical preprocessor."""

import pickle
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import project_path


class DataTransformation:
    def __init__(self, validation_output, config):
        if not getattr(validation_output, "status", False):
            raise ValueError("Data must pass validation before transformation")
        self.data_uri = validation_output.data_uri
        self.target_column = config["data"]["target_column"]
        self.transform_config = config["transformation"]
        self.output_folder = project_path(self.transform_config["output_folder"])
        self.preprocessor_path = project_path(
            self.transform_config["preprocessor_path"]
        )

    @staticmethod
    def read_s3_csv(uri):
        parsed = urlparse(uri)
        response = boto3.client("s3").get_object(
            Bucket=parsed.netloc, Key=parsed.path.lstrip("/")
        )
        return pd.read_csv(BytesIO(response["Body"].read()))

    def run(self):
        dataframe = self.read_s3_csv(self.data_uri)
        train_size = self.transform_config["train_size"]
        validation_size = self.transform_config["validation_size"]
        test_size = self.transform_config["test_size"]
        if abs(train_size + validation_size + test_size - 1.0) > 1e-9:
            raise ValueError("Train, validation and test sizes must add up to 1.0")
        temporary_size = validation_size + test_size
        train_df, temporary_df = train_test_split(
            dataframe,
            test_size=temporary_size,
            random_state=self.transform_config["random_state"],
            stratify=dataframe[self.target_column],
        )
        validation_df, test_df = train_test_split(
            temporary_df,
            test_size=test_size / temporary_size,
            random_state=self.transform_config["random_state"],
            stratify=temporary_df[self.target_column],
        )

        scaler = StandardScaler()
        scale_columns = self.transform_config["scale_columns"]
        train_df = train_df.copy()
        validation_df = validation_df.copy()
        test_df = test_df.copy()
        train_df[scale_columns] = scaler.fit_transform(train_df[scale_columns])
        validation_df[scale_columns] = scaler.transform(validation_df[scale_columns])
        test_df[scale_columns] = scaler.transform(test_df[scale_columns])

        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
        train_path = self.output_folder / self.transform_config["train_filename"]
        validation_path = (
            self.output_folder / self.transform_config["validation_filename"]
        )
        test_path = self.output_folder / self.transform_config["test_filename"]
        train_df.to_csv(train_path, index=False)
        validation_df.to_csv(validation_path, index=False)
        test_df.to_csv(test_path, index=False)
        with self.preprocessor_path.open("wb") as file:
            pickle.dump(scaler, file)

        return {
            "train_path": str(train_path),
            "validation_path": str(validation_path),
            "test_path": str(test_path),
            "preprocessor_path": str(self.preprocessor_path),
        }
