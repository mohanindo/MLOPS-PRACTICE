"""Validate the curated Telco churn dataset produced by ETL."""

import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pandas as pd

from src.config import project_path


@dataclass
class ValidationResult:
    status: bool
    data_uri: str
    report_path: str


class DataValidation:
    def __init__(self, data_uri, config):
        self.data_uri = data_uri
        self.target_column = config["data"]["target_column"]
        self.validation_config = config["validation"]
        self.report_path = project_path(self.validation_config["report_path"])

    @staticmethod
    def read_s3_csv(uri):
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
            raise ValueError(f"Invalid S3 URI: {uri}")
        response = boto3.client("s3").get_object(
            Bucket=parsed.netloc, Key=parsed.path.lstrip("/")
        )
        return pd.read_csv(BytesIO(response["Body"].read()))

    def run(self):
        dataframe = self.read_s3_csv(self.data_uri)
        errors = []
        warnings = []

        expected_columns = self.validation_config["expected_columns"]
        missing_columns = sorted(set(expected_columns) - set(dataframe.columns))
        unexpected_columns = sorted(set(dataframe.columns) - set(expected_columns))
        if missing_columns:
            errors.append(f"Missing columns: {missing_columns}")
        if unexpected_columns:
            errors.append(f"Unexpected columns: {unexpected_columns}")
        if dataframe.empty:
            errors.append("Dataset contains no rows")
        if dataframe.isna().any().any():
            errors.append(f"Missing values found: {dataframe.isna().sum()[lambda x: x > 0].to_dict()}")

        text_columns = dataframe.select_dtypes(include=["object", "string", "category"]).columns.tolist()
        if text_columns:
            errors.append(f"Non-numeric columns found: {text_columns}")
        allowed_targets = self.validation_config["allowed_target_values"]
        if self.target_column in dataframe and not dataframe[self.target_column].isin(allowed_targets).all():
            errors.append(
                f"{self.target_column} must contain only {allowed_targets}"
            )

        duplicate_count = int(dataframe.duplicated().sum())
        if duplicate_count:
            warnings.append(
                f"Found {duplicate_count} identical encoded rows; they may represent different customers"
            )
        if self.target_column in dataframe and not dataframe.empty:
            minority_ratio = float(
                dataframe[self.target_column].value_counts(normalize=True).min()
            )
            if minority_ratio < self.validation_config["imbalance_warning_threshold"]:
                warnings.append(
                    f"Target is imbalanced; minority-class ratio is {minority_ratio:.2%}"
                )
        else:
            minority_ratio = None

        report = {
            "status": "passed" if not errors else "failed",
            "data_uri": self.data_uri,
            "rows": int(len(dataframe)),
            "columns": int(len(dataframe.columns)),
            "errors": errors,
            "warnings": warnings,
        }
        self.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if errors:
            raise ValueError(f"Data validation failed: {errors}")
        print(report)
        return ValidationResult(True, self.data_uri, str(self.report_path))
