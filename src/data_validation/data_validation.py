"""Validate the curated Telco churn dataset produced by ETL."""

import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import boto3
import pandas as pd

TARGET_COLUMN = "Churn"
EXPECTED_COLUMNS = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn",
    "gender_male", "Partner_yes", "Dependents_yes", "PhoneService_yes",
    "MultipleLines_no phone service", "MultipleLines_yes",
    "InternetService_fiber optic", "InternetService_no",
    "OnlineSecurity_no internet service", "OnlineSecurity_yes",
    "OnlineBackup_no internet service", "OnlineBackup_yes",
    "DeviceProtection_no internet service", "DeviceProtection_yes",
    "TechSupport_no internet service", "TechSupport_yes",
    "StreamingTV_no internet service", "StreamingTV_yes",
    "StreamingMovies_no internet service", "StreamingMovies_yes",
    "Contract_one year", "Contract_two year", "PaperlessBilling_yes",
    "PaymentMethod_credit card (automatic)",
    "PaymentMethod_electronic check", "PaymentMethod_mailed check",
]


@dataclass
class ValidationResult:
    status: bool
    data_uri: str
    report_path: str


class DataValidation:
    def __init__(self, data_uri):
        self.data_uri = data_uri
        self.report_path = Path(__file__).resolve().parent / "data_validation_report.json"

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

        missing_columns = sorted(set(EXPECTED_COLUMNS) - set(dataframe.columns))
        unexpected_columns = sorted(set(dataframe.columns) - set(EXPECTED_COLUMNS))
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
        if TARGET_COLUMN in dataframe and not dataframe[TARGET_COLUMN].isin([0, 1]).all():
            errors.append("Churn must contain only 0 and 1")

        duplicate_count = int(dataframe.duplicated().sum())
        if duplicate_count:
            warnings.append(
                f"Found {duplicate_count} identical encoded rows; they may represent different customers"
            )
        if TARGET_COLUMN in dataframe and not dataframe.empty:
            minority_ratio = float(dataframe[TARGET_COLUMN].value_counts(normalize=True).min())
            if minority_ratio < 0.30:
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

