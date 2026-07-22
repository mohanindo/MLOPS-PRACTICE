"""ETL pipeline for the Telco Customer Churn CSV stored in Amazon S3."""

import logging
import os
from io import BytesIO

import boto3
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
LOGGER = logging.getLogger(__name__)

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORY_COLUMNS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
REQUIRED_COLUMNS = [ID_COLUMN, *NUMERIC_COLUMNS, *CATEGORY_COLUMNS, TARGET_COLUMN]


class TelcoChurnETL:
    def __init__(self):
        self.region = os.getenv("AWS_REGION", "us-east-1")
        self.bucket = os.getenv("S3_BUCKET_NAME")
        self.source_key = os.getenv("S3_SOURCE_KEY")
        self.output_key = os.getenv(
            "S3_CURATED_KEY", "transformed/telco_customer_churn_encoded.csv"
        )
        if not self.bucket:
            raise ValueError("S3_BUCKET_NAME is missing")
        if not self.source_key:
            raise ValueError("S3_SOURCE_KEY is missing")
        if not self.source_key.lower().endswith(".csv"):
            raise ValueError("S3_SOURCE_KEY must point to a CSV file")
        self.s3 = boto3.client("s3", region_name=self.region)

    def extract(self):
        response = self.s3.get_object(Bucket=self.bucket, Key=self.source_key)
        if response.get("ContentLength", 0) == 0:
            raise ValueError("The source S3 object is empty")
        dataframe = pd.read_csv(BytesIO(response["Body"].read()))
        if dataframe.empty:
            raise ValueError("The source CSV has no data rows")
        LOGGER.info("Extracted dataset: %s rows, %s columns", *dataframe.shape)
        return dataframe

    @staticmethod
    def validate_schema(dataframe):
        missing = sorted(set(REQUIRED_COLUMNS) - set(dataframe.columns))
        unexpected = sorted(set(dataframe.columns) - set(REQUIRED_COLUMNS))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        if unexpected:
            raise ValueError(f"Unexpected columns: {unexpected}")

    @staticmethod
    def transform(dataframe):
        clean_df = dataframe.copy()
        clean_df.replace(["", "NA", "N/A", "na", "null", "None"], np.nan, inplace=True)
        clean_df.drop_duplicates(inplace=True)
        clean_df[ID_COLUMN] = clean_df[ID_COLUMN].astype("string").str.strip().str.upper()
        clean_df.drop_duplicates(subset=[ID_COLUMN], keep="last", inplace=True)

        for column in NUMERIC_COLUMNS:
            clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")
        for column in [*CATEGORY_COLUMNS, TARGET_COLUMN]:
            clean_df[column] = clean_df[column].astype("string").str.strip().str.lower()

        clean_df.dropna(subset=[ID_COLUMN, "TotalCharges", TARGET_COLUMN], inplace=True)
        invalid_targets = set(clean_df[TARGET_COLUMN].unique()) - {"yes", "no"}
        if invalid_targets:
            raise ValueError(f"Invalid Churn values: {sorted(invalid_targets)}")
        if not clean_df["SeniorCitizen"].isin([0, 1]).all():
            raise ValueError("SeniorCitizen must contain only 0 or 1")
        remaining_missing = clean_df.isna().sum()
        remaining_missing = remaining_missing[remaining_missing > 0].to_dict()
        if remaining_missing:
            raise ValueError(f"Missing values remain: {remaining_missing}")

        model_df = clean_df.drop(columns=[ID_COLUMN]).copy()
        model_df[TARGET_COLUMN] = model_df[TARGET_COLUMN].map({"no": 0, "yes": 1}).astype("int8")
        encoded_df = pd.get_dummies(
            model_df, columns=CATEGORY_COLUMNS, drop_first=True, dtype="int8"
        )
        text_columns = encoded_df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()
        if text_columns:
            raise ValueError(f"Unencoded columns remain: {text_columns}")
        if encoded_df.isna().any().any():
            raise ValueError("Missing values remain after encoding")
        LOGGER.info("Transformed dataset: %s rows, %s columns", *encoded_df.shape)
        return encoded_df

    def load(self, dataframe):
        buffer = BytesIO()
        dataframe.to_csv(buffer, index=False)
        self.s3.put_object(
            Bucket=self.bucket,
            Key=self.output_key,
            Body=buffer.getvalue(),
            ContentType="text/csv",
        )
        uri = f"s3://{self.bucket}/{self.output_key}"
        LOGGER.info("Loaded transformed dataset to %s", uri)
        return uri

    def run(self):
        raw_df = self.extract()
        self.validate_schema(raw_df)
        transformed_df = self.transform(raw_df)
        return self.load(transformed_df)

