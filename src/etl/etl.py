"""ETL pipeline for the Telco Customer Churn CSV stored in Amazon S3."""

import logging
import os
from io import BytesIO
from pathlib import PurePosixPath
from uuid import uuid4

import boto3
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
LOGGER = logging.getLogger(__name__)

class TelcoChurnETL:
    def __init__(
        self,
        config,
        bucket=None,
        source_key=None,
        run_id=None,
    ):
        self.config = config
        data_config = config["data"]
        self.id_column = data_config["id_column"]
        self.target_column = data_config["target_column"]
        self.numeric_columns = data_config["numeric_columns"]
        self.category_columns = data_config["categorical_columns"]
        self.required_columns = [
            self.id_column,
            *self.numeric_columns,
            *self.category_columns,
            self.target_column,
        ]
        self.region = os.getenv("AWS_REGION")
        self.bucket = (
            bucket
            or os.getenv("INPUT_S3_BUCKET")
            or os.getenv("S3_BUCKET_NAME")
        )
        self.source_key = (
            source_key
            or os.getenv("INPUT_S3_KEY")
            or os.getenv("S3_SOURCE_KEY")
        )
        self.run_id = run_id or os.getenv("PIPELINE_RUN_ID") or uuid4().hex
        if not self.region:
            raise ValueError("AWS_REGION is missing")
        if not self.bucket:
            raise ValueError("S3_BUCKET_NAME is missing")
        if not self.source_key:
            raise ValueError("S3_SOURCE_KEY is missing")
        if not self.source_key.lower().endswith(".csv"):
            raise ValueError("S3_SOURCE_KEY must point to a CSV file")
        source_name = PurePosixPath(self.source_key).stem
        s3_config = config["s3"]
        self.output_key = os.getenv("S3_CURATED_KEY") or str(
            PurePosixPath(
                s3_config["curated_prefix"],
                source_name,
                self.run_id,
                s3_config["curated_filename"],
            )
        )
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

    def validate_schema(self, dataframe):
        missing = sorted(set(self.required_columns) - set(dataframe.columns))
        unexpected = sorted(set(dataframe.columns) - set(self.required_columns))
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        if unexpected:
            raise ValueError(f"Unexpected columns: {unexpected}")

    def transform(self, dataframe):
        clean_df = dataframe.copy()
        clean_df.replace(self.config["data"]["missing_tokens"], np.nan, inplace=True)
        clean_df.drop_duplicates(inplace=True)
        clean_df[self.id_column] = clean_df[self.id_column].astype("string").str.strip().str.upper()
        clean_df.drop_duplicates(subset=[self.id_column], keep="last", inplace=True)

        for column in self.numeric_columns:
            clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")
        for column in [*self.category_columns, self.target_column]:
            clean_df[column] = clean_df[column].astype("string").str.strip().str.lower()

        clean_df.dropna(
            subset=self.config["data"]["required_non_null_columns"], inplace=True
        )
        target_mapping = self.config["data"]["target_mapping"]
        invalid_targets = set(clean_df[self.target_column].unique()) - set(target_mapping)
        if invalid_targets:
            raise ValueError(f"Invalid target values: {sorted(invalid_targets)}")
        for column, allowed_values in self.config["data"]["binary_columns"].items():
            if not clean_df[column].isin(allowed_values).all():
                raise ValueError(f"{column} must contain only {allowed_values}")
        remaining_missing = clean_df.isna().sum()
        remaining_missing = remaining_missing[remaining_missing > 0].to_dict()
        if remaining_missing:
            raise ValueError(f"Missing values remain: {remaining_missing}")

        model_df = clean_df.drop(columns=[self.id_column]).copy()
        model_df[self.target_column] = (
            model_df[self.target_column].map(target_mapping).astype("int8")
        )
        encoded_df = pd.get_dummies(
            model_df, columns=self.category_columns, drop_first=True, dtype="int8"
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
