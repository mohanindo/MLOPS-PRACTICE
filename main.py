import argparse

from src.etl.etl import TelcoChurnETL
from src.data_validation.data_validation import DataValidation
from src.data_transform.data_transform import DataTransformation
from src.train_model.train_model import TrainModel
from src.evaluate.evaluate import EvaluateModel
from src.model_registry.model_registry import ModelRegistry
from src.config import load_pipeline_config


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run the training pipeline")
    parser.add_argument("--bucket", help="Runtime input S3 bucket")
    parser.add_argument("--key", help="Runtime input S3 object key")
    parser.add_argument("--run-id", help="Optional pipeline run identifier")
    return parser.parse_args()


def run_pipeline(bucket=None, key=None, run_id=None):
    config = load_pipeline_config()
    etl_output = TelcoChurnETL(
        config=config,
        bucket=bucket,
        source_key=key,
        run_id=run_id,
    ).run()
    validation_output = DataValidation(etl_output, config).run()
    transformation_output = DataTransformation(validation_output, config).run()
    training_output = TrainModel(transformation_output, config).run()
    evaluation_output = EvaluateModel(training_output, config).run()
    registry_output = ModelRegistry(evaluation_output, config).run()
    print("Executed all pipelines successfully!")
    print(registry_output)
    return registry_output


if __name__ == "__main__":
    args = parse_arguments()
    run_pipeline(args.bucket, args.key, args.run_id)
