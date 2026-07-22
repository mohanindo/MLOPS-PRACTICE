"""Log final artifacts to DagsHub MLflow and register an approved model."""

import os
import pickle
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
from dotenv import load_dotenv
from mlflow.models import infer_signature

load_dotenv()
TARGET_COLUMN = "Churn"


class ModelRegistry:
    def __init__(self, evaluation_output):
        if not isinstance(evaluation_output, dict):
            raise TypeError("evaluation_output must be a dictionary")
        self.output = evaluation_output
        self.tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        self.experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "telco-churn")
        self.registered_model_name = os.getenv(
            "MLFLOW_REGISTERED_MODEL_NAME", "TelcoChurnModel"
        )
        self.minimum_f1 = float(os.getenv("MINIMUM_TEST_F1", "0.50"))
        self.minimum_roc_auc = float(os.getenv("MINIMUM_TEST_ROC_AUC", "0.80"))
        if not self.tracking_uri:
            raise ValueError("MLFLOW_TRACKING_URI is missing from .env")
        if not os.getenv("MLFLOW_TRACKING_USERNAME"):
            raise ValueError("MLFLOW_TRACKING_USERNAME is missing from .env")
        if not os.getenv("MLFLOW_TRACKING_PASSWORD"):
            raise ValueError("MLFLOW_TRACKING_PASSWORD is missing from .env")
        required = [
            "best_model_name", "best_model_path", "validation_metrics",
            "test_metrics", "evaluation_report_path", "preprocessor_path", "test_path",
        ]
        missing = [name for name in required if not self.output.get(name)]
        if missing:
            raise ValueError(f"Evaluation output is missing: {missing}")
        self.project_root = Path(__file__).resolve().parents[2]

    def is_approved(self):
        metrics = self.output["test_metrics"]
        return (
            metrics["f1_score"] >= self.minimum_f1
            and metrics["roc_auc"] >= self.minimum_roc_auc
        )

    @staticmethod
    def load_pickle(path):
        with Path(path).open("rb") as file:
            return pickle.load(file)

    def run(self):
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_registry_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

        best_model = self.load_pickle(self.output["best_model_path"])
        test_data = pd.read_csv(self.output["test_path"])
        x_test = test_data.drop(columns=[TARGET_COLUMN])
        signature = infer_signature(x_test, best_model.predict(x_test))
        approved = self.is_approved()

        with mlflow.start_run(run_name=f"{self.output['best_model_name']}-final") as run:
            mlflow.set_tags({
                "pipeline": "telco-churn",
                "best_model": self.output["best_model_name"],
                "registration_approved": str(approved).lower(),
            })
            mlflow.log_params({
                "model_class": type(best_model).__name__,
                "selection_metric": "validation_f1_score",
                "minimum_test_f1": self.minimum_f1,
                "minimum_test_roc_auc": self.minimum_roc_auc,
            })
            mlflow.log_metrics({
                f"validation_{metric}": value
                for metric, value in self.output["validation_metrics"].items()
            })
            mlflow.log_metrics({
                f"test_{metric}": value
                for metric, value in self.output["test_metrics"].items()
            })

            artifacts = [
                self.output["best_model_path"],
                self.output["preprocessor_path"],
                self.output["evaluation_report_path"],
                self.project_root / "src" / "data_validation" / "data_validation_report.json",
            ]
            for artifact in artifacts:
                artifact = Path(artifact)
                if artifact.exists():
                    mlflow.log_artifact(str(artifact), artifact_path="artifacts")

            log_arguments = {
                "name": "model",
                "signature": signature,
                "input_example": x_test.head(5),
                "registered_model_name": (
                    self.registered_model_name if approved else None
                ),
            }
            if best_model.__class__.__module__.startswith("xgboost"):
                model_info = mlflow.xgboost.log_model(
                    xgb_model=best_model,
                    **log_arguments,
                )
            else:
                model_info = mlflow.sklearn.log_model(
                    sk_model=best_model,
                    **log_arguments,
                )
            return {
                "run_id": run.info.run_id,
                "approved": approved,
                "registered_model_name": self.registered_model_name if approved else None,
                "logged_model_uri": model_info.model_uri,
                "test_metrics": self.output["test_metrics"],
            }
