"""Log final artifacts to DagsHub MLflow and register an approved model."""

import os
import pickle
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
from dotenv import load_dotenv
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import project_path

load_dotenv()


class ModelRegistry:
    def __init__(self, evaluation_output, config):
        if not isinstance(evaluation_output, dict):
            raise TypeError("evaluation_output must be a dictionary")
        self.output = evaluation_output
        self.config = config
        mlflow_config = config["mlflow"]
        self.target_column = config["data"]["target_column"]
        self.tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        self.experiment_name = os.getenv(
            "MLFLOW_EXPERIMENT_NAME", mlflow_config["experiment_name"]
        )
        self.registered_model_name = os.getenv(
            "MLFLOW_REGISTERED_MODEL_NAME",
            mlflow_config["registered_model_name"],
        )
        self.minimum_f1 = float(
            os.getenv("MINIMUM_TEST_F1", mlflow_config["minimum_test_f1"])
        )
        self.minimum_roc_auc = float(
            os.getenv(
                "MINIMUM_TEST_ROC_AUC", mlflow_config["minimum_test_roc_auc"]
            )
        )
        self.artifact_folder = mlflow_config["artifact_folder"]
        self.champion_alias = mlflow_config["champion_alias"]
        self.comparison_metric = mlflow_config["comparison_metric"]
        self.minimum_improvement = float(mlflow_config["minimum_improvement"])
        self.non_degradation_metrics = mlflow_config["non_degradation_metrics"]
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

    def passes_minimum_thresholds(self):
        metrics = self.output["test_metrics"]
        return (
            metrics["f1_score"] >= self.minimum_f1
            and metrics["roc_auc"] >= self.minimum_roc_auc
        )

    @staticmethod
    def calculate_metrics(model, features, target):
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)[:, 1]
        return {
            "accuracy": float(accuracy_score(target, predictions)),
            "precision": float(
                precision_score(target, predictions, zero_division=0)
            ),
            "recall": float(recall_score(target, predictions, zero_division=0)),
            "f1_score": float(f1_score(target, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(target, probabilities)),
        }

    def get_champion_version(self, client):
        try:
            return client.get_model_version_by_alias(
                self.registered_model_name, self.champion_alias
            )
        except MlflowException:
            try:
                versions = client.search_model_versions(
                    f"name='{self.registered_model_name}'"
                )
            except MlflowException:
                return None
            ready_versions = [
                version for version in versions if version.status == "READY"
            ]
            if not ready_versions:
                return None
            return max(ready_versions, key=lambda version: int(version.version))

    def load_registered_model(self, version):
        model_uri = f"models:/{self.registered_model_name}/{version.version}"
        try:
            return mlflow.xgboost.load_model(model_uri)
        except MlflowException:
            return mlflow.sklearn.load_model(model_uri)

    def candidate_beats_champion(self, candidate_metrics, champion_metrics):
        if champion_metrics is None:
            return True
        comparison_passed = (
            candidate_metrics[self.comparison_metric]
            > champion_metrics[self.comparison_metric] + self.minimum_improvement
        )
        non_degradation_passed = all(
            candidate_metrics[metric] >= champion_metrics[metric]
            for metric in self.non_degradation_metrics
        )
        return comparison_passed and non_degradation_passed

    def set_champion_alias(self, client, run_id):
        versions = client.search_model_versions(
            f"name='{self.registered_model_name}'"
        )
        matching_versions = [
            version for version in versions if version.run_id == run_id
        ]
        if not matching_versions:
            raise RuntimeError("Registered model version was not found for this run")
        registered_version = max(
            matching_versions, key=lambda version: int(version.version)
        )
        client.set_registered_model_alias(
            self.registered_model_name,
            self.champion_alias,
            registered_version.version,
        )
        return registered_version.version

    @staticmethod
    def load_pickle(path):
        with Path(path).open("rb") as file:
            return pickle.load(file)

    def run(self):
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_registry_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)
        client = mlflow.MlflowClient()

        best_model = self.load_pickle(self.output["best_model_path"])
        test_data = pd.read_csv(self.output["test_path"])
        x_test = test_data.drop(columns=[self.target_column])
        y_test = test_data[self.target_column]
        signature = infer_signature(x_test, best_model.predict(x_test))
        thresholds_passed = self.passes_minimum_thresholds()

        champion_version = self.get_champion_version(client)
        champion_metrics = None
        if champion_version is not None:
            champion_model = self.load_registered_model(champion_version)
            champion_metrics = self.calculate_metrics(
                champion_model, x_test, y_test
            )

        beats_champion = self.candidate_beats_champion(
            self.output["test_metrics"], champion_metrics
        )
        approved = thresholds_passed and beats_champion
        decision = (
            "approved"
            if approved
            else "minimum_threshold_failed"
            if not thresholds_passed
            else "did_not_beat_champion"
        )

        with mlflow.start_run(run_name=f"{self.output['best_model_name']}-final") as run:
            mlflow.set_tags({
                "pipeline": self.config["project"]["name"],
                "best_model": self.output["best_model_name"],
                "registration_approved": str(approved).lower(),
                "registration_decision": decision,
                "champion_version": (
                    champion_version.version if champion_version else "none"
                ),
            })
            mlflow.log_params({
                "model_class": type(best_model).__name__,
                "selection_metric": (
                    f"validation_{self.config['evaluation']['selection_metric']}"
                ),
                "minimum_test_f1": self.minimum_f1,
                "minimum_test_roc_auc": self.minimum_roc_auc,
                "comparison_metric": self.comparison_metric,
                "minimum_improvement": self.minimum_improvement,
            })
            mlflow.log_metrics({
                f"validation_{metric}": value
                for metric, value in self.output["validation_metrics"].items()
            })
            if champion_metrics is not None:
                mlflow.log_metrics({
                    f"champion_{metric}": value
                    for metric, value in champion_metrics.items()
                })
            mlflow.log_metrics({
                f"test_{metric}": value
                for metric, value in self.output["test_metrics"].items()
            })

            artifacts = [
                self.output["best_model_path"],
                self.output["preprocessor_path"],
                self.output["evaluation_report_path"],
                project_path(self.config["validation"]["report_path"]),
            ]
            for artifact in artifacts:
                artifact = Path(artifact)
                if artifact.exists():
                    mlflow.log_artifact(
                        str(artifact), artifact_path=self.artifact_folder
                    )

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
            registered_version = None
            if approved:
                registered_version = self.set_champion_alias(
                    client, run.info.run_id
                )
            return {
                "run_id": run.info.run_id,
                "approved": approved,
                "registered_model_name": self.registered_model_name if approved else None,
                "registered_version": registered_version,
                "decision": decision,
                "previous_champion_version": (
                    champion_version.version if champion_version else None
                ),
                "champion_metrics": champion_metrics,
                "logged_model_uri": model_info.model_uri,
                "test_metrics": self.output["test_metrics"],
            }
