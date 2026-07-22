"""Compare trained candidates and save only the best validation model."""

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import project_path


class EvaluateModel:
    def __init__(self, training_output, config):
        if not isinstance(training_output, dict):
            raise TypeError("training_output must be a dictionary")
        self.models = training_output.get("models")
        self.validation_path = training_output.get("validation_path")
        self.test_path = training_output.get("test_path")
        self.preprocessor_path = training_output.get("preprocessor_path")
        self.target_column = config["data"]["target_column"]
        self.evaluation_config = config["evaluation"]
        if not self.models:
            raise ValueError("training_output does not contain trained models")
        self.best_model_path = project_path(
            self.evaluation_config["best_model_path"]
        )
        self.report_path = project_path(self.evaluation_config["report_path"])

    def read_data(self, path):
        dataframe = pd.read_csv(path)
        if dataframe.empty or self.target_column not in dataframe.columns:
            raise ValueError(f"Invalid evaluation dataset: {path}")
        return (
            dataframe.drop(columns=[self.target_column]),
            dataframe[self.target_column],
        )

    @staticmethod
    def calculate_metrics(model, features, target):
        predictions = model.predict(features)
        probabilities = model.predict_proba(features)[:, 1]
        return {
            "accuracy": float(accuracy_score(target, predictions)),
            "precision": float(precision_score(target, predictions, zero_division=0)),
            "recall": float(recall_score(target, predictions, zero_division=0)),
            "f1_score": float(f1_score(target, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(target, probabilities)),
        }

    def run(self):
        x_validation, y_validation = self.read_data(self.validation_path)
        results = {
            name: self.calculate_metrics(model, x_validation, y_validation)
            for name, model in self.models.items()
        }
        selection_metric = self.evaluation_config["selection_metric"]
        tie_breaker = self.evaluation_config["tie_breaker_metric"]
        best_model_name = max(
            results,
            key=lambda name: (
                results[name][selection_metric], results[name][tie_breaker]
            ),
        )
        best_model = self.models[best_model_name]
        x_test, y_test = self.read_data(self.test_path)
        test_metrics = self.calculate_metrics(best_model, x_test, y_test)

        self.best_model_path.parent.mkdir(parents=True, exist_ok=True)
        with self.best_model_path.open("wb") as file:
            pickle.dump(best_model, file)

        report = {
            "selection_metric": selection_metric,
            "best_model_name": best_model_name,
            "best_model_path": str(self.best_model_path),
            "validation_metrics": results,
            "test_metrics": test_metrics,
        }
        self.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return {
            "best_model_name": best_model_name,
            "best_model_path": str(self.best_model_path),
            "validation_metrics": results[best_model_name],
            "all_validation_metrics": results,
            "test_metrics": test_metrics,
            "evaluation_report_path": str(self.report_path),
            "test_path": self.test_path,
            "preprocessor_path": self.preprocessor_path,
        }
