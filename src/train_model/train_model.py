"""Train candidate classifiers without saving or evaluating them."""

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from xgboost import XGBClassifier

class TrainModel:
    def __init__(self, transformation_output, config):
        if not isinstance(transformation_output, dict):
            raise TypeError("transformation_output must be a dictionary")
        self.output = transformation_output
        self.target_column = config["data"]["target_column"]
        self.training_config = config["training"]

    def run(self):
        train_data = pd.read_csv(self.output["train_path"])
        x_train = train_data.drop(columns=[self.target_column])
        y_train = train_data[self.target_column]

        models = {
            "random_forest": RandomForestClassifier(
                **self.training_config["random_forest"]
            ),
            "gradient_boosting": GradientBoostingClassifier(
                **self.training_config["gradient_boosting"]
            ),
            "xgboost": XGBClassifier(**self.training_config["xgboost"]),
        }
        for model in models.values():
            model.fit(x_train, y_train)

        return {
            "models": models,
            "validation_path": self.output["validation_path"],
            "test_path": self.output["test_path"],
            "preprocessor_path": self.output["preprocessor_path"],
        }
