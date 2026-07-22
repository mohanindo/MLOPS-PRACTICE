"""Train candidate classifiers without saving or evaluating them."""

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from xgboost import XGBClassifier

TARGET_COLUMN = "Churn"


class TrainModel:
    def __init__(self, transformation_output):
        if not isinstance(transformation_output, dict):
            raise TypeError("transformation_output must be a dictionary")
        self.output = transformation_output

    def run(self):
        train_data = pd.read_csv(self.output["train_path"])
        x_train = train_data.drop(columns=[TARGET_COLUMN])
        y_train = train_data[TARGET_COLUMN]

        models = {
            "random_forest": RandomForestClassifier(
                n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
            ),
            "gradient_boosting": GradientBoostingClassifier(random_state=42),
            "xgboost": XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42,
            ),
        }
        for model in models.values():
            model.fit(x_train, y_train)

        return {
            "models": models,
            "validation_path": self.output["validation_path"],
            "test_path": self.output["test_path"],
            "preprocessor_path": self.output["preprocessor_path"],
        }

