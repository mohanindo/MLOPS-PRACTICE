from src.etl.etl import TelcoChurnETL
from src.data_validation.data_validation import DataValidation
from src.data_transform.data_transform import DataTransformation
from src.train_model.train_model import TrainModel
from src.evaluate.evaluate import EvaluateModel
from src.model_registry.model_registry import ModelRegistry


if __name__ == "__main__":
    etl_output = TelcoChurnETL().run()
    validation_output = DataValidation(etl_output).run()
    transformation_output = DataTransformation(validation_output).run()
    training_output = TrainModel(transformation_output).run()
    evaluation_output = EvaluateModel(training_output).run()
    registry_output = ModelRegistry(evaluation_output).run()
    print("Executed all pipelines successfully!")
    print(registry_output)

