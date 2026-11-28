import mlflow
import os
import sys
from src.utility.model_loader import get_existing_model_f1_score
from src.utility.setup_mlflow import setup_mlflow
from src.logger import configure_logger
from src.exception import MyException

from config.constant import experiment_name
from dotenv import load_dotenv

load_dotenv(override = True)
logging = configure_logger()

class ModelPusher:
    def __init__(self):
        try:
            setup_mlflow()
            self.experiment_name = experiment_name
        except Exception as e:
            logging.error(f"error occured whil connecting to mlflow {e}")

    def Model_tracker(self, model_accuracy, model_f1_score, model_recall_score, model_precision_score, Trained_Model):
        try:
            new_model_f1_score = model_f1_score
            old_model_f1_score = get_existing_model_f1_score(self.experiment_name)

            logging.info(f"existing model f1 score is {old_model_f1_score}")
            logging.info(f"new model f1 score is {new_model_f1_score}")

            if old_model_f1_score is None or new_model_f1_score > old_model_f1_score:
                with mlflow.start_run() as run:
                    # Log model parameters
                    mlflow.log_params(Trained_Model.get_params())
                    
                    # Log metrics
                    mlflow.log_metrics({
                        'accuracy': model_accuracy,
                        'precision': model_precision_score,
                        'recall': model_recall_score,
                        'f1_score': model_f1_score,
                    })
                    
                    # Log the entire pipeline (preprocessor + model) with cloudpickle serialization
                    mlflow.sklearn.log_model(
                        Trained_Model,
                        "xgboost_fraud_detection_pipeline",
                        registered_model_name="Fraud_Detection_XGBoost_Pipeline",
                        serialization_format='cloudpickle' 
                    )
                    
                    print(f"Model registered successfully!")
                logging.info(f"fraud detection model has been successfully pushe to mlflow")
            else:
                logging.info("new model wss not pushed due to performance not better than the old model.")

        except Exception as e:
            logging.error(f"error occured while pushing the model {e}")
            raise MyException(e, sys)