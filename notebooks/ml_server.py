import mlflow

with mlflow.start_run():
    mlflow.log_param("param1", 'value1')