
import mlflow

from backend.mlops.tracking import (
    log_artifact,
    log_metrics,
    log_model_metadata,
    log_parameters,
    start_run,
)


def track_cnn_experiment(
    parameters: dict,
    metrics: dict,
    model_path: str,
    model_version: str,
):
    with start_run(
        run_name=f"CNN_{model_version}",
        experiment_name="MPIAS_CNN",
    ):
        log_parameters(parameters)
        log_metrics(metrics)

        log_artifact(model_path)

        log_model_metadata({
            "model_type": "CNN",
            "model_version": model_version,
            "architecture": parameters.get("architecture"),
            "input_size": parameters.get("input_size"),
            "class_mapping": parameters.get("class_mapping"),
            "purpose": "Research image classification",
        })

        mlflow.set_tag("module", "CNN")
        mlflow.set_tag("dataset", "chest-xray-research")

        active_run = mlflow.active_run()
        if active_run is None:
            raise RuntimeError("No active MLflow run")
        return active_run.info.run_id