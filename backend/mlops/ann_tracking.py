
import mlflow

from backend.mlops.tracking import (
    log_artifact,
    log_metrics,
    log_model_metadata,
    log_parameters,
    start_run,
)


def track_ann_experiment(
    parameters: dict,
    metrics: dict,
    model_path: str,
    preprocessor_path: str,
    model_version: str,
):
    with start_run(
        run_name=f"ANN_{model_version}",
        experiment_name="MPIAS_ANN",
    ):
        log_parameters(parameters)
        log_metrics(metrics)

        log_artifact(model_path)
        log_artifact(preprocessor_path)

        log_model_metadata({
            "model_type": "ANN",
            "model_version": model_version,
            "purpose": "Research evaluation",
            "artifacts": [
                "ANN model",
                "ANN preprocessor",
            ],
        })

        mlflow.set_tag("module", "ANN")
        mlflow.set_tag("project", "MPIAS")
        mlflow.set_tag("environment", "development")

        active_run = mlflow.active_run()
        if active_run is None:
            raise RuntimeError("No active MLflow run")
        return active_run.info.run_id