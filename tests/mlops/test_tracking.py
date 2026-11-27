
import mlflow
import pytest
from mlflow.tracking import MlflowClient

from backend.mlops.tracking import (
    log_metrics,
    log_model_metadata,
    log_parameters,
    set_experiment,
)


def test_tracking_logs_parameters_and_metrics(tmp_path):
    database = (tmp_path / "test.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{database}")

    set_experiment("MPIAS_Test")

    with mlflow.start_run(run_name="test-run"):
        log_parameters({
            "learning_rate": 0.001,
            "batch_size": 16,
        })

        log_metrics({
            "accuracy": 0.90,
            "f1_score": 0.85,
        })

        log_model_metadata({
            "model": "ANN",
            "version": "test-v1",
        })

        active_run = mlflow.active_run()
        assert active_run is not None
        run_id = active_run.info.run_id

    client = MlflowClient()

    run = client.get_run(run_id)

    assert run.data.params["batch_size"] == "16"
    assert run.data.metrics["accuracy"] == pytest.approx(0.90)
    assert run.data.metrics["f1_score"] == pytest.approx(0.85)