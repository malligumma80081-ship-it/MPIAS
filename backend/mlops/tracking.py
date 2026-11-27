
from pathlib import Path

import mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACKING_DIR = PROJECT_ROOT / "mlruns"
TRACKING_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = (TRACKING_DIR / "mlflow.db").as_posix()
TRACKING_URI = f"sqlite:///{DATABASE_PATH}"

mlflow.set_tracking_uri(TRACKING_URI)

def set_experiment(experiment_name: str):
    mlflow.set_experiment(experiment_name)

def start_run(run_name: str, experiment_name: str):
    set_experiment(experiment_name)
    return mlflow.start_run(run_name=run_name)

def log_parameters(parameters: dict):
    mlflow.log_params(parameters)

def log_metrics(metrics: dict):
    clean = {
        key: float(value)
        for key, value in metrics.items()
        if value is not None
    }
    mlflow.log_metrics(clean)

def log_artifact(path: str):
    artifact = Path(path)
    if not artifact.is_absolute():
        artifact = PROJECT_ROOT / artifact

    if not artifact.is_file():
        raise FileNotFoundError(artifact)

    mlflow.log_artifact(str(artifact))

def log_model_metadata(metadata: dict):
    mlflow.log_dict(metadata, "model_metadata.json")