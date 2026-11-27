
import mlflow
from mlflow import MlflowClient


def register_model_from_run(
    run_id: str,
    artifact_path: str,
    registered_name: str,
):
    model_uri = f"runs:/{run_id}/{artifact_path}"

    result = mlflow.register_model(
        model_uri=model_uri,
        name=registered_name,
    )

    return {
        "name": result.name,
        "version": result.version,
        "run_id": result.run_id,
    }

def get_registered_versions(name: str):
    client = MlflowClient()

    versions = client.search_model_versions(
        f"name='{name}'"
    )

    return [
        {
            "name": item.name,
            "version": item.version,
            "run_id": item.run_id,
            "status": item.status,
        }
        for item in versions
    ]