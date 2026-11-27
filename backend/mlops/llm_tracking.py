
import mlflow

from backend.mlops.tracking import (
    log_metrics,
    log_model_metadata,
    log_parameters,
    start_run,
)


def track_llm_experiment(
    parameters: dict,
    metrics: dict,
    model_version: str,
    prompt_version: str,
):
    with start_run(
        run_name=f"LLM_{model_version}",
        experiment_name="MPIAS_LLM_RAG",
    ):
        log_parameters(parameters)
        log_metrics(metrics)

        log_model_metadata({
            "module": "RAG",
            "llm_version": model_version,
            "prompt_version": prompt_version,
            "evaluation_type": "Research evaluation",
        })

        mlflow.set_tag("module", "LLM_RAG")
        mlflow.set_tag("llm_provider", "Ollama")
        mlflow.set_tag("review_required", "true")

        active_run = mlflow.active_run()
        if active_run is None:
            raise RuntimeError("No active MLflow run")
        return active_run.info.run_id