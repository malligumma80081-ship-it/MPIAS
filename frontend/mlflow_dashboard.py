
import sys
from pathlib import Path

import mlflow
import streamlit as st
from mlflow.exceptions import MlflowException

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.mlops.tracking import TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)

st.set_page_config(
    page_title="MPIAS MLOps Dashboard",
    layout="wide",
)

st.title("MPIAS – MLOps & LLMOps Dashboard")
st.caption("Research experiment monitoring")

try:
    experiments = mlflow.search_experiments()
except MlflowException as exc:
    st.error(f"Unable to read MLflow tracking database: {exc}")
    st.stop()

if not experiments:
    st.info("No MLflow experiments found. Run an experiment first.")
    st.stop()

experiment_names = {
    exp.name: exp.experiment_id
    for exp in experiments
}

selected_name = st.selectbox(
    "Select experiment",
    list(experiment_names.keys()),
)

experiment_id = experiment_names[selected_name]

try:
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        max_results=100,
        order_by=["start_time DESC"],
    )
except MlflowException as exc:
    st.error(f"Unable to load runs from the selected experiment: {exc}")
    st.stop()

if runs.empty:
    st.warning("No runs available for this experiment.")
else:
    st.subheader("Experiment runs")
    st.dataframe(runs, use_container_width=True)

    metric_columns = [
        column for column in runs.columns
        if column.startswith("metrics.")
    ]

    if metric_columns:
        selected_metric = st.selectbox(
            "Compare metric",
            metric_columns,
        )

        chart_data = runs[
            ["tags.mlflow.runName", selected_metric]
        ].dropna()

        st.bar_chart(
            chart_data.set_index("tags.mlflow.runName")
        )
    else:
        st.info("No metrics logged for these runs yet.")