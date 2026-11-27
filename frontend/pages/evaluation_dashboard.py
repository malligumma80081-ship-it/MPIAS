import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="MPIAS Evaluation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("MPIAS – Evaluation & Monitoring")

API_URL = "http://127.0.0.1:8001/api/v1/evaluation/monitoring"

if st.button("Refresh metrics"):
    st.rerun()

try:
    response = requests.get(API_URL, timeout=10)
    response.raise_for_status()

    data = response.json()

except requests.RequestException as exc:
    st.error(f"Unable to retrieve metrics: {exc}")
    st.stop()


col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Runs", data["total_runs"])
col2.metric("Successful", data["success_count"])
col3.metric("Failed", data["failure_count"])
col4.metric(
    "Success Rate",
    f'{data["success_rate"] * 100:.1f}%'
)

st.divider()

st.subheader("Component Monitoring")

components = data.get("components", {})

if components:
    df = pd.DataFrame.from_dict(
        components,
        orient="index"
    )

    df.index.name = "Component"
    st.dataframe(df, use_container_width=True)

    st.subheader("Average Latency")

    st.bar_chart(
        df["average_latency_seconds"]
    )

else:
    st.info("No component execution records available yet.")

st.caption(
    "Operational monitoring only. "
    "These metrics do not establish clinical validity."
)