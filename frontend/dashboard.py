

import os

import httpx
import pandas as pd
import streamlit as st
from frontend.case_management import render_case_management

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MPIAS - Medical AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# CONFIGURATION
# ==========================================

DEFAULT_API_URLS = [
    "http://127.0.0.1:8001",
    "http://127.0.0.1:8001",
]


def get_api_urls():
    configured_url = os.getenv("MPIAS_API_URL", "").strip().rstrip("/")
    if configured_url:
        return [configured_url]
    return DEFAULT_API_URLS


def get_active_api_url():
    return st.session_state.get("api_base_url", get_api_urls()[0])


# ==========================================
# BACKEND FUNCTIONS
# ==========================================

def check_backend_health():
    errors = []

    for base_url in get_api_urls():
        try:
            response = httpx.get(
                f"{base_url}/api/v1/health",
                timeout=5.0,
            )
            response.raise_for_status()
            st.session_state["api_base_url"] = base_url
            return response.json(), None
        except httpx.HTTPError as error:
            errors.append(f"{base_url}: {error}")
        except ValueError as error:
            errors.append(f"{base_url}: {error}")

    return None, " | ".join(errors) if errors else "No API URL configured."


def analyze_chest_xray(uploaded_file):

    try:

        response = httpx.post(
            f"{get_active_api_url()}/api/v1/image/analyze",
            files={
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type or "application/octet-stream",
                )
            },
            timeout=120.0,
        )

        response.raise_for_status()

        return response.json(), None

    except httpx.HTTPError as error:

        return None, str(error)

    except ValueError as error:

        return None, str(error)


# ==========================================
# HEADER
# ==========================================

st.title(
    "🏥 Medical Prediction & Image Analysis System"
)

st.caption(
    "AI-powered healthcare research and "
    "medical decision-support prototype"
)

st.warning(
    "Research prototype only. "
    "Not intended for clinical diagnosis or treatment."
)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("MPIAS Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "ANN Medical Prediction",
        "CNN Image Analysis",
        "NLP Clinical Analysis",
        "GenAI Medical Assistant",
        "MCP & Agentic AI",
        "Model Evaluation",
        "Safety & Guardrails",
        "Clinician Case Review",
        "Case Management",
    ],
)


# ==========================================
# SYSTEM STATUS
# ==========================================

st.subheader("System Status")

health, health_error = check_backend_health()

if health:

    st.success("Backend API Connected")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "API Status",
        health.get("status", "Unknown"),
    )

    col2.metric(
        "Version",
        health.get("version", "Unknown"),
    )

    col3.metric(
        "Environment",
        health.get("environment", "Unknown"),
    )

else:

    st.error(
        "Backend is unavailable. "
        "Start FastAPI and refresh this page."
    )

    with st.expander("Connection details"):
        st.code(health_error or "Unknown error")


# ==========================================
# MODULE INFORMATION
# ==========================================

module_descriptions = {

    "Dashboard":
        "Overview of all medical AI modules.",

    "ANN Medical Prediction":
        "Structured health-data prediction using ANN.",

    "CNN Image Analysis":
        "Medical image classification using CNN.",

    "NLP Clinical Analysis":
        "Clinical text processing and entity extraction.",

    "GenAI Medical Assistant":
        "Evidence-grounded medical literature assistance.",

    "MCP & Agentic AI":
        "Controlled AI tool execution and agent workflows.",

    "Model Evaluation":
        "Model performance and quality evaluation.",

    "Safety & Guardrails":
        "Input validation, output safety and human review.",

    "Clinician Case Review":
        "Connected multimodal research analysis for clinician review.",

    "Case Management":
        "Owner-scoped cases, retained uploads, analysis runs, and reviews.",
}

st.divider()

st.subheader(f"Selected Module: {page}")

st.info(module_descriptions[page])


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.subheader("MPIAS Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### ANN Medical Prediction")
        st.write(
            "Predictive modeling using structured "
            "medical datasets."
        )

    with col2:
        st.markdown("### CNN Image Analysis")
        st.write(
            "Chest X-ray image classification "
            "using a convolutional neural network."
        )

    st.markdown("### Additional Modules")

    st.write(
        "- NLP Clinical Analysis\n"
        "- GenAI Medical Assistant\n"
        "- MCP & Agentic AI\n"
        "- Model Evaluation\n"
        "- Safety & Guardrails"
    )


# ==========================================
# CNN IMAGE ANALYSIS
# ==========================================

elif page == "CNN Image Analysis":

    st.subheader("CNN Medical Image Analysis")

    st.warning(
        "Research demonstration only. "
        "This model must not be used to diagnose "
        "or make treatment decisions."
    )

    uploaded_file = st.file_uploader(
        "Upload a chest X-ray research image",
        type=["jpg", "jpeg", "png"],
        key="cnn_image_upload",
    )

    if uploaded_file is not None:

        st.image(
            uploaded_file,
            caption="Uploaded research image",
            width=400,
        )

        if st.button(
            "Run CNN Analysis",
            type="primary",
        ):

            with st.spinner(
                "Analyzing image. Please wait..."
            ):

                result, error = analyze_chest_xray(
                    uploaded_file
                )

            if error:

                st.error(
                    "Image analysis failed. "
                    "Check the backend and trained model."
                )

                with st.expander("Error details"):
                    st.code(error)

            elif result:

                st.subheader("Model Output")

                predicted_class = result.get(
                    "predicted_class",
                    "Unknown",
                )

                st.metric(
                    "Predicted Class",
                    predicted_class,
                )

                class_scores = result.get(
                    "class_scores",
                    {},
                )

                if isinstance(class_scores, dict):

                    st.write("Class Scores")

                    for class_name, score in class_scores.items():

                        try:
                            score_value = float(score)

                            st.write(
                                f"{class_name}: "
                                f"{score_value:.4f}"
                            )

                        except (ValueError, TypeError):
                            st.write(
                                f"{class_name}: {score}"
                            )

                else:

                    st.write(
                        "Class scores:",
                        class_scores,
                    )

                st.info(
                    result.get(
                        "disclaimer",
                        "Research output only. "
                        "Not a clinical diagnosis.",
                    )
                )

# ==========================================
# NLP CLINICAL ANALYSIS
# ==========================================

if page == "NLP Clinical Analysis":

    st.subheader("Clinical Text Analysis")

    st.warning(
        "Research text extraction only. "
        "Not a substitute for clinical review."
    )

    clinical_text = st.text_area(
        "Enter synthetic clinical text",
        height=200,
        placeholder=(
            "Patient reports fever and cough..."
        ),
    )

    use_transformer = st.checkbox(
        "Enable Biomedical Transformer",
        value=False,
    )

    if st.button("Analyze Clinical Text"):

        if not clinical_text.strip():

            st.error("Enter some text.")

        else:

            try:

                response = httpx.post(
                    f"{get_active_api_url()}/api/v1/nlp/analyze",

                    json={
                        "text": clinical_text,
                        "use_transformer": use_transformer,
                    },

                    timeout=180.0,
                )

                response.raise_for_status()

                result = response.json()

                st.success(
                    "NLP processing completed."
                )

                st.subheader("Medical Entities")

                st.json(
                    result["entities"]
                )

                st.subheader("Dosage Extraction")

                st.json(
                    result["dosages"]
                )

                st.subheader("Frequency Extraction")

                st.json(
                    result["frequencies"]
                )

                st.subheader("Measurements")

                st.json(
                    result["measurements"]
                )

                st.subheader("Biomedical Transformer")

                st.json(
                    result["transformer_entities"]
                )

                st.info(
                    result["disclaimer"]
                )

            except httpx.HTTPError as error:

                st.error(
                    f"NLP request failed: {error}"
                )

# ==========================================
# OTHER MODULES
# ==========================================

elif page == "ANN Medical Prediction":

    st.subheader("ANN Medical Prediction")
    st.info(
        "ANN prediction interface will be implemented here."
    )


elif page == "NLP Clinical Analysis":

    st.subheader("NLP Clinical Analysis")
    st.info(
        "Clinical NLP interface will be implemented here."
    )


elif page == "GenAI Medical Assistant":

    st.subheader("GenAI Medical Assistant")
    st.warning(
        "Research prototype only. AI-generated content requires qualified human review before use."
    )

    rag_api_url = f"{get_active_api_url()}/api/v1/rag"
    uploaded_pdf = st.file_uploader(
        "Upload medical research PDF",
        type=["pdf"],
        key="genai_pdf_upload",
    )

    if uploaded_pdf and st.button("Ingest Document", key="genai_ingest"):
        try:
            response = httpx.post(
                f"{rag_api_url}/ingest",
                files={
                    "file": (
                        uploaded_pdf.name,
                        uploaded_pdf.getvalue(),
                        "application/pdf",
                    )
                },
                timeout=180.0,
            )
            response.raise_for_status()
            result = response.json()
            st.success("Document ingestion completed.")
            st.json(result)
            st.session_state["rag_source"] = result.get("filename", uploaded_pdf.name)
        except httpx.HTTPError as error:
            st.error(f"Ingestion failed: {error}")

    question = st.text_area(
        "Ask a question about your uploaded document",
        key="genai_question",
    )

    if st.button("Generate Research Summary", key="genai_ask"):
        if not question.strip():
            st.warning("Enter a research question.")
        elif not st.session_state.get("rag_source"):
            st.warning("Upload and ingest a document first.")
        else:
            try:
                response = httpx.post(
                    f"{rag_api_url}/ask",
                    json={
                        "question": question,
                        "source_name": st.session_state["rag_source"],
                    },
                    timeout=180.0,
                )
                response.raise_for_status()
                result = response.json()
                st.subheader("Preliminary Summary")
                st.write(result.get("answer", ""))
                st.subheader("Retrieved Sources")
                st.json(result.get("citations", []))
                st.warning(
                    "AI-generated research content requires qualified human review before use."
                )
            except httpx.HTTPError as error:
                st.error(f"RAG request failed: {error}")


elif page == "MCP & Agentic AI":

    st.subheader("MCP & Agentic AI")
    st.caption("Plan and run controlled specialist-agent workflows through the MPIAS backend.")

    agents_api = f"{get_active_api_url()}/api/v1/agents"

    try:
        tools_response = httpx.get(f"{agents_api}/tools", timeout=10.0)
        tools_response.raise_for_status()
        tool_catalog = tools_response.json().get("tools", [])
    except httpx.HTTPError as error:
        tool_catalog = []
        st.error(f"Unable to load agent tools: {error}")

    if tool_catalog:
        st.markdown("### Available MCP Tools / Agents")
        st.dataframe(pd.DataFrame(tool_catalog), use_container_width=True, hide_index=True)

    request_text = st.text_area(
        "Agent request",
        placeholder="Example: Analyze this chest x-ray and summarize supporting evidence from uploaded research.",
        key="agent_request",
    )

    col_plan, col_run = st.columns(2)
    plan_clicked = col_plan.button("Create Plan", key="agent_plan")
    run_clicked = col_run.button("Run Agents", type="primary", key="agent_run")

    if plan_clicked or run_clicked:
        if not request_text.strip():
            st.warning("Enter a request for the agent orchestrator.")
        else:
            endpoint = "/run" if run_clicked else "/plan"
            with st.spinner("Contacting agent orchestrator..."):
                try:
                    response = httpx.post(
                        f"{agents_api}{endpoint}",
                        json={"request": request_text, "payloads": {}},
                        timeout=180.0,
                    )
                    response.raise_for_status()
                    result = response.json()
                except httpx.HTTPError as error:
                    st.error(f"Agent request failed: {error}")
                    result = None

            if result:
                if endpoint == "/plan":
                    st.subheader("Execution Plan")
                    st.json(result)
                else:
                    st.subheader("Orchestration Result")
                    st.write(f"Status: {result.get('status', 'unknown')}")
                    st.write(result.get("summary", ""))
                    if result.get("error"):
                        st.error(result.get("error"))
                    st.markdown("### Plan")
                    st.json(result.get("plan", []))
                    st.markdown("### Agent Results")
                    st.json(result.get("results", []))
                    if result.get("human_review_required"):
                        st.warning("Human review is required before acting on agent outputs.")


elif page == "Model Evaluation":

    st.subheader("Model Evaluation")
    st.caption("Operational monitoring metrics from the MPIAS evaluation API.")

    eval_api = f"{get_active_api_url()}/api/v1/evaluation/monitoring"
    try:
        response = httpx.get(eval_api, timeout=10.0)
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPError as error:
        st.error(f"Unable to retrieve evaluation metrics: {error}")
        data = None

    if data:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Runs", data.get("total_runs", 0))
        col2.metric("Successful", data.get("success_count", 0))
        col3.metric("Failed", data.get("failure_count", 0))
        col4.metric("Success Rate", f'{data.get("success_rate", 0) * 100:.1f}%')

        st.divider()
        st.subheader("Component Monitoring")
        components = data.get("components", {})
        if components:
            df = pd.DataFrame.from_dict(components, orient="index")
            df.index.name = "Component"
            st.dataframe(df, use_container_width=True)
            if "average_latency_seconds" in df.columns:
                st.subheader("Average Latency (seconds)")
                st.bar_chart(df["average_latency_seconds"])
        else:
            st.info("No component execution records available yet.")

        st.caption(
            "Operational monitoring only. These metrics do not establish clinical validity."
        )


elif page == "Safety & Guardrails":

    st.subheader("Safety & Guardrails")
    st.caption("Review AI outputs, inspect guardrail status, and test safety checks.")

    safety_api = f"{get_active_api_url()}/api/v1/safety"

    try:
        response = httpx.get(f"{safety_api}/reviews", timeout=10.0)
        response.raise_for_status()
        reviews_payload = response.json()
    except httpx.HTTPError as error:
        reviews_payload = None
        st.error(f"Unable to load safety reviews: {error}")

    if reviews_payload:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Reviews", reviews_payload.get("total", 0))
        c2.metric("Pending", reviews_payload.get("pending", 0))
        c3.metric("Approved", reviews_payload.get("approved", 0))
        c4.metric("Rejected", reviews_payload.get("rejected", 0))

        reviews = reviews_payload.get("reviews", [])
        if reviews:
            st.markdown("### Review Queue")
            summary_rows = []
            for review in reviews:
                summary_rows.append(
                    {
                        "review_id": review.get("review_id"),
                        "status": review.get("status"),
                        "reviewer": review.get("reviewer"),
                        "created_at": review.get("created_at"),
                        "reviewed_at": review.get("reviewed_at"),
                    }
                )
            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            review_ids = [r.get("review_id") for r in reviews if r.get("review_id")]
            selected_id = st.selectbox("Select review", review_ids, key="safety_review_select")
            selected = next((r for r in reviews if r.get("review_id") == selected_id), None)
            if selected:
                st.markdown("### Selected Review")
                st.write(f"Status: {selected.get('status')}")
                st.text_area(
                    "Answer under review",
                    value=selected.get("answer", ""),
                    height=180,
                    disabled=True,
                    key="safety_answer_view",
                )
                with st.form("safety_review_form"):
                    decision = st.selectbox("Decision", ["APPROVED", "REJECTED"], key="safety_decision")
                    reviewer = st.text_input("Reviewer", value=selected.get("reviewer") or "", key="safety_reviewer")
                    comments = st.text_area("Comments", value=selected.get("comments") or "", key="safety_comments")
                    submit = st.form_submit_button("Submit Review Decision")
                if submit:
                    if not reviewer.strip():
                        st.warning("Reviewer name is required.")
                    else:
                        try:
                            decision_response = httpx.post(
                                f"{safety_api}/reviews/{selected_id}/decision",
                                json={
                                    "status": decision,
                                    "reviewer": reviewer.strip(),
                                    "comments": comments.strip(),
                                },
                                timeout=10.0,
                            )
                            decision_response.raise_for_status()
                            st.success(f"Review {selected_id} updated to {decision}. Refresh to see latest status.")
                        except httpx.HTTPError as error:
                            st.error(f"Unable to update review: {error}")
        else:
            st.info("No safety reviews found.")

    st.divider()
    st.markdown("### Guardrail Check")
    guardrail_text = st.text_area(
        "Test text for input/PHI/prompt-injection/output guardrails",
        key="guardrail_test_text",
        height=120,
    )
    if st.button("Run Guardrail Check", key="run_guardrail_check"):
        if not guardrail_text.strip():
            st.warning("Enter text to check.")
        else:
            try:
                response = httpx.post(
                    f"{safety_api}/guardrails/check",
                    json={"text": guardrail_text},
                    timeout=20.0,
                )
                response.raise_for_status()
                result = response.json()
                if result.get("overall_passed"):
                    st.success("All guardrail checks passed.")
                else:
                    st.error("Guardrail flags detected.")
                    st.write(result.get("flags", []))
                st.json(result)
            except httpx.HTTPError as error:
                st.error(f"Guardrail check failed: {error}")

elif page == "Clinician Case Review":

    st.subheader("Clinician Case Review")
    st.warning(
        "Research decision-support draft only. A qualified clinician must "
        "independently review all outputs. This tool does not diagnose or "
        "recommend treatment."
    )
    st.caption(
        "Case uploads are not retained or indexed by this workflow. Multipart "
        "handling may use temporary server storage. Use only in the configured, "
        "access-controlled local environment."
    )

    access_token = st.text_input(
        "Access token",
        type="password",
        help="Obtain a token by logging in through /api/v1/auth/login.",
        key="case_review_access_token",
    )
    case_files = st.file_uploader(
        "Upload X-rays and clinical history",
        type=["jpg", "jpeg", "png", "dcm", "dicom", "pdf", "txt", "csv"],
        accept_multiple_files=True,
        key="clinician_case_files",
    )
    st.caption(
        "DICOM support is limited to single-frame grayscale CR/DX images. "
        "Scanned PDFs require the local Tesseract OCR engine. The ANN runs "
        "only for one CSV row with its eight supported diabetes-risk fields."
    )

    if st.button("Analyze case for clinician review", type="primary"):
        if not access_token.strip():
            st.error("Enter a valid access token.")
        elif not case_files:
            st.error("Upload at least one supported file.")
        else:
            multipart_files = [
                (
                    "files",
                    (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type or "application/octet-stream",
                    ),
                )
                for uploaded_file in case_files
            ]
            try:
                response = httpx.post(
                    f"{get_active_api_url()}/api/v1/cases/analyze",
                    files=multipart_files,
                    headers={
                        "Authorization": f"Bearer {access_token.strip()}",
                    },
                    timeout=300.0,
                )
                response.raise_for_status()
                st.session_state["clinician_case_result"] = response.json()
            except httpx.HTTPStatusError as error:
                st.error(
                    "Case analysis failed: "
                    f"{error.response.status_code} {error.response.text}"
                )
            except httpx.HTTPError as error:
                st.error(f"Unable to contact the case-analysis API: {error}")

    case_result = st.session_state.get("clinician_case_result")
    if case_result:
        st.subheader("Analysis status")
        st.write(case_result.get("status", "unknown"))
        st.json(case_result.get("component_status", {}))

        if case_result.get("cnn_results"):
            st.markdown("### Chest X-ray model outputs")
            st.json(case_result["cnn_results"])
        if case_result.get("ann_result"):
            st.markdown("### ANN diabetes-risk research output")
            st.json(case_result["ann_result"])
        if case_result.get("ann_notes"):
            st.info(" ".join(case_result["ann_notes"]))
        if case_result.get("nlp_result"):
            st.markdown("### Extracted history")
            st.json(case_result["nlp_result"])

        st.markdown("### Draft for clinician review")
        st.write(case_result.get("clinician_review_draft"))
        st.markdown("### Reference citations")
        st.json(case_result.get("citations", {}))
        st.json(
            {
                "citation_validation": case_result.get("citation_validation"),
                "safety_check": case_result.get("safety_check"),
                "human_review_required": case_result.get(
                    "human_review_required"
                ),
                "disclaimer": case_result.get("disclaimer"),
            }
        )

elif page == "Case Management":
    render_case_management()


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "MPIAS | Version 1.0.0 | Development Environment"
)

# End of dashboard