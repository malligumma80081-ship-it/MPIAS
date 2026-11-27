import os

import httpx
import pandas as pd
import streamlit as st


def _api_base_url():
    configured_url = os.getenv("MPIAS_API_URL", "").strip().rstrip("/")
    if configured_url:
        return st.session_state.get("api_base_url", configured_url)
    return st.session_state.get(
        "api_base_url",
        "http://127.0.0.1:8001",
    )


def _request(token: str, method: str, path: str, **kwargs):
    response = httpx.request(
        method,
        f"{_api_base_url()}/api/v1/{path.lstrip('/')}",
        headers={"Authorization": f"Bearer {token}"},
        timeout=120.0,
        **kwargs,
    )
    response.raise_for_status()
    return response


def _report_error(action: str, error: httpx.HTTPError):
    if isinstance(error, httpx.HTTPStatusError):
        st.error(
            f"{action}: {error.response.status_code} "
            f"{error.response.text}"
        )
    else:
        st.error(f"{action}: {error}")


def _cases_tab(token: str, user: dict):
    st.markdown("#### Create a case")
    with st.form("case_workspace_create"):
        title = st.text_input("Case title")
        notes = st.text_area("Non-identifying notes")
        confirmed = st.checkbox(
            "I confirm this case contains only synthetic or de-identified data."
        )
        create = st.form_submit_button("Create case", disabled=not confirmed)
    if create:
        try:
            response = _request(
                token,
                "POST",
                "cases",
                json={
                    "title": title,
                    "notes": notes or None,
                    "synthetic_data_confirmed": confirmed,
                },
            )
            st.success(f"Created case {response.json()['case_id']}.")
            st.rerun()
        except httpx.HTTPError as error:
            _report_error("Could not create case", error)

    try:
        cases = _request(token, "GET", "cases").json()
    except httpx.HTTPError as error:
        _report_error("Could not load cases", error)
        return
    if not cases:
        st.info("No cases are available for this account.")
        return

    case_map = {
        f"{item['title']} ({item['case_id'][:8]})": item for item in cases
    }
    selected_label = st.selectbox("Select a case", list(case_map))
    selected = case_map[selected_label]
    case_id = selected["case_id"]
    can_edit_case = (
        user.get("role") == "admin"
        or selected["owner_user_id"] == user.get("id")
    )
    if not can_edit_case:
        st.info("This assigned case is read-only except for review annotations.")
    st.caption(
        f"Status: {selected['status']} · Files: {selected['upload_count']} · "
        f"Analysis runs: {selected['analysis_run_count']}"
    )

    with st.form(f"case_update_{case_id}"):
        updated_title = st.text_input(
            "Title",
            value=selected["title"],
            disabled=not can_edit_case,
        )
        updated_notes = st.text_area(
            "Notes",
            value=selected.get("notes") or "",
            disabled=not can_edit_case,
        )
        updated_status = st.selectbox(
            "Case status",
            ["open", "archived"],
            index=0 if selected["status"] == "open" else 1,
            disabled=not can_edit_case,
        )
        update = st.form_submit_button(
            "Save case changes",
            disabled=not can_edit_case,
        )
    if update:
        try:
            _request(
                token,
                "PATCH",
                f"cases/{case_id}",
                json={
                    "title": updated_title,
                    "notes": updated_notes or None,
                    "status": updated_status,
                },
            )
            st.success("Case updated.")
            st.rerun()
        except httpx.HTTPError as error:
            _report_error("Could not update case", error)

    confirm_delete = st.checkbox(
        "I understand deleting this case also deletes its files, runs, and reviews.",
        key=f"case_delete_confirm_{case_id}",
        disabled=not can_edit_case,
    )
    if st.button(
        "Delete case",
        key=f"delete_case_{case_id}",
        disabled=not confirm_delete or not can_edit_case,
    ):
        try:
            _request(token, "DELETE", f"cases/{case_id}")
            st.success("Case and linked records deleted.")
            st.rerun()
        except httpx.HTTPError as error:
            _report_error("Could not delete case", error)

    st.divider()
    st.markdown("#### Case uploads")
    st.warning(
        "Upload only synthetic or de-identified samples. The automated "
        "identifier check is incomplete and does not guarantee de-identification."
    )
    files = st.file_uploader(
        "Add files",
        type=["jpg", "jpeg", "png", "dcm", "dicom", "pdf", "txt", "csv"],
        accept_multiple_files=True,
        key=f"case_files_{case_id}",
        disabled=not can_edit_case,
    )
    upload_confirmed = st.checkbox(
        "I confirm every selected file is synthetic or de-identified.",
        key=f"case_upload_confirm_{case_id}",
        disabled=not can_edit_case,
    )
    if st.button(
        "Upload selected files",
        key=f"upload_case_files_{case_id}",
        disabled=not files or not upload_confirmed or not can_edit_case,
    ):
        try:
            for uploaded in files:
                _request(
                    token,
                    "POST",
                    f"cases/{case_id}/uploads",
                    data={"synthetic_data_confirmed": "true"},
                    files={
                        "file": (
                            uploaded.name,
                            uploaded.getvalue(),
                            uploaded.type or "application/octet-stream",
                        )
                    },
                )
            st.success("Uploads stored for this case.")
            st.rerun()
        except httpx.HTTPError as error:
            _report_error("Could not upload file", error)

    try:
        uploads = _request(token, "GET", f"cases/{case_id}/uploads").json()
    except httpx.HTTPError as error:
        _report_error("Could not load uploads", error)
        uploads = []
    for upload in uploads:
        with st.expander(
            f"{upload['filename']} · {upload['file_type']} · "
            f"{upload['size_bytes']} bytes"
        ):
            download_key = f"case_upload_bytes_{upload['upload_id']}"
            if st.button(
                "Prepare download",
                key=f"prepare_download_{upload['upload_id']}",
            ):
                try:
                    file_response = _request(
                        token,
                        "GET",
                        f"cases/{case_id}/uploads/{upload['upload_id']}/file",
                    )
                    st.session_state[download_key] = file_response.content
                except httpx.HTTPError as error:
                    _report_error("Could not retrieve upload", error)
            if download_key in st.session_state:
                st.download_button(
                    "Download file",
                    st.session_state[download_key],
                    file_name=upload["filename"],
                    key=f"download_upload_{upload['upload_id']}",
                )
            with st.form(f"rename_upload_{upload['upload_id']}"):
                new_filename = st.text_input(
                    "Display filename",
                    value=upload["filename"],
                    disabled=not can_edit_case,
                )
                rename = st.form_submit_button(
                    "Rename",
                    disabled=not can_edit_case,
                )
            if rename:
                try:
                    _request(
                        token,
                        "PATCH",
                        f"cases/{case_id}/uploads/{upload['upload_id']}",
                        json={"filename": new_filename},
                    )
                    st.success("Upload renamed.")
                    st.rerun()
                except httpx.HTTPError as error:
                    _report_error("Could not rename upload", error)
            replacement = st.file_uploader(
                "Replace file",
                type=["jpg", "jpeg", "png", "dcm", "dicom", "pdf", "txt", "csv"],
                key=f"replace_upload_{upload['upload_id']}",
                disabled=not can_edit_case,
            )
            replace_confirmed = st.checkbox(
                "Replacement is synthetic or de-identified.",
                key=f"replace_confirm_{upload['upload_id']}",
                disabled=not can_edit_case,
            )
            if st.button(
                "Replace stored file",
                key=f"replace_button_{upload['upload_id']}",
                disabled=not replacement or not replace_confirmed or not can_edit_case,
            ) and replacement is not None:
                try:
                    _request(
                        token,
                        "PUT",
                        f"cases/{case_id}/uploads/{upload['upload_id']}/file",
                        data={"synthetic_data_confirmed": "true"},
                        files={
                            "file": (
                                replacement.name,
                                replacement.getvalue(),
                                replacement.type or "application/octet-stream",
                            )
                        },
                    )
                    st.success("Upload replaced.")
                    st.rerun()
                except httpx.HTTPError as error:
                    _report_error("Could not replace upload", error)
            if st.button(
                "Delete upload",
                key=f"delete_upload_{upload['upload_id']}",
                disabled=not can_edit_case,
            ):
                try:
                    _request(
                        token,
                        "DELETE",
                        f"cases/{case_id}/uploads/{upload['upload_id']}",
                    )
                    st.success("Upload deleted.")
                    st.rerun()
                except httpx.HTTPError as error:
                    _report_error("Could not delete upload", error)

    if st.button(
        "Run ANN/CNN/NLP/RAG analysis",
        key=f"analyze_{case_id}",
        disabled=not can_edit_case,
    ):
        try:
            _request(token, "POST", f"cases/{case_id}/analysis-runs")
            st.success("Analysis run saved.")
            st.rerun()
        except httpx.HTTPError as error:
            _report_error("Analysis failed", error)

    try:
        runs = _request(
            token,
            "GET",
            f"cases/{case_id}/analysis-runs",
        ).json()
    except httpx.HTTPError as error:
        _report_error("Could not load analysis runs", error)
        runs = []
    if runs:
        st.markdown("#### Analysis runs")
        run_map = {
            f"{run['created_at']} · {run['status']} · {run['analysis_run_id'][:8]}": run
            for run in runs
        }
        selected_run = st.selectbox(
            "Select analysis run",
            list(run_map),
            key=f"run_select_{case_id}",
        )
        run = run_map[selected_run]
        st.json(run["result"])
        with st.form(f"annotation_{run['analysis_run_id']}"):
            annotation = st.text_area(
                "Clinician annotation",
                value=run.get("clinician_annotation") or "",
                max_chars=4000,
            )
            save_annotation = st.form_submit_button("Save annotation")
        if save_annotation:
            try:
                _request(
                    token,
                    "PATCH",
                    f"cases/{case_id}/analysis-runs/{run['analysis_run_id']}",
                    json={"clinician_annotation": annotation or None},
                )
                st.success("Annotation saved; generated model output remains unchanged.")
                st.rerun()
            except httpx.HTTPError as error:
                _report_error("Could not save annotation", error)

        try:
            reviewers = _request(token, "GET", "cases/reviewers").json()
        except httpx.HTTPError as error:
            _report_error("Could not load reviewers", error)
            reviewers = []
        reviewers = [
            item for item in reviewers if item["user_id"] != user.get("id")
        ]
        if reviewers and can_edit_case:
            reviewer_map = {
                f"{item['full_name']} ({item['role']}, ID {item['user_id']})": item
                for item in reviewers
            }
            reviewer_label = st.selectbox(
                "Assign review to",
                list(reviewer_map),
                key=f"reviewer_select_{case_id}_{run['analysis_run_id']}",
            )
            if st.button(
                "Request clinician review",
                key=f"request_review_{run['analysis_run_id']}",
            ):
                try:
                    _request(
                        token,
                        "POST",
                        f"cases/{case_id}/reviews",
                        json={
                            "analysis_run_id": run["analysis_run_id"],
                            "reviewer_user_id": reviewer_map[reviewer_label]["user_id"],
                        },
                    )
                    st.success("Review assigned.")
                    st.rerun()
                except httpx.HTTPError as error:
                    _report_error("Could not request review", error)
        if (
            can_edit_case
            and st.button(
                "Delete analysis run",
                key=f"delete_run_{run['analysis_run_id']}",
            )
        ):
            try:
                _request(
                    token,
                    "DELETE",
                    f"cases/{case_id}/analysis-runs/{run['analysis_run_id']}",
                )
                st.success("Analysis run deleted.")
                st.rerun()
            except httpx.HTTPError as error:
                _report_error("Could not delete analysis run", error)


def _reviews_tab(token: str, user: dict):
    try:
        reviews = _request(token, "GET", "cases/reviews").json()
    except httpx.HTTPError as error:
        _report_error("Could not load case reviews", error)
        return
    if not reviews:
        st.info("No case reviews are assigned or requested for this account.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Review ID": item["review_id"],
                    "Case ID": item["case_id"],
                    "Run ID": item["analysis_run_id"],
                    "Status": item["status"],
                    "Reviewer ID": item["reviewer_user_id"],
                    "Request comments": item.get("request_comments"),
                    "Review comments": item.get("review_comments"),
                }
                for item in reviews
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    for item in reviews:
        with st.expander(f"{item['status'].title()} review · {item['review_id']}"):
            if item["status"] == "pending" and (
                user.get("role") in {"clinician", "reviewer", "admin"}
                and (
                    user.get("role") == "admin"
                    or item["reviewer_user_id"] == user.get("id")
                )
            ):
                with st.form(f"decide_review_{item['review_id']}"):
                    decision = st.selectbox(
                        "Decision",
                        ["approved", "rejected"],
                        key=f"decision_{item['review_id']}",
                    )
                    comments = st.text_area(
                        "Review comments",
                        key=f"review_comments_{item['review_id']}",
                    )
                    submit = st.form_submit_button("Save decision")
                if submit:
                    try:
                        _request(
                            token,
                            "PATCH",
                            f"cases/reviews/{item['review_id']}",
                            json={"status": decision, "comments": comments or None},
                        )
                        st.success("Review decision saved.")
                        st.rerun()
                    except httpx.HTTPError as error:
                        _report_error("Could not save review decision", error)
            if (
                user.get("role") == "admin"
                or (
                    item["requested_by_user_id"] == user.get("id")
                    and item["status"] == "pending"
                )
            ) and st.button(
                    "Delete review request",
                    key=f"delete_review_{item['review_id']}",
            ):
                try:
                    _request(
                        token,
                        "DELETE",
                        f"cases/reviews/{item['review_id']}",
                    )
                    st.success("Review deleted.")
                    st.rerun()
                except httpx.HTTPError as error:
                    _report_error("Could not delete review", error)


def _references_tab(token: str, user: dict):
    st.caption("Approved reference PDFs are shared evidence, not patient uploads.")
    if user.get("role") == "admin":
        with st.form("reference_create", clear_on_submit=True):
            title = st.text_input("Reference title")
            reference_pdf = st.file_uploader(
                "Approved PDF",
                type=["pdf"],
                key="reference_create_pdf",
            )
            create = st.form_submit_button("Index reference")
        if create:
            if not reference_pdf:
                st.warning("Select a PDF.")
            else:
                try:
                    _request(
                        token,
                        "POST",
                        "cases/references",
                        data={"title": title},
                        files={
                            "file": (
                                reference_pdf.name,
                                reference_pdf.getvalue(),
                                reference_pdf.type or "application/pdf",
                            )
                        },
                    )
                    st.success("Reference indexed.")
                    st.rerun()
                except httpx.HTTPError as error:
                    _report_error("Could not index reference", error)
    try:
        references = _request(token, "GET", "cases/references").json()
    except httpx.HTTPError as error:
        _report_error("Could not load references", error)
        return
    if not references:
        st.info("No approved references are indexed.")
        return
    st.dataframe(
        pd.DataFrame(references),
        use_container_width=True,
        hide_index=True,
    )
    if user.get("role") == "admin":
        reference_map = {item["reference_id"]: item for item in references}
        reference_id = st.selectbox(
            "Select a reference to replace or delete",
            list(reference_map),
        )
        reference = reference_map[reference_id]
        with st.form(f"reference_replace_{reference_id}"):
            new_title = st.text_input("Updated title", value=reference["title"])
            replacement = st.file_uploader(
                "Replacement PDF",
                type=["pdf"],
                key=f"reference_pdf_{reference_id}",
            )
            replace = st.form_submit_button("Replace and re-index")
        if replace:
            if not replacement:
                st.warning("Select a replacement PDF.")
            else:
                try:
                    _request(
                        token,
                        "PUT",
                        f"cases/references/{reference_id}",
                        data={"title": new_title},
                        files={
                            "file": (
                                replacement.name,
                                replacement.getvalue(),
                                replacement.type or "application/pdf",
                            )
                        },
                    )
                    st.success("Reference replaced and re-indexed.")
                    st.rerun()
                except httpx.HTTPError as error:
                    _report_error("Could not replace reference", error)
        if st.button("Delete reference", key=f"delete_reference_{reference_id}"):
            try:
                _request(token, "DELETE", f"cases/references/{reference_id}")
                st.success("Reference and indexed chunks deleted.")
                st.rerun()
            except httpx.HTTPError as error:
                _report_error("Could not delete reference", error)


def _admin_users_tab(token: str, user: dict):
    if user.get("role") != "admin":
        st.info("Only administrators can manage user accounts and roles.")
        return
    with st.form("admin_create_user", clear_on_submit=True):
        email = st.text_input("Email")
        full_name = st.text_input("Full name")
        password = st.text_input("Temporary password", type="password")
        role = st.selectbox(
            "Role",
            ["researcher", "clinician", "reviewer", "admin"],
        )
        create = st.form_submit_button("Create user")
    if create:
        try:
            _request(
                token,
                "POST",
                "admin/users",
                json={
                    "email": email,
                    "full_name": full_name,
                    "password": password,
                    "role": role,
                },
            )
            st.success("User created.")
            st.rerun()
        except httpx.HTTPError as error:
            _report_error("Could not create user", error)
    try:
        users = _request(token, "GET", "admin/users").json()
    except httpx.HTTPError as error:
        _report_error("Could not load users", error)
        return
    st.dataframe(pd.DataFrame(users), use_container_width=True, hide_index=True)
    if not users:
        return
    user_map = {
        f"{item['email']} · {item['role']} · ID {item['id']}": item
        for item in users
    }
    selected_label = st.selectbox("Select account", list(user_map))
    selected = user_map[selected_label]
    with st.form(f"admin_update_user_{selected['id']}"):
        updated_name = st.text_input("Full name", value=selected["full_name"])
        updated_email = st.text_input("Email", value=selected["email"])
        updated_role = st.selectbox(
            "Role",
            ["researcher", "clinician", "reviewer", "admin"],
            index=["researcher", "clinician", "reviewer", "admin"].index(
                selected["role"]
            ),
        )
        active = st.checkbox("Account active", value=selected["is_active"])
        new_password = st.text_input(
            "New password (leave blank to keep current)",
            type="password",
        )
        update = st.form_submit_button("Update account")
    if update:
        payload = {
            "full_name": updated_name,
            "email": updated_email,
            "role": updated_role,
            "is_active": active,
        }
        if new_password:
            payload["password"] = new_password
        try:
            _request(
                token,
                "PATCH",
                f"admin/users/{selected['id']}",
                json=payload,
            )
            st.success("User updated.")
            st.rerun()
        except httpx.HTTPError as error:
            _report_error("Could not update user", error)
    if selected["id"] != user.get("id") and st.button(
        "Delete account",
        key=f"admin_delete_user_{selected['id']}",
    ):
        try:
            _request(token, "DELETE", f"admin/users/{selected['id']}")
            st.success("User deleted.")
            st.rerun()
        except httpx.HTTPError as error:
            _report_error("Could not delete user", error)


def render_case_management():
    st.subheader("Case Management")
    st.error(
        "Local synthetic/de-identified prototype only. Do not upload real "
        "patient records. File storage and analysis results are retained on "
        "this machine; this system is not clinically validated or PHI-ready."
    )
    token = st.text_input(
        "Access token",
        type="password",
        help="Obtain a token by logging in through /api/v1/auth/login.",
        key="case_workspace_access_token",
    )
    if not token.strip():
        st.info("Enter an authenticated API token to manage cases.")
        return
    try:
        user = _request(token.strip(), "GET", "auth/me").json()
    except httpx.HTTPError as error:
        _report_error("Authentication failed", error)
        return
    st.caption(f"Signed in as {user['full_name']} · role: {user['role']}")
    cases_tab, reviews_tab, references_tab, users_tab = st.tabs(
        ["Cases", "Reviews", "Approved References", "Users & Roles"]
    )
    with cases_tab:
        _cases_tab(token.strip(), user)
    with reviews_tab:
        _reviews_tab(token.strip(), user)
    with references_tab:
        _references_tab(token.strip(), user)
    with users_tab:
        _admin_users_tab(token.strip(), user)
