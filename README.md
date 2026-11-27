
# Medical Prediction & Image Analysis System

## Project Overview

MPIAS is an AI-powered medical research
and decision-support prototype.

## Core Technologies

- Python
- PyTorch
- FastAPI
- Streamlit
- SQLite for development; PostgreSQL is supported
- Scikit-learn
- NLP
- Generative AI
- RAG
- MCP
- Agentic AI

## Core Modules

1. ANN Medical Prediction
2. CNN Medical Image Analysis
3. NLP Clinical Text Processing
4. Generative AI and RAG
5. Model Context Protocol
6. Agentic AI
7. Model Evaluation
8. AI Guardrails

## Development Environment

- Windows 10
- Python 3.11
- VS Code

## Run locally on Windows

Run these steps from the project root (`D:\MPIAS`). Keep the API, Ollama, and
dashboard terminals open while using the application.

### 1. Create and activate the Python environment

Python 3.11 is the documented development version:

```powershell
if (-not (Test-Path .\venv\Scripts\python.exe)) { py -3.11 -m venv venv }
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, allow scripts for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 2. Configure and install dependencies

Create `.env` from the example only if you do not already have a configured
`.env` file. Review its settings before starting the services:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Scanned-PDF OCR also needs the Tesseract executable. Install it once if it is
not already available:

```powershell
winget install --id UB-Mannheim.TesseractOCR --exact
```

### Optional: retrain the ANN model

The repository includes trained model artifacts, so retraining is not required
for the quick start. If you retrain, do it before starting the API:

```powershell
python scripts\train_ann.py
```

### 3. Start Ollama and make the configured model available

If Ollama is not already running as a service, start it in a separate terminal:

```powershell
ollama serve
```

In another terminal, verify the model configured in `.env` is available. The
example configuration uses `llama3.2`:

```powershell
ollama pull llama3.2
ollama list
```

### 4. Initialize the database

Return to the project root, activate the virtual environment in this terminal,
and initialize the development tables:

```powershell
.\venv\Scripts\Activate.ps1
python -m backend.database.init_db
```

### 5. Start the API

In its own terminal, from the project root:

```powershell
.\venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8001
```

Confirm the API is healthy from another PowerShell terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/api/v1/health
```

Swagger documentation is available at `http://127.0.0.1:8001/docs`.

### 6. Register and log in

Register and log in using `POST /api/v1/auth/register` and
`POST /api/v1/auth/login` in Swagger. Registration accepts an email, full name,
and password; login returns an `access_token`. Paste that token into the
Clinician Case Review or Case Management dashboard.

New accounts receive the `researcher` role. Public registration cannot assign
privileged roles. To create the first administrator for a local development
database, run this once from the project root after configuring `.env`:

```powershell
.\venv\Scripts\Activate.ps1
python -m backend.auth.bootstrap_admin
```

The command prompts for credentials without echoing the password and refuses
to create another administrator if one already exists. Administrators can then
create, update, deactivate, and delete unlinked accounts through the dashboard
or `/api/v1/admin/users`; deletion is refused while the account owns or is
referenced by stored records.

### 7. Index approved RAG references (administrator only)

Before a case workflow can retrieve cited evidence, an administrator may index
approved, non-patient PDF references. Use `POST /api/v1/cases/references` in
Swagger or the dashboard's **Approved References** tab. Authorize with an admin
token and submit the multipart fields:

- `title`: a non-sensitive reference title
- `file`: an approved, non-patient PDF

These references and their embeddings are stored locally, separately from the
research RAG collection. Administrators can list, download, replace/re-index,
and delete them through `/api/v1/cases/references`. Do not index patient
records or unreviewed documents as evidence.

### 8. Start the dashboard and manage a case

In another terminal, from the project root:

```powershell
.\venv\Scripts\Activate.ps1
python -m streamlit run frontend\dashboard.py --server.port 8501
```

Open `http://localhost:8501` and choose **Case Management**. Paste an
authenticated token, create a case, and confirm the data is synthetic or
de-identified before uploading. A case may contain multiple uploads, analysis
runs, and review requests. Owners can edit and manage their cases; completed
reviewed cases cannot be deleted by owners and should be archived or removed by
an administrator. Administrators can access all cases; clinicians/reviewers
can access cases assigned to them.
Reviews are assigned to a specific active clinician/reviewer and only that
reviewer (or an administrator) can decide them.

The case-management API provides:

- Cases: `POST/GET /api/v1/cases`, `GET/PATCH/DELETE /api/v1/cases/{case_id}`
- Uploads: `POST/GET /api/v1/cases/{case_id}/uploads`, file download,
  metadata rename, file replacement, and delete
- Analysis runs: `POST/GET /api/v1/cases/{case_id}/analysis-runs`, read by ID,
  update clinician annotation, and delete
- Reviews: create/list/read/decide/delete under
  `/api/v1/cases/{case_id}/reviews` and `/api/v1/cases/reviews`
- References: list/read/download/replace/delete under
  `/api/v1/cases/references`
- User/role administration: list/read/create/update/delete under
  `/api/v1/admin/users` (administrator only)

Uploads are stored under `private_uploads\cases`; approved reference PDFs are
stored under `private_uploads\references`; case-analysis results and resource
metadata are stored in the configured database. Delete operations remove
linked case uploads and records. Local directories are git-ignored, but this
does not encrypt files or provide secure erasure, backup, access-control, or
retention guarantees.

**Use only synthetic or de-identified examples. Do not upload real patient
records.** The upload flow requires explicit confirmation and rejects some
common identifier patterns in extracted text, but detection is incomplete and
cannot guarantee de-identification. This prototype is not designed or approved
for protected health information (PHI).

The separate **Clinician Case Review** page and `POST /api/v1/cases/analyze`
endpoint perform a one-off analysis without retaining the upload files or case
result. The persistent Case Management workflow stores the files and analysis
output until they are deleted.

Supported inputs are JPEG/PNG, `.dcm`/`.dicom`, PDF, TXT, and CSV. DICOM support
is limited to single-frame grayscale CR/DX radiographs. Scanned PDFs use the
local Tesseract OCR executable. The ANN runs only for exactly one CSV row with
the eight supported diabetes-risk measurements; it is separate from the chest
X-ray model.

The one-off endpoint does not add uploads to either RAG collection. The
persistent workflow keeps source files locally but does not index them in RAG.
The LLM receives structured model/NLP findings and approved reference excerpts,
not the uploaded report text. If no approved references are indexed, the system
reports insufficient evidence instead of generating a cited summary.

Generated content is only a draft for clinician review. It must pass citation
and output checks and does not provide a diagnosis, tests, or treatment
recommendations. This research prototype is not clinically validated and must
not be used to make care decisions.

### 9. Run the tests

From the activated virtual environment and project root:

```powershell
python -m pytest -q
```

### Optional: MLflow experiment tracking

Start these in separate terminals from the project root. MPIAS and the MLflow
dashboard use the same SQLite tracking database:

```powershell
mlflow ui --backend-store-uri "sqlite:///mlruns/mlflow.db" --default-artifact-root "./mlartifacts" --host 127.0.0.1 --port 5000
```

```powershell
.\venv\Scripts\Activate.ps1
python -m streamlit run frontend\mlflow_dashboard.py --server.port 8503
```

## Disclaimer

Research and educational prototype.
Not validated for clinical diagnosis.