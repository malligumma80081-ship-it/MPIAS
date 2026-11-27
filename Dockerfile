
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/mpias \
    HF_HOME=/home/mpias/.cache/huggingface

WORKDIR /app

# System dependencies for OpenCV and Tesseract OCR
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        tesseract-ocr \
        tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 mpias \
    && useradd --system --uid 10001 --gid mpias \
        --create-home --home-dir /home/mpias \
        --shell /usr/sbin/nologin mpias

# Python dependencies
COPY requirements.txt .

RUN python -m pip install --upgrade pip \
    && python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch>=2.4" "torchvision>=0.19" \
    && python -m pip install -r requirements.txt

# Copy MPIAS source code
COPY --chown=mpias:mpias . .

# Create persistent-data mount points
RUN mkdir -p \
        /data \
        /app/private_uploads \
        /app/vector_db \
        /home/mpias/.cache/huggingface \
    && chown -R mpias:mpias \
        /data \
        /app/private_uploads \
        /app/vector_db \
        /home/mpias/.cache

USER mpias

EXPOSE 8001 8501

# Default service: FastAPI
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8001"]
