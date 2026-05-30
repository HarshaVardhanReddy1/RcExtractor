# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Builder stage: install dependencies into an isolated prefix.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /install

# Set to "true" to also install the OCR engine dependencies (heavier image).
ARG INSTALL_OCR=false

COPY requirements.txt requirements-ocr.txt ./
RUN pip install --prefix=/install/deps -r requirements.txt && \
    if [ "$INSTALL_OCR" = "true" ]; then \
        pip install --prefix=/install/deps -r requirements-ocr.txt ; \
    fi

# ---------------------------------------------------------------------------
# Runtime stage: copy only what is needed and run as a non-root user.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

# libgl/libglib are required by OpenCV (a PaddleOCR dependency).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY --from=builder /install/deps /usr/local
COPY app ./app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
