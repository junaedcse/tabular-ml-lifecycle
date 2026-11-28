FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . uvicorn
RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8080
# MLFLOW_TRACKING_URI must point at the registry holding the `champion` alias
CMD ["uvicorn", "shiprisk.serve:app", "--host", "0.0.0.0", "--port", "8080"]
