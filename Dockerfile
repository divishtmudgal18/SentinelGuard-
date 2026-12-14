FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-api.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home sentinel
COPY --chown=sentinel:sentinel sentinel ./sentinel
COPY --chown=sentinel:sentinel artifacts ./artifacts
COPY --chown=sentinel:sentinel .streamlit ./.streamlit
COPY --chown=sentinel:sentinel dashboard.py ./
USER sentinel
CMD ["python", "-m", "uvicorn", "sentinel.api:app", "--host", "0.0.0.0", "--port", "8000"]
