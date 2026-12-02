FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt && pip check
COPY src src
COPY sql sql
COPY tests tests
COPY pyproject.toml ./
RUN mkdir -p /app/data
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "src/app.py", "--server.address=0.0.0.0", "--server.headless=true"]
