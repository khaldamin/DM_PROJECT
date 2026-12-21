FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CUPID_ENV=production \
    CUPID_DEBUG=0 \
    CUPID_HOST=0.0.0.0 \
    CUPID_PORT=5000

WORKDIR /app

# XGBoost uses the OpenMP runtime on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY src ./src
COPY templates ./templates
COPY static ./static
COPY results/best_model.pkl results/preprocessor.pkl results/summary.json results/model_comparison.csv ./results/
COPY results/tables/clustering_comparison.csv ./results/tables/
COPY data/processed/cupid_algorithm_dataset.csv ./data/processed/

EXPOSE 5000

CMD ["gunicorn", "--workers", "1", "--bind", "0.0.0.0:5000", "app:app"]
