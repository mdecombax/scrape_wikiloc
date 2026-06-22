FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY templates/ templates/
COPY static/ static/

EXPOSE 8080

# 1 worker = une seule copie des matrices numpy en mémoire ;
# 4 threads pour la concurrence (numpy libère le GIL sur les matmul) ;
# timeout 300 pour couvrir le cold start (download GCS + mean-pooling).
CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:8080", "--workers", "1", "--threads", "4", "--timeout", "300"]
