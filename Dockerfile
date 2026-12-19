# --- Giai đoạn 1: build giao diện React ---
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# --- Giai đoạn 2: API FastAPI + giao diện đã build ---
FROM python:3.12-slim
ARG IMAGE_SOURCE=https://github.com/vantruong972a-blip/-n-chuy-n-ng-nh
LABEL org.opencontainers.image.source="${IMAGE_SOURCE}"
LABEL org.opencontainers.image.description="MLOps du doan gia xe cu va goi y xe (FastAPI + React)"
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY app ./app
COPY models ./models
COPY reports ./reports
# Tin rao đã làm sạch: nguồn dữ liệu cho /api/recommend và /api/cars/{id}
COPY Data/processed/clean.csv ./Data/processed/clean.csv
COPY Data/images ./Data/images
COPY Data/ingested ./Data/ingested
COPY --from=web /web/dist ./frontend/dist
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
