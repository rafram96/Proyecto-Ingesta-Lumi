FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    tesseract-ocr \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Solo copia requirements.txt primero (esto es CLAVE para el cache)
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Ahora sí copia el resto del código
COPY . .

EXPOSE 7001

ENV PYTHONPATH=/app
ENV API_PORT=7001
ENV API_HOST=0.0.0.0

CMD ["python", "-m", "infrastructure.api.fastapi_app"]
