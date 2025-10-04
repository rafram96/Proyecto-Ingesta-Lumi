FROM python:3.12-slim

# Evita que Python genere archivos .pyc y use stdout/stderr bufferizados
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Establece el directorio de trabajo en el contenedor
WORKDIR /app

# Instala dependencias del sistema (ejemplo: tesseract, libpq para postgres)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    tesseract-ocr \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

  
COPY requirements.txt .

# Instala las dependencias de Python
RUN pip install --no-cache-dir -r requirements.txt

# Copia el resto del código
COPY . .

# Exponer el puerto donde correrá FastAPI
EXPOSE 7001

# Variables de entorno
ENV PYTHONPATH=/app
ENV API_PORT=7001
ENV API_HOST=0.0.0.0

# Comando por defecto: ejecutar FastAPI
CMD ["python", "-m", "infrastructure.api.fastapi_app"]
