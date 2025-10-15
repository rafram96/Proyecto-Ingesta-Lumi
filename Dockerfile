# -------------------------------------------------------------------------------------------
# STAGE 1: builder - Instala todas las dependencias pesadas una sola vez
# -------------------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Instala dependencias del sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    tesseract-ocr \
    tesseract-ocr-spa \
    libpq-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copia solo requirements.txt para aprovechar el cache de Docker
COPY requirements.txt .

# Crea un entorno virtual
ENV VIRTUAL_ENV=/opt/venv
# ¡IMPORTANTE! Asegúrate de que el PATH se actualice en esta etapa para que pip funcione correctamente
ENV PATH="$VIRTUAL_ENV/bin:$PATH" 

# Instala las dependencias de Python
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Copia el código fuente
COPY . .

# -------------------------------------------------------------------------------------------
# STAGE 2: runner - Base común para las imágenes finales
# -------------------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runner

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Copia el entorno virtual pre-construido de la etapa 'builder'
COPY --from=builder /opt/venv /opt/venv

# !!--- ESTA ES LA LÍNEA MÁS IMPORTANTE Y LA SOLUCIÓN ---!!
# Actualiza el PATH en la nueva etapa para que encuentre los ejecutables de Python
ENV PATH="/opt/venv/bin:$PATH"

# Instala solo las librerías de runtime necesarias
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    tesseract-ocr \
    tesseract-ocr-spa \
    && rm -rf /var/lib/apt/lists/*

# Copia el código de la aplicación
COPY --from=builder /app .
ENV PYTHONPATH=/app

# -------------------------------------------------------------------------------------------
# STAGE 3: api_runner - Imagen final para la API FastAPI
# -------------------------------------------------------------------------------------------
FROM runner AS api_runner

EXPOSE 7001
CMD ["uvicorn", "infrastructure.api.fastapi_app:app", "--host", "0.0.0.0", "--port", "7001"]

# -------------------------------------------------------------------------------------------
# STAGE 4: worker_runner - Imagen final para el worker de Celery
# -------------------------------------------------------------------------------------------
FROM runner AS worker_runner

CMD ["celery", "-A", "infrastructure.celery.celery_app", "worker", "--loglevel=INFO"]