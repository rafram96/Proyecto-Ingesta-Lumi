# -------------------------------------------------------------------------------------------
# STAGE 1: builder - Esta etapa SÍ se ejecutará ahora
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

# !!--- COMANDO DE DEPURACIÓN AGRESIVA (el que nos dará la respuesta) ---!!
RUN echo "Buscando la ruta de tessdata..." && find / -name spa.traineddata 2>/dev/null || echo "Archivo spa.traineddata no encontrado"

# Copia solo requirements.txt para aprovechar el cache de Docker
COPY requirements.txt .

# ... (El resto de la etapa builder, incluyendo pip install y COPY . ., sigue igual)
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# -------------------------------------------------------------------------------------------
# STAGE 2: runner - TEMPORALMENTE MODIFICADO PARA FORZAR EL BUILDER
# -------------------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runner

WORKDIR /app

# !!--- LÍNEA CLAVE PARA FORZAR LA EJECUCIÓN DEL BUILDER ---!!
# Copia un archivo que sabemos que existe en el builder, como requirements.txt
COPY --from=builder /app/requirements.txt /app/requirements.txt

# Las líneas que causan el error siguen comentadas
# COPY --from=builder /opt/venv /opt/venv
# ...
# COPY --from=builder /usr/share/tesseract-ocr/4.00/tessdata /usr/share/tesseract-ocr/4.00/tessdata
# ...

# Comando de prueba para que el stage no esté vacío
RUN echo "Etapa runner en modo de depuración."


# -------------------------------------------------------------------------------------------
# STAGES 3 y 4: api_runner y worker_runner (Sin cambios)
# -------------------------------------------------------------------------------------------
FROM runner AS api_runner
CMD ["echo", "Build de depuración. La app no se iniciará."]

FROM runner AS worker_runner
CMD ["echo", "Build de depuración. El worker no se iniciará."]