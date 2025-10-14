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

# !!--- COMANDO DE DEPURACIÓN AGRESIVA ---!!
# Busca el archivo 'spa.traineddata' en todo el sistema de archivos
RUN echo "Buscando la ruta de tessdata..." && find / -name spa.traineddata 2>/dev/null || echo "Archivo spa.traineddata no encontrado"

# Copia solo requirements.txt para aprovechar el cache de Docker
COPY requirements.txt .

# Crea un entorno virtual
ENV VIRTUAL_ENV=/opt/venv
RUN python3 -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Instala las dependencias de Python
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Copia el código fuente
COPY . .

# -------------------------------------------------------------------------------------------
# STAGE 2: runner - TEMPORALMENTE MODIFICADO PARA DEPURAR
# -------------------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runner

WORKDIR /app

# !!--- LÍNEAS TEMPORALMENTE COMENTADAS PARA EVITAR EL ERROR ---!!
# COPY --from=builder /opt/venv /opt/venv
# ENV PATH="$VIRTUAL_ENV/bin:$PATH"
#
# # Copia los datos de lenguaje de Tesseract (USA LA RUTA QUE ENCONTRASTE)
# COPY --from=builder /usr/share/tesseract-ocr/4.00/tessdata /usr/share/tesseract-ocr/4.00/tessdata
#
# # Instala solo las librerías de runtime
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     libpq5 \
#     tesseract-ocr \
#     && rm -rf /var/lib/apt/lists/*
#
# # Copia el código de la aplicación
# COPY --from=builder /app .
# ENV PYTHONPATH=/app

# Comando de prueba para que el stage no esté vacío
RUN echo "Etapa runner en modo de depuración. No se copia nada."


# -------------------------------------------------------------------------------------------
# STAGE 3: api_runner - TEMPORALMENTE MODIFICADO
# -------------------------------------------------------------------------------------------
FROM runner AS api_runner

CMD ["echo", "Build de depuración. La app no se iniciará."]

# -------------------------------------------------------------------------------------------
# STAGE 4: worker_runner - TEMPORALMENTE MODIFICADO
# -------------------------------------------------------------------------------------------
FROM runner AS worker_runner

CMD ["echo", "Build de depuración. El worker no se iniciará."]