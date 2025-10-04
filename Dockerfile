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
    && rm -rf /var/lib/apt/lists/*

  
COPY requirements.txt .

# Instala las dependencias de Python
RUN pip install --no-cache-dir -r requirements.txt

# Copia el resto del código
COPY . .

# Exponer el puerto donde correrá FastAPI
EXPOSE 8003

# Comando por defecto: uvicorn (FastAPI)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003", "--reload"]
