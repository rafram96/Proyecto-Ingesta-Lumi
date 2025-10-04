# Stage 1: Build
FROM python:3.12-slim AS build

# Establecer directorio de trabajo
WORKDIR /app

# Instalar dependencias del sistema necesarias para compilación
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copiar archivos de configuración de Python
COPY requirements.txt .

# Crear entorno virtual y instalar dependencias
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Actualizar pip e instalar dependencias
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código fuente
COPY src src
COPY config config
COPY scripts scripts

# Stage 2: Production
FROM python:3.12-slim

# Instalar dependencias del sistema
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Crear usuario no-root
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Establecer directorio de trabajo
WORKDIR /app

# Copiar el entorno virtual del stage de build
COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copiar código fuente
COPY --from=build /app/src src
COPY --from=build /app/config config
COPY --from=build /app/scripts scripts

# Copiar directorio docs
COPY docs/ docs/

# Cambiar ownership
RUN chown -R appuser:appuser /app
USER appuser

# Exponer puerto para la API FastAPI
ENV API_PORT=7001
EXPOSE 7001

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:7001/health || exit 1

# Variables de entorno
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

# Ejecutar la aplicación FastAPI
ENTRYPOINT ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7001"]