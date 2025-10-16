# Sistema RAG (Retrieval-Augmented Generation) - Grupo 3

Sistema de procesamiento de documentos y generación de respuestas usando arquitectura hexagonal, LangChain, Ollama y PostgreSQL con pgvector.

## 📋 Tabla de Contenidos

- [Características](#características)
- [Arquitectura](#arquitectura)
- [Tecnologías](#tecnologías)
- [Configuración del Entorno](#configuración-del-entorno)
- [Despliegue](#despliegue)
- [CI/CD Pipeline](#cicd-pipeline)
- [Desarrollo Local](#desarrollo-local)
- [Troubleshooting](#troubleshooting)

## ✨ Características

- **Procesamiento de Documentos PDF**: Extracción de texto, OCR con Tesseract para documentos escaneados
- **Embeddings Semánticos**: Generación de embeddings usando Ollama (modelo nomic-embed-text)
- **Búsqueda por Similitud**: Búsqueda vectorial usando pgvector en PostgreSQL
- **Generación de Respuestas**: LLM local usando Ollama (modelo llama3.2)
- **Procesamiento Asíncrono**: Celery workers para procesamiento en segundo plano
- **API REST**: FastAPI con endpoints para carga de documentos y consultas
- **Almacenamiento de Objetos**: MinIO para almacenar PDFs originales

## 🏗️ Arquitectura

Este proyecto sigue la **Arquitectura Hexagonal (Ports and Adapters)**:

```
rag-system/
├── core/                          # Lógica de negocio (dominio)
│   ├── entities/                  # Entidades del dominio
│   ├── ports/                     # Interfaces (contratos)
│   │   ├── input/                 # Casos de uso (input ports)
│   │   └── output/                # Servicios externos (output ports)
│   └── use_cases/                 # Implementación de casos de uso
│
├── adapters/                      # Implementaciones de puertos
│   ├── input/                     # Adaptadores de entrada
│   │   └── api/                   # API REST (FastAPI)
│   └── output/                    # Adaptadores de salida
│       ├── database/              # Repositorios (PostgreSQL)
│       ├── embedding/             # Servicios de embeddings
│       ├── llm/                   # Servicios LLM (Ollama)
│       └── minio/                 # Almacenamiento de objetos
│
└── infrastructure/                # Configuración e infraestructura
    ├── api/                       # Configuración FastAPI
    ├── celery/                    # Configuración Celery
    └── database/                  # Modelos SQLAlchemy
```

## 🛠️ Tecnologías

### Backend
- **Python 3.13**: Lenguaje principal
- **FastAPI 0.115.0**: Framework web asíncrono
- **Pydantic 2.10.3**: Validación de datos
- **SQLAlchemy 2.0.36**: ORM con soporte para tipos Mapped
- **Celery 5.4.0**: Cola de tareas asíncrona

### LLM y Embeddings
- **Ollama**: Servidor LLM local
  - `llama3.2:latest`: Modelo de generación de texto
  - `nomic-embed-text`: Modelo de embeddings (768 dimensiones)
- **LangChain 0.3.13**: Framework de orquestación LLM

### Base de Datos
- **PostgreSQL**: Base de datos principal (VPS UTEC: 213.199.42.57)
- **pgvector 0.3.6**: Extensión para búsqueda vectorial
- **Redis**: Cache y broker de Celery (VPS UTEC: 213.199.42.57)

### Almacenamiento
- **MinIO 7.2.10**: Almacenamiento S3-compatible para PDFs

### DevOps
- **Docker**: Contenedorización
- **Docker Compose**: Orquestación local y producción
- **GitLab CI/CD**: Pipeline automatizado
- **Multi-stage Dockerfile**: Builds optimizados

## ⚙️ Configuración del Entorno

### Variables de Entorno

Las variables se configuran en:
- **Desarrollo local**: `.env.local.docker` (usar `docker-compose.yml`)
- **Producción**: Configuradas en GitLab CI/CD variables (ver `.env.production.template`)

### Servicios Remotos (VPS UTEC)

```bash
# PostgreSQL
Host: 213.199.42.57:5432
Database: utec_db
Schema: group3_schema
User: group3_user
Password: [Configurar en GitLab CI/CD]

# Redis
Host: 213.199.42.57:6379
```

### Servicios Locales (Docker)

```bash
# API FastAPI
Puerto: 7001

# MinIO
API: 9000
Console: 9001
Credenciales: minioadmin/minioadmin

# Ollama
Puerto: 11434
Modelos: llama3.2:latest, nomic-embed-text
```

## 🚀 Despliegue

### Despliegue Automático (GitLab CI/CD)

El pipeline se ejecuta automáticamente en push a `main` o `develop`:

1. **build-test**: Crea virtualenv, instala dependencias, ejecuta tests
2. **docker-build**: Construye imágenes multi-stage (api_runner, worker_runner)
3. **deploy**: Despliega servicios usando `docker-compose.production.yml`
4. **verify**: Verifica health checks de todos los servicios

El pipeline está optimizado para ejecutarse en ~15-20 minutos.

### Despliegue Manual (si necesario)

```bash
# En el servidor VPS (vía GitLab Runner)
# Crear archivo .env.production con las variables necesarias
docker compose --env-file .env.production --project-name rag-group3 up -d
```

### Diferencias Desarrollo vs Producción

El mismo archivo `docker-compose.yml` se usa para ambos entornos, controlado por variables de entorno:

| Aspecto | Desarrollo (`.env.local.docker`) | Producción (`.env.production`) |
|---------|----------------------------------|-------------------------------|
| **Imágenes** | Build local (`image` vacío) | Registry (`$API_IMAGE`, `$WORKER_IMAGE`) |
| **Volúmenes** | Código montado (`.:/app`) | Sin montaje (`/dev/null`) |
| **Restart** | `no` (manual) | `unless-stopped` (automático) |
| **Healthcheck** | Start period: 30s | Start period: 90s |
| **Log Level** | `DEBUG` | `INFO` |
| **Nombres** | Sufijo `_dev` | Sufijo `_group3` |

### Healthchecks en Producción

El archivo `docker-compose.yml` incluye healthchecks para cada servicio:

- **Ollama**: Verifica `/api/tags` endpoint
- **MinIO**: Verifica `/minio/health/live` endpoint
- **API**: Verifica `/health` endpoint (90s de start_period)
- **Worker**: Verifica comando `celery inspect ping` (90s de start_period)

Los servicios API y Worker esperan a que Ollama y MinIO estén saludables antes de iniciar (`depends_on` con `service_healthy`).

## 💻 Desarrollo Local

### Prerequisitos

- Docker y Docker Compose
- Python 3.13 (opcional, solo si quieres ejecutar fuera de Docker)

### Iniciar Entorno de Desarrollo

```bash
# 1. Clonar repositorio
git clone <repo-url>
cd rag-system

# 2. Copiar y configurar variables de entorno
cp .env.local.docker .env.local
# Editar .env.local con tus credenciales (POSTGRES_PASSWORD)

# 3. Iniciar servicios con Docker Compose
docker compose --env-file .env.local up -d

# 4. Ver logs
docker compose logs -f api
docker compose logs -f worker

# 5. Verificar salud de servicios
curl http://localhost:7001/health
```

### Ejecutar Tests

```bash
# Dentro del contenedor
docker compose exec api pytest

# Localmente (requiere virtualenv)
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
pip install -r requirements.txt
pytest
```

### Detener Servicios

```bash
docker compose down
```

## 🐛 Troubleshooting

### Los contenedores se reinician constantemente

**Síntomas**: Worker o API muestran estado "Restarting (X)"

**Soluciones**:
1. Verificar logs detallados:
   ```bash
   docker logs <container_name> --tail 100
   ```

2. Verificar conectividad a servicios remotos:
   ```bash
   # Desde el contenedor
   docker exec <container_name> ping 213.199.42.57
   docker exec <container_name> nc -zv 213.199.42.57 5432
   docker exec <container_name> nc -zv 213.199.42.57 6379
   ```

3. Verificar que Ollama está listo:
   ```bash
   docker logs rag_ollama_group3 | grep "ready"
   ```

### Verificar healthchecks:
   ```bash
   docker compose ps
   ```

### Health check de API falla en el pipeline

**Causa**: Los servicios necesitan tiempo para inicializar (especialmente Ollama al descargar modelos)

**Solución**: El pipeline ahora espera 90 segundos antes de verificar health checks y hace 10 intentos con intervalos de 10 segundos.

### Error "ModuleNotFoundError" en imports

**Causa**: Paquetes no instalados o virtualenv no activado en Dockerfile

**Solución**: 
1. Verificar que `requirements.txt` incluye el paquete
2. Asegurar que en Dockerfile se usa:
   ```dockerfile
   RUN python3 -m venv /opt/venv
   ENV PATH="/opt/venv/bin:$PATH"
   RUN pip install --no-cache-dir -r requirements.txt
   ```

### Conflictos de Pydantic v1/v2

**Síntomas**: `TypeError: ForwardRef._evaluate() missing 1 required...`

**Solución**: Todas las dependencias deben usar Pydantic 2.x:
- LangChain >= 0.3.13
- FastAPI >= 0.115.0
- SQLAlchemy >= 2.0.36

### MinIO no accesible desde containers

**Causa**: Problemas de red entre contenedores

**Solución**: Usar red de Docker Compose:
```yaml
networks:
  rag_network:
    name: rag_network_group3
    driver: bridge
```

Y en servicios:
```yaml
services:
  api:
    networks:
      - rag_network
```

### Ollama no descarga modelos

**Síntomas**: Error al ejecutar `ollama pull` en startup script

**Solución**: El healthcheck de Ollama ahora espera 60s antes de verificar. El entrypoint script:
```bash
ollama serve &
# Espera hasta que el servidor esté listo
until curl -f http://localhost:11434/api/tags; do sleep 2; done
# Descarga modelos
ollama pull llama3.2:latest
ollama pull nomic-embed-text
```

## 📝 Notas Importantes

### Optimizaciones de CI/CD

- **Cache**: Solo se cachea `.cache/pip` (no todo `venv/`) para reducir tiempo de save de 28min a <2min
- **Multi-stage Dockerfile**: Separa dependencias de build (builder) de runtime (runner)
- **Layer caching**: `COPY requirements.txt` antes de `COPY .` para aprovechar cache de Docker
- **Dependencias eliminadas**: Se removieron ~1.5GB de paquetes innecesarios (torch, transformers, scikit-learn, boto3)

### Asignación del Grupo 3

- **Puerto API**: 7001
- **Schema PostgreSQL**: group3_schema
- **Usuario PostgreSQL**: group3_user
- **Nombres de contenedores**: Sufijo `_group3`

### Sin Acceso SSH

Este proyecto está diseñado para desplegar sin acceso SSH directo al VPS. Todo el despliegue ocurre vía GitLab Runner configurado en el servidor.

## 📚 Referencias

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [LangChain Documentation](https://python.langchain.com/)
- [Ollama Documentation](https://ollama.ai/docs)
- [pgvector Documentation](https://github.com/pgvector/pgvector)
- [Hexagonal Architecture](https://alistair.cockburn.us/hexagonal-architecture/)

## 👥 Equipo

Grupo 3 - Universidad de Ingeniería y Tecnología (UTEC)

## 📄 Licencia

[Especificar licencia]
