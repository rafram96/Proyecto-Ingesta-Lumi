# Sistema RAG (Retrieval-Augmented Generation) - Grupo 3

Sistema de procesamiento de documentos y generación de respuestas usando arquitectura hexagonal, LangChain, Google Gemini y PostgreSQL con pgvector.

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

- **Procesamiento de Documentos PDF**: Extracción de texto y OCR con herramientas internas para documentos escaneados
- **Embeddings Semánticos**: Generación de embeddings usando Gemini (`gemini-embedding-001`)
- **Búsqueda por Similitud**: Búsqueda vectorial usando pgvector en PostgreSQL
- **Generación de Respuestas**: LLM gestionado con Gemini (`gemini-2.5-flash`)
- **Procesamiento Asíncrono**: Celery workers para procesamiento en segundo plano
- **API REST**: FastAPI con endpoints para carga de documentos y consultas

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
│       ├── llm/                   # Servicios LLM (Gemini)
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
- **Google Gemini**
   - `gemini-2.5-flash`: Modelo de generación de texto
   - `gemini-embedding-001`: Modelo de embeddings (768 dimensiones)
- **LangChain 0.3.13**: Framework de orquestación LLM

### Base de Datos
- **PostgreSQL**: Base de datos principal (VPS UTEC: 213.199.42.57)
- **pgvector 0.3.6**: Extensión para búsqueda vectorial
- **Redis**: Cache y broker de Celery (VPS UTEC: 213.199.42.57)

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

- **API**: Verifica `/health` endpoint (90s de start_period)
- **Worker**: Verifica comando `celery inspect ping` (90s de start_period)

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

### Verificar healthchecks
   ```bash
   docker compose ps
   ```

### Health check de API falla en el pipeline

**Causa**: Los servicios necesitan tiempo para inicializar mientras esperan conexión a la base de datos o Redis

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

### Corrección de la columna `embedding` en `chunktexto`

- **Causa**: Cuando la columna `embedding` tenía un tipo distinto a `vector`, las migraciones anteriores intentaban castear los valores y fallaban con `CannotCoerce`.
- **Solución**: El endpoint `/health/db/chunk-embedding/fix` añade una columna temporal `embedding_temp` de tipo `vector(768)`, elimina la antigua y renombra la nueva para dejar el esquema consistente.
- **Uso**:
```
curl -X POST http://localhost:7001/health/db/chunk-embedding/fix -H 'accept: application/json'
```
  Ejecuta esta llamada después de detectar `CannotCoerce` para reconstruir el campo `embedding` sin tocar otras tablas.

### Eliminación de documentos

- **Endpoint**: `DELETE /grupo3-rag/documents/{doc_id}`
- **Qué elimina**: remueve el registro en `documentotexto`, todos los `chunks` y `chunk_section`, quizzes y preguntas vinculadas, y borra el PDF + directorio `data/documents/{doc_id}`.
- **Uso**:
```
curl -X DELETE http://localhost:7001/grupo3-rag/documents/123 -H 'accept: application/json'
```
- **Cuándo aplicarlo**: útil para limpiar subidas fallidas o reconstruir un documento antes de volver a subirlo; el upload recrea todo el contenido.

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
- [pgvector Documentation](https://github.com/pgvector/pgvector)
- [Hexagonal Architecture](https://alistair.cockburn.us/hexagonal-architecture/)

## 👥 Equipo

Grupo 3 - Universidad de Ingeniería y Tecnología (UTEC)

## 📄 Licencia

[Especificar licencia]
