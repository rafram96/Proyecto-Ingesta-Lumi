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
- **Evaluaciones Inteligentes**: Generación automática de quizzes (preguntas abiertas y cerradas) basados en documentos.
- **Calificación con IA**: Feedback automático y detallado para preguntas abiertas.
- **Dashboard Docente**: Métricas en tiempo real sobre participación y rendimiento por aula.
- **Gamificación**: Sistema de puntos (Lumicoins), rachas y avatares para estudiantes.
- **API REST**: FastAPI con endpoints documentados (Swagger UI).

## 🛠️ Tecnologías

### Backend
- **Python 3.13**: Lenguaje principal
- **FastAPI 0.115.0**: Framework web asíncrono
- **Pydantic 2.10.3**: Validación de datos
- **SQLAlchemy 2.0.36**: ORM con soporte para tipos Mapped

### LLM y Embeddings
- **Google Gemini**
   - `gemini-2.5-flash`: Modelo de generación de texto
   - `gemini-embedding-001`: Modelo de embeddings (768 dimensiones)
- **LangChain 0.3.13**: Framework de orquestación LLM

### Base de Datos
- **PostgreSQL**: Base de datos principal (VPS UTEC: 213.199.42.57)
- **pgvector 0.3.6**: Extensión para búsqueda vectorial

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
2. **docker-build**: Construye imagen de API
3. **deploy**: Despliega servicio usando `docker-compose.production.yml`
4. **verify**: Verifica health checks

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
| **Imágenes** | Build local (`image` vacío) | Registry (`$API_IMAGE`) |
| **Volúmenes** | Código montado (`.:/app`) | Sin montaje (`/dev/null`) |
| **Restart** | `no` (manual) | `unless-stopped` (automático) |
| **Healthcheck** | Start period: 30s | Start period: 90s |
| **Log Level** | `DEBUG` | `INFO` |
| **Nombres** | Sufijo `_dev` | Sufijo `_group3` |

### Healthchecks en Producción

El archivo `docker-compose.yml` incluye healthchecks:

- **API**: Verifica `/health` endpoint (90s de start_period)

## 🐛 Troubleshooting

### Los contenedores se reinician constantemente

**Síntomas**: API muestra estado "Restarting (X)"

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
   ```


### Eliminación de documentos

- **Endpoint**: `DELETE /grupo3-rag/documents/{doc_id}`
- **Qué elimina**: remueve el registro en `documentotexto`, todos los `chunks` y `chunk_section`, quizzes y preguntas vinculadas, y borra el PDF + directorio `data/documents/{doc_id}`.
- **Uso**:
```
curl -X DELETE http://localhost:7001/grupo3-rag/documents/123 -H 'accept: application/json'
```

## 📝 Notas Importantes

### Optimizaciones de CI/CD

- **Cache**: Solo se cachea `.cache/pip` (no todo `venv/`) para reducir tiempo de save de 28min a <2min
- **Multi-stage Dockerfile**: Separa dependencias de build (builder) de runtime (runner)
- **Layer caching**: `COPY requirements.txt` antes de `COPY .` para aprovechar cache de Docker



## 📚 Referencias

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [LangChain Documentation](https://python.langchain.com/)
- [pgvector Documentation](https://github.com/pgvector/pgvector)
- [Hexagonal Architecture](https://alistair.cockburn.us/hexagonal-architecture/)

## 👥 Equipo

Grupo 3 - Ingeniería de Software
Universidad de Ingeniería y Tecnología (UTEC)
