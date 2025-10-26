import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncpg
import redis.asyncio as aioredis
import uvicorn
from adapters.input.api.endpoints import documentos, llm, consultas
import logging
from infrastructure.config import settings
from typing import Dict

app = FastAPI(title="RAG System API", version="1.0.0", root_path="/grupo3-rag")

# Configuración de CORS
# Permite que el frontend se comunique con la API
origins = [
    "http://localhost",
    "http://localhost:3000",
    "http://localhost:5173", # Puerto común para Vite/React
    "http://localhost:8080",
    "*" # Permitir todo para desarrollo, es inseguro para producción
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"], # Permite todos los métodos (GET, POST, etc)
    allow_headers=["*"], # Permite todos los headers
)

# Variables de entorno
DATABASE_URL = os.getenv("DATABASE_URL")
REDIS_URL = os.getenv("REDIS_URL")

# Conexiones globales
postgres_pool = None
redis_client = None

class HealthResponse(BaseModel):
    status: str
    database: str
    redis: str

@app.on_event("startup")
async def startup_event():
    global postgres_pool, redis_client
    
    # Inicializar conexión a PostgreSQL
    if DATABASE_URL:
        try:
            postgres_pool = await asyncpg.create_pool(DATABASE_URL)
            print("Conectado a PostgreSQL")
        except Exception as e:
            print(f"Error conectando a PostgreSQL: {e}")
    
    # Inicializar conexión a Redis
    if REDIS_URL:
        try:
            redis_client = aioredis.from_url(REDIS_URL)
            await redis_client.ping()
            print("Conectado a Redis")
        except Exception as e:
            print(f"Error conectando a Redis: {e} {REDIS_URL}" )

@app.on_event("shutdown")
async def shutdown_event():
    global postgres_pool, redis_client
    
    
    # Cerrar conexiones
    if postgres_pool:
        await postgres_pool.close()
        print("Conexión PostgreSQL cerrada")
    
    if redis_client:
        await redis_client.close()
        print("Conexión Redis cerrada")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Endpoint de health check que verifica conexiones a PostgreSQL y Redis"""
    
    # Verificar PostgreSQL
    postgres_status = "disconnected"
    if postgres_pool:
        try:
            async with postgres_pool.acquire() as connection:
                await connection.fetchval("SELECT 1")
            postgres_status = "connected"
        except Exception as e:
            postgres_status = f"error: {str(e)}"
    
    # Verificar Redis
    redis_status = "disconnected"
    if redis_client:
        try:
            await redis_client.ping()
            redis_status = "connected"
        except Exception as e:
            redis_status = f"error: {str(e)}"
    
    # Determinar status general
    overall_status = "healthy" if postgres_status == "connected" and redis_status == "connected" else "unhealthy"
    
    return HealthResponse(
        status=overall_status,
        database=postgres_status,
        redis=redis_status
    )

@app.get("/ping")
async def ping():
    return {"message": "pong"}

@app.post("/echo")
async def echo(message: str):
    return {"message": message}

# Configurar el logger
logging.basicConfig(level=settings.LOG_LEVEL.upper() if hasattr(settings, 'LOG_LEVEL') else 'INFO',
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Incluye tus routers
app.include_router(documentos.router, prefix="/documentos", tags=["Documentos"])
app.include_router(llm.router)  # Ya tiene prefix="/llm" en el router

@app.on_event("startup")
async def startup_combined():
    """Combina todos los eventos de startup"""
    logger.info("Aplicación iniciada. Creando tablas si no existen...")
    from infrastructure.database.database import create_all_tables
    try:
        create_all_tables()
        logger.info("Tablas creadas (si no existían).")
    except Exception as e:
        logger.error(f"Error creando tablas: {e}")

if __name__ == "__main__":
    port = int(os.getenv("API_PORT", 7001))
    host = os.getenv("API_HOST", "0.0.0.0")
    
    uvicorn.run(
        "infrastructure.api.fastapi_app:app",
        host=host,
        port=port,
        reload=False
    )
