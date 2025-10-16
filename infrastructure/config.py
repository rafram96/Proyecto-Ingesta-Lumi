from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # Database (en MAYÚSCULAS para coincidir con tu .env.local)
    DATABASE_URL: str  # ⬅️ CAMBIAR de database_url a DATABASE_URL
    
    # Redis (en MAYÚSCULAS)
    REDIS_URL: str
    CELERY_BROKER_URL: str
    CELERY_RESULT_BACKEND: str
    
    # MinIO
    MINIO_ENDPOINT: str = "grupo3-rag-minio:9000"
    MINIO_ACCESS_KEY: str
    MINIO_SECRET_KEY: str
    MINIO_BUCKET_NAME: str = "rag-documents"
    
    # Ollama
    OLLAMA_URL: str = "http://grupo3-rag-ollama:11434"
    
    # LLM
    RAG_LLM_PROVIDER: str = "ollama"
    RAG_LLM_MODEL: str = "llama3.2:latest"
    
    # Embeddings
    RAG_EMBEDDING_PROVIDER: str = "ollama"
    RAG_EMBEDDING_MODEL: str = "nomic-embed-text"
    
    # Tesseract
    TESSERACT_LANG: str = "spa"
    
    class Config:
        env_file = ".env.local"
        case_sensitive = False  # Esto permite mayúsculas/minúsculas

settings = Settings()

# ============================================================================
# FACTORY FUNCTIONS
# ============================================================================

def get_llm_service():
    """Factory para crear el servicio de LLM según configuración"""
    provider = settings.RAG_LLM_PROVIDER.lower()
    
    if provider == "ollama":
        from adapters.output.llm.ollama_llm_service import OllamaLLMService
        return OllamaLLMService()
    else:
        raise ValueError(f"LLM provider no soportado: {provider}. Usa 'ollama'")

def get_embedding_service():
    """Factory para crear el servicio de embeddings según configuración"""
    provider = settings.RAG_EMBEDDING_PROVIDER.lower()
    
    if provider == "ollama":
        from adapters.output.embeddings.ollama_embedding_service import OllamaEmbeddingService
        return OllamaEmbeddingService()
    else:
        raise ValueError(f"Embedding provider no soportado: {provider}. Usa 'ollama'")