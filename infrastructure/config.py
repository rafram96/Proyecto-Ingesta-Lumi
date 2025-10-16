from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    # Database
    database_url: str
    
    # Redis
    redis_url: str
    celery_broker_url: str
    celery_result_backend: str
    
    # MinIO
    minio_endpoint: str = "grupo3-rag-minio:9000"
    minio_access_key: str
    minio_secret_key: str
    minio_bucket_name: str = "rag-documents"
    
    # Ollama
    ollama_url: str = "http://grupo3-rag-ollama:11434"
    
    # LLM
    rag_llm_provider: str = "ollama"
    rag_llm_model: str = "llama3.2:latest"
    
    # Embeddings
    rag_embedding_provider: str = "ollama"
    rag_embedding_model: str = "nomic-embed-text"
    
    # Tesseract
    tesseract_lang: str = "spa"
    
    class Config:
        env_file = ".env.local"
        case_sensitive = False

settings = Settings()

# ============================================================================
# FACTORY FUNCTIONS
# ============================================================================

def get_llm_service():
    """Factory para crear el servicio de LLM según configuración"""
    provider = settings.rag_llm_provider.lower()
    
    if provider == "ollama":
        from adapters.output.llm.ollama_llm_service import OllamaLLMService
        return OllamaLLMService()
    else:
        raise ValueError(f"LLM provider no soportado: {provider}. Usa 'ollama'")

def get_embedding_service():
    """Factory para crear el servicio de embeddings según configuración"""
    provider = settings.rag_embedding_provider.lower()
    
    if provider == "ollama":
        from adapters.output.embeddings.ollama_embedding_service import OllamaEmbeddingService
        return OllamaEmbeddingService()
    else:
        raise ValueError(f"Embedding provider no soportado: {provider}. Usa 'ollama'")