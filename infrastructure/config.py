from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Ajustes mínimos del proyecto.

    Mantengo sólo las variables necesarias para DB/Redis/MinIO y opcionalmente
    la clave de Gemini. Eliminé las fábricas y referencias a adapters/Ollama.
    """

    # Database (en MAYÚSCULAS para coincidir con tu .env.local)
    DATABASE_URL: Optional[str] = None

    # Redis / Celery
    REDIS_URL: Optional[str] = None
    CELERY_BROKER_URL: Optional[str] = None
    CELERY_RESULT_BACKEND: Optional[str] = None

    # MinIO
    MINIO_ENDPOINT: str = "grupo3-rag-minio:9000"
    MINIO_ACCESS_KEY: Optional[str] = None
    MINIO_SECRET_KEY: Optional[str] = None
    MINIO_BUCKET_NAME: str = "rag-documents"

    # Gemini (Google Generative AI) API key (opcional; la app la comprobará)
    GEMINI_API_KEY: Optional[str] = None

    # Tesseract
    TESSERACT_LANG: str = "spa"

    # Document storage backend
    STORE_DOCUMENTS_IN_DB: bool = False

    class Config:
        env_file = ".env.local"
        case_sensitive = False


settings = Settings()