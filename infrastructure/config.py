from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Ajustes mínimos del proyecto con foco en DB/Redis y Gemini."""

    # Database (en MAYÚSCULAS para coincidir con tu .env.local)
    DATABASE_URL: Optional[str] = None

    # Redis / Celery
    REDIS_URL: Optional[str] = None
    CELERY_BROKER_URL: Optional[str] = None
    CELERY_RESULT_BACKEND: Optional[str] = None

    # Gemini (Google Generative AI) API key (requerida)
    GEMINI_API_KEY: str


    class Config:
        env_file = ".env.local"
        case_sensitive = False


settings = Settings()