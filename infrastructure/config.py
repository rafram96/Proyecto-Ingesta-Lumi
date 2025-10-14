import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent.parent

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env.local", 
        env_file_encoding="utf-8", 
        extra="ignore" # Permite ignorar claves no definidas en Settings
    )

    APP_NAME: str = "Lumi RAG System"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # Database
    DATABASE_URL: str = "postgresql+psycopg2://user:password@localhost:5432/lumi_db"

    # Redis (for Celery and cache)
    REDIS_URL: str = "redis://localhost:6379/0"

    # Gemini API
    GEMINI_API_KEY: str = "your_gemini_api_key"
    EMBEDDING_MODEL_NAME: str = "embedding-001"
    LLM_MODEL_NAME: str = "gemini-pro"
    EMBEDDING_DIMENSION: int = 768 # Ejemplo, verifica la dimensión de tu modelo Gemini

    # Minio (Object Storage) - Asumo Minio por tu tree, pero podría ser S3/GCS
    MINIO_URL: str = "http://localhost:9000"
    MINIO_ACCESS_KEY: str = "minioadmin"
    MINIO_SECRET_KEY: str = "minioadmin"
    MINIO_BUCKET_NAME: str = "lumi-documents"
    MINIO_SECURE: bool = False # Usar True si Minio usa HTTPS

    # Chunking strategy
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 100

    # Puedes cargar configuraciones adicionales de config.yaml si es necesario
    def load_yaml_config(self, file_path: Path):
        with open(file_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
            # Puedes usar setattr o pydantic_settings para mezclar
            for key, value in yaml_config.items():
                if hasattr(self, key.upper()):
                    setattr(self, key.upper(), value)

# Instancia de configuración
settings = Settings()

# Cargar config.yaml si existe
config_yaml_path = BASE_DIR / "config.yaml"
if config_yaml_path.exists():
    settings.load_yaml_config(config_yaml_path)