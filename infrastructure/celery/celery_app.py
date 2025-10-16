from celery import Celery
from infrastructure.config import settings

# Crear instancia de Celery
celery_app = Celery(
    'rag-system',
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=[
        'adapters.input.celery.tasks',  # Importa tus tasks aquí
    ]
)

# Configuración de Celery
celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='America/Lima',
    enable_utc=True,
    task_track_started=True,
    task_time_limit=30 * 60,  # 30 minutos max por tarea
    result_expires=3600,  # Los resultados expiran en 1 hora
)

# Alias para compatibilidad con el comando del Dockerfile
celery = celery_app
app = celery_app