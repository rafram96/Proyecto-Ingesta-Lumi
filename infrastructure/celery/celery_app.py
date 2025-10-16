from celery import Celery
from infrastructure.config import settings

# Crear instancia de Celery SIN include (temporal)
celery_app = Celery(
    'rag-system',
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    # include=['adapters.input.celery.tasks']  # ⬅️ COMENTADO por ahora
)

# Configuración de Celery
celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='America/Lima',
    enable_utc=True,
    task_track_started=True,
    task_time_limit=30 * 60,
    result_expires=3600,
)

# Alias para compatibilidad
celery = celery_app
app = celery_app