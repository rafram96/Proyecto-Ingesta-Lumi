"""
Celery tasks stubbed.

Se dejaron stubs en lugar de las tareas antiguas. Si necesitas tareas
asíncronas reimplementa las que uses y conecta con los servicios
de infraestructura (DB/Redis) que mantengas.
"""

def _removed_placeholder(*args, **kwargs):
    raise RuntimeError("Celery task removed during simplification. Implement if needed.")

procesar_documento = _removed_placeholder
generar_embeddings = _removed_placeholder
health_check = _removed_placeholder