"""
Documento repository adapter stubbed.

Este adaptador fue dejado como placeholder tras la simplificación del
repositorio. Implementa tus repositorios directamente en la capa de
infraestructura si los necesitas.
"""

class DocumentoRepositoryImpl:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("DocumentoRepository removed — implement DB access in infrastructure")

    async def save(self, *args, **kwargs):
        raise RuntimeError("DocumentoRepository removed")

    async def get_by_id(self, *args, **kwargs):
        raise RuntimeError("DocumentoRepository removed")

    async def get_all(self, *args, **kwargs):
        raise RuntimeError("DocumentoRepository removed")