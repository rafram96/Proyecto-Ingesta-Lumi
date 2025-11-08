"""
MinIO adapter stubbed.

La implementación original fue removida durante la simplificación del
repositorio. Si necesitas subir/descargar objetos usa directamente la
biblioteca `minio` desde la capa de infraestructura o el servicio en
`infrastructure`.
"""

class MinioService:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "Minio adapter removed — use the infrastructure layer or implement a new service."
        )

    async def upload_file(self, *args, **kwargs):
        raise RuntimeError("Minio adapter removed.")

    async def download_file(self, *args, **kwargs):
        raise RuntimeError("Minio adapter removed.")