import abc
import uuid
from typing import List

class ProcesarDocumentoInputPort(abc.ABC):
    @abc.abstractmethod
    async def execute(self, file_name: str, file_content: bytes, mime_type: str, profesor_id: int) -> uuid.UUID:
        """
        Ejecuta el caso de uso para procesar un documento,
        incluyendo guardar, extraer texto, chunking y generación de embeddings.
        Devuelve el ID del documento procesado.
        """
        pass
    """
    ProcesarDocumento input port removed.

    If you need this behaviour, implement it in infrastructure.
    """

    def _removed(*args, **kwargs):
        raise RuntimeError("ProcesarDocumento input port removed — implement in infrastructure if needed")

    execute = _removed