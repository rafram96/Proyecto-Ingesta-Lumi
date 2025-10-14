import abc
import uuid
from typing import List, Optional
from core.entities.documento import Documento

class DocumentoRepository(abc.ABC):
    @abc.abstractmethod
    async def save(self, documento: Documento) -> None:
        pass

    @abc.abstractmethod
    async def get_by_id(self, document_id: int) -> Optional[Documento]: # Cambiado a int
        pass

    @abc.abstractmethod
    async def get_all(self) -> List[Documento]:
        pass