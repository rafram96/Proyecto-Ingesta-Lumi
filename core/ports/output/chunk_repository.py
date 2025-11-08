import abc
import uuid
from typing import List, Optional
from core.entities.chunk import Chunk

class ChunkRepository(abc.ABC):
    @abc.abstractmethod
    async def save(self, chunk: Chunk) -> None:
        pass

    @abc.abstractmethod
    async def save_all(self, chunks: List[Chunk]) -> None:
        pass

    @abc.abstractmethod
    async def get_chunks_by_document_id(self, document_id: int) -> List[Chunk]: # Cambiado a int
        pass
    
    @abc.abstractmethod
    async def find_relevant_chunks(self, embedding: List[float], top_k: int = 5) -> List[Chunk]:
        pass
    """
    Chunk repository interface removed.

    Implement DB access in infrastructure instead.
    """

    def _removed(*args, **kwargs):
        raise RuntimeError("Chunk repository interface removed — implement in infrastructure if needed")

    save = _removed
    save_all = _removed
    get_chunks_by_document_id = _removed
    find_relevant_chunks = _removed