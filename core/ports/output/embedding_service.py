import abc
from typing import List

class EmbeddingService(abc.ABC):
    @abc.abstractmethod
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Genera embeddings para una lista de textos."""
        pass