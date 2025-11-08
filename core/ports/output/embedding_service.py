import abc
from typing import List

class EmbeddingService(abc.ABC):
    @abc.abstractmethod
    async def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Genera embeddings para una lista de textos."""
        pass
"""
Embedding service interface removed.

If you need embeddings, call Gemini or implement embedding generation in infrastructure.
"""

def _removed(*args, **kwargs):
    raise RuntimeError("Embedding service interface removed — use Gemini or implement in infrastructure")

generate_embeddings = _removed