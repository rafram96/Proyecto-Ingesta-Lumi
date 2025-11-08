"""
Chunk repository adapter stubbed.

Removed during repository simplification. Implement DB access
directly in `infrastructure/database` if still needed.
"""

class ChunkRepositoryImpl:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("ChunkRepository removed — implement DB access in infrastructure")

    async def save(self, *args, **kwargs):
        raise RuntimeError("ChunkRepository removed")

    async def save_all(self, *args, **kwargs):
        raise RuntimeError("ChunkRepository removed")

    async def get_chunks_by_document_id(self, *args, **kwargs):
        raise RuntimeError("ChunkRepository removed")

    async def find_relevant_chunks(self, *args, **kwargs):
        raise RuntimeError("ChunkRepository removed")