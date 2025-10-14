from sqlalchemy.orm import Session
from core.ports.output.chunk_repository import ChunkRepository
from core.entities.chunk import Chunk
from infrastructure.database.models import Chunk as DBChunk # Alias
from pgvector.sqlalchemy import Vector
from sqlalchemy import text # Importar para usar con raw SQL si es necesario
from typing import List, Optional
import uuid

class ChunkRepositoryImpl(ChunkRepository):
    def __init__(self, db: Session):
        self.db = db

    async def save(self, chunk: Chunk) -> None:
        db_chunk = DBChunk(
            documento_id=chunk.documento_id,
            texto_contenido=chunk.texto_contenido,
            embedding=chunk.embedding,
            pagina_origen=chunk.pagina_origen,
            indice_en_documento=chunk.indice_en_documento
        )
        self.db.add(db_chunk)
        self.db.commit()
        self.db.refresh(db_chunk)
        chunk.id = uuid.UUID(int=db_chunk.chunk_id) # Actualizar el ID

    async def save_all(self, chunks: List[Chunk]) -> None:
        db_chunks = [
            DBChunk(
                documento_id=chunk.documento_id,
                texto_contenido=chunk.texto_contenido,
                embedding=chunk.embedding,
                pagina_origen=chunk.pagina_origen,
                indice_en_documento=chunk.indice_en_documento
            ) for chunk in chunks
        ]
        self.db.bulk_save_objects(db_chunks)
        self.db.commit()
        # No actualizamos los IDs de los objetos 'chunk' en la lista, ya que bulk_save_objects no refresca.
        # Si necesitas los IDs generados, tendrías que recuperarlos o insertarlos uno a uno.

    async def get_chunks_by_document_id(self, document_id: int) -> List[Chunk]:
        db_chunks = self.db.query(DBChunk).filter(DBChunk.documento_id == document_id).all()
        return [
            Chunk(
                id=uuid.UUID(int=chunk.chunk_id),
                documento_id=chunk.documento_id,
                texto_contenido=chunk.texto_contenido,
                embedding=chunk.embedding,
                pagina_origen=chunk.pagina_origen,
                indice_en_documento=chunk.indice_en_documento
            ) for chunk in db_chunks
        ]
    
    async def find_relevant_chunks(self, embedding: List[float], top_k: int = 5) -> List[Chunk]:
        """
        Encuentra los chunks más relevantes utilizando búsqueda de vecinos más cercanos con pgvector.
        """
        # Consulta de pgvector para similitud de coseno
        # Necesitas que la columna 'embedding' sea de tipo Vector
        # https://github.com/pgvector/pgvector-python/blob/master/README.md#sqlalchemy
        results = (
            self.db.query(DBChunk)
            .order_by(DBChunk.embedding.cosine_distance(embedding))
            .limit(top_k)
            .all()
        )
        return [
            Chunk(
                id=uuid.UUID(int=chunk.chunk_id),
                documento_id=chunk.documento_id,
                texto_contenido=chunk.texto_contenido,
                embedding=chunk.embedding,
                pagina_origen=chunk.pagina_origen,
                indice_en_documento=chunk.indice_en_documento
            ) for chunk in results
        ]