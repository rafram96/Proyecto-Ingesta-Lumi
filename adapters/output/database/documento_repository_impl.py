from sqlalchemy.orm import Session
from core.ports.output.documento_repository import DocumentoRepository
from core.entities.documento import Documento
from infrastructure.database.models import Documento as DBDocumento # Alias para evitar conflicto
from typing import List, Optional
import uuid

class DocumentoRepositoryImpl(DocumentoRepository):
    def __init__(self, db: Session):
        self.db = db

    async def save(self, documento: Documento) -> None:
        db_documento = DBDocumento(
            documento_id=documento.id.int, # Convertir UUID a int si es necesario, o usa UUID en tu modelo
            titulo_documento=documento.titulo,
            tipo_mime=documento.tipo_mime,
            url=documento.url,
            fecha_subida=documento.fecha_subida,
            profesor_id=documento.profesor_id
        )
        self.db.add(db_documento)
        self.db.commit()
        self.db.refresh(db_documento)
        documento.id = uuid.UUID(int=db_documento.documento_id) # Actualizar el ID si es autoincremental

    async def get_by_id(self, document_id: int) -> Optional[Documento]:
        db_documento = self.db.query(DBDocumento).filter(DBDocumento.documento_id == document_id).first()
        if db_documento:
            return Documento(
                id=uuid.UUID(int=db_documento.documento_id),
                titulo=db_documento.titulo_documento,
                tipo_mime=db_documento.tipo_mime,
                url=db_documento.url,
                fecha_subida=db_documento.fecha_subida,
                profesor_id=db_documento.profesor_id
            )
        return None

    async def get_all(self) -> List[Documento]:
        db_documentos = self.db.query(DBDocumento).all()
        return [
            Documento(
                id=uuid.UUID(int=doc.documento_id),
                titulo=doc.titulo_documento,
                tipo_mime=doc.tipo_mime,
                url=doc.url,
                fecha_subida=doc.fecha_subida,
                profesor_id=doc.profesor_id
            ) for doc in db_documentos
        ]

```**¡NOTA Importante para IDs!**
Tu diccionario de datos usa `INT (BIGINT)` para `documento_id`. Mi entidad `Documento` usa `uuid.UUID`. Aquí hay una inconsistencia. Para cumplir con el diccionario de datos, lo he convertido a `int` en la base de datos, y luego de nuevo a `uuid.UUID` en la entidad para la lógica de negocio. **Si en tu equipo han decidido usar `INT (BIGINT)` como PK, te recomiendo encarecidamente que la entidad `Documento` también use `int` para su `id`**, para evitar estas conversiones constantes. Por ahora, lo mantendré así para alinear con tu `tree`.

---

### **Paso 10: `adapters/output/database/chunk_repository_impl.py` (Crea este archivo)**

```python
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