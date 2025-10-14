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