from fastapi import APIRouter, UploadFile, File, HTTPException, status, Depends
from typing import List
import logging
import uuid # Para generar un ID temporal de profesor si no está implementado el login

from core.ports.input.procesar_documento_input_port import ProcesarDocumentoInputPort
from core.use_cases.procesar_documento import ProcesarDocumentoUseCaseLangChain
from infrastructure.database.database import get_db
from infrastructure.config import settings
from sqlalchemy.orm import Session

# Adaptadores de salida (necesarios para el use case)
from adapters.output.minio.minio_service_impl import MinioService
from adapters.output.llm.gemini_llm_service import GeminiLLMService
from adapters.output.database.documento_repository_impl import DocumentoRepositoryImpl
from adapters.output.database.chunk_repository_impl import ChunkRepositoryImpl

router = APIRouter()
logger = logging.getLogger(__name__)

# Dependencia para el caso de uso de ProcesarDocumento
def get_procesar_documento_use_case(db: Session = Depends(get_db)) -> ProcesarDocumentoInputPort:
    minio_service = MinioService(settings.MINIO_URL, settings.MINIO_ACCESS_KEY, settings.MINIO_SECRET_KEY, settings.MINIO_BUCKET_NAME, settings.MINIO_SECURE)
    llm_service = GeminiLLMService(settings.GEMINI_API_KEY)
    
    documento_repository = DocumentoRepositoryImpl(db)
    chunk_repository = ChunkRepositoryImpl(db)

    return ProcesarDocumentoUseCase(
        documento_repository=documento_repository,
        chunk_repository=chunk_repository,
        minio_service=minio_service,
        embedding_service=llm_service,
        llm_service=llm_service
    )

@router.post("/upload/", status_code=status.HTTP_200_OK)
async def upload_document(
    file: UploadFile = File(...),
    profesor_id: int = 1, # TODO: Reemplazar con el ID del profesor logueado una vez que A7 esté listo
    procesar_documento_use_case: ProcesarDocumentoInputPort = Depends(get_procesar_documento_use_case)
):
    """
    Sube un archivo PDF para ser procesado y usado en el sistema RAG.
    Requiere el ID del profesor que sube el documento.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Solo se permiten archivos PDF."
        )

    logger.info(f"Recibiendo archivo: {file.filename} del profesor ID: {profesor_id}")

    try:
        file_content = await file.read()

        document_id = await procesar_documento_use_case.execute(
            file_name=file.filename,
            file_content=file_content,
            mime_type=file.content_type,
            profesor_id=profesor_id
        )

        return {"message": "Documento subido y en procesamiento", "document_id": str(document_id)}
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except Exception as e:
        logger.error(f"Error al procesar el documento: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error interno del servidor."
        )
