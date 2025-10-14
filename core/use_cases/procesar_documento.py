import logging
import uuid
from datetime import datetime
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.pgvector import PGVector

from core.ports.input.procesar_documento_input_port import ProcesarDocumentoInputPort
from core.ports.output.embedding_service import EmbeddingService # Lo usamos para los embeddings
from infrastructure.config import settings

logger = logging.getLogger(__name__)

class ProcesarDocumentoUseCaseLangChain(ProcesarDocumentoInputPort):
    def __init__(self, embedding_service: EmbeddingService):
        self.embedding_service = embedding_service
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )

    async def execute(self, file_name: str, file_content: bytes, mime_type: str, profesor_id: int) -> int:
        # LangChain necesita un path a un archivo, así que lo guardamos temporalmente
        temp_file_path = f"/tmp/{uuid.uuid4()}_{file_name}"
        with open(temp_file_path, "wb") as f:
            f.write(file_content)
        
        logger.info(f"Procesando documento temporal: {temp_file_path}")

        try:
            # 1. Cargar el documento PDF con LangChain
            loader = PyPDFLoader(temp_file_path)
            documents = loader.load()

            # 2. Dividir el documento en chunks
            chunks = self.text_splitter.split_documents(documents)
            
            # Añadir metadatos a cada chunk
            for chunk in chunks:
                chunk.metadata["source"] = file_name
                chunk.metadata["profesor_id"] = profesor_id
                # El loader de PyPDF ya añade 'page' al metadata

            # 3. Guardar en PGVector
            # El nombre de la colección puede ser el nombre de tu tabla de chunks
            collection_name = "chunk_texto" 
            PGVector.from_documents(
                documents=chunks,
                embedding=self.embedding_service.embeddings, # Pasamos la instancia de embedding
                collection_name=collection_name,
                connection_string=settings.DATABASE_URL,
            )

            logger.info(f"Documento '{file_name}' procesado y guardado en PGVector en la colección '{collection_name}'.")
            
            # Aquí deberías devolver un ID, pero LangChain no devuelve uno directamente.
            # Necesitarías guardar el Documento en tu tabla `documento_texto` primero
            # y luego pasar ese ID en los metadatos de los chunks.
            # Por ahora, devolvemos un placeholder.
            return 1 # TODO: Devolver el ID real del documento guardado en tu tabla.

        except Exception as e:
            logger.error(f"Error procesando documento con LangChain: {e}", exc_info=True)
            raise
        finally:
            # Limpiar el archivo temporal
            import os
            if os.path.exists(temp_file_path):
                os.remove(temp_file_path)