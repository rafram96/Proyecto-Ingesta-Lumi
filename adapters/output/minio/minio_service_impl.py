import os
from minio import Minio
from minio.error import S3Error
from core.ports.output.minio_service import MinioService
import logging

logger = logging.getLogger(__name__)

class MinioService(MinioService):
    def __init__(self, endpoint: str, access_key: str, secret_key: str, bucket_name: str, secure: bool = False):
        self.bucket_name = bucket_name
        self.client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure
        )
        # Asegurarse de que el bucket existe
        try:
            if not self.client.bucket_exists(self.bucket_name):
                self.client.make_bucket(self.bucket_name)
                logger.info(f"Bucket '{self.bucket_name}' creado en Minio.")
        except S3Error as e:
            logger.error(f"Error al verificar/crear bucket de Minio: {e}", exc_info=True)
            raise

    async def upload_file(self, file_content: bytes, object_name: str, content_type: str) -> str:
        try:
            length = len(file_content)
            self.client.put_object(
                self.bucket_name,
                object_name,
                data=io.BytesIO(file_content),
                length=length,
                content_type=content_type
            )
            file_url = f"{self.client.base_url}/{self.bucket_name}/{object_name}"
            logger.info(f"Archivo '{object_name}' subido exitosamente a Minio. URL: {file_url}")
            return file_url
        except S3Error as e:
            logger.error(f"Error al subir archivo a Minio: {e}", exc_info=True)
            raise

    async def download_file(self, object_name: str) -> bytes:
        try:
            response = self.client.get_object(self.bucket_name, object_name)
            content = response.read()
            response.close()
            response.release_conn()
            logger.info(f"Archivo '{object_name}' descargado exitosamente de Minio.")
            return content
        except S3Error as e:
            logger.error(f"Error al descargar archivo de Minio: {e}", exc_info=True)
            raise
        finally:
            if 'response' in locals() and response:
                response.close()
                response.release_conn()