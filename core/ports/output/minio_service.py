import abc

class MinioService(abc.ABC):
    @abc.abstractmethod
    async def upload_file(self, file_content: bytes, object_name: str, content_type: str) -> str:
        pass

    @abc.abstractmethod
    async def download_file(self, object_name: str) -> bytes:
        pass
    """
    Minio service interface removed.

    If you need MinIO interactions, implement them under `infrastructure`.
    """

    def _removed(*args, **kwargs):
        raise RuntimeError("Minio service interface removed — implement in infrastructure if needed")

    upload_file = _removed
    download_file = _removed