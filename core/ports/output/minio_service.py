import abc

class MinioService(abc.ABC):
    @abc.abstractmethod
    async def upload_file(self, file_content: bytes, object_name: str, content_type: str) -> str:
        pass

    @abc.abstractmethod
    async def download_file(self, object_name: str) -> bytes:
        pass