import uuid
from datetime import datetime
from typing import Optional
from pydantic import BaseModel

class Documento(BaseModel):
    id: uuid.UUID
    titulo: str
    tipo_mime: str
    url: str
    fecha_subida: datetime
    profesor_id: int