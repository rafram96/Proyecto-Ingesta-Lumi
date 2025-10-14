import uuid
from typing import List, Optional
from pydantic import BaseModel

class Chunk(BaseModel):
    id: uuid.UUID
    documento_id: int # Cambiado a int según el modelo de BD
    texto_contenido: str
    embedding: List[float] # Lista de floats para el vector
    pagina_origen: Optional[int] = None
    indice_en_documento: Optional[int] = None