import os

from sqlalchemy import (
    Column, 
    Integer, 
    String, 
    DateTime, 
    ForeignKey, 
    Text, 
    Boolean, 
    Table, 
    BigInteger, 
    Float, 
    Enum as SQLEnum,
    Identity,
    MetaData,
)
from sqlalchemy.orm import (
    declarative_base, 
    relationship, 
    Mapped, 
    mapped_column
)
from sqlalchemy.dialects.postgresql import (
    UUID, 
    JSONB
    # ❌ NO Identity aquí
)
from pgvector.sqlalchemy import Vector
from datetime import datetime
from typing import Optional, List
import enum

DEFAULT_DB_SCHEMA_RAW = os.getenv("DB_SCHEMA_DEFAULT")
DEFAULT_DB_SCHEMA = DEFAULT_DB_SCHEMA_RAW.strip() if DEFAULT_DB_SCHEMA_RAW else None
metadata = MetaData(schema=DEFAULT_DB_SCHEMA) if DEFAULT_DB_SCHEMA else MetaData()
Base = declarative_base(metadata=metadata)
ENUM_SCHEMA = metadata.schema or os.getenv("DB_SCHEMA_DEFAULT") or "group3_schema"

import enum

class TipoPreguntaEnum(str, enum.Enum):
    MULTIPLE_OPCION = "multiple_opcion"
    ABIERTA = "abierta"

class NivelComprensionEnum(str, enum.Enum):
    LITERAL = "Literal"
    INFERENCIAL = "Inferencial"
    CRITICO = "Critico"

class NivelLogroCualitativoEnum(str, enum.Enum):
    C = "C" # Inicio
    B = "B" # Proceso
    A = "A" # Logrado
    AD = "AD" # Logro Destacado

class RemitenteEnum(str, enum.Enum):
    ESTUDIANTE = "Estudiante"
    LUMI = "Lumi"

class TipoCosmeticoEnum(str, enum.Enum):
    CABELLO = "cabello"
    ROPA = "ropa"
    ACCESORIO = "accesorio"
    FONDO = "fondo"
    MASCOTA = "mascota"

# --- Modelos de Usuario y Roles ---

class Usuario(Base):
    __tablename__ = "usuario"

    usuario_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    google_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    email: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    fecha_creacion: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    nombre_completo: Mapped[str] = mapped_column(String(120), nullable=False)

    estudiante: Mapped[Optional["Estudiante"]] = relationship("Estudiante", back_populates="usuario", uselist=False)
    profesor: Mapped[Optional["Profesor"]] = relationship("Profesor", back_populates="usuario", uselist=False)

class Estudiante(Base):
    __tablename__ = "estudiante"

    estudiante_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    usuario_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("usuario.usuario_id"), nullable=False, unique=True)
    racha_actual: Mapped[Optional[int]] = mapped_column(Integer, default=0)
    lumicoins: Mapped[Optional[int]] = mapped_column(Integer, default=0)
    aula_id: Mapped[Optional[int]] = mapped_column(BigInteger, ForeignKey("aula.aula_id"), nullable=True) # Se define como NOT NULL en el diccionario, pero puse nullable=True porque es FK
    nivel_lector: Mapped[Optional[int]] = mapped_column(Integer, default=1)
    ultima_actividad_gamificada: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    avatar_equipado_id: Mapped[Optional[int]] = mapped_column(BigInteger, ForeignKey("cosmetico.cosmetico_id"), nullable=True)

    usuario: Mapped["Usuario"] = relationship("Usuario", back_populates="estudiante")
    aula: Mapped[Optional["Aula"]] = relationship("Aula", back_populates="estudiantes")
    avatar_equipado: Mapped[Optional["Cosmetico"]] = relationship("Cosmetico") # Relacion a Cosmético
    conversaciones: Mapped[List["Conversacion"]] = relationship("Conversacion", back_populates="estudiante")
    respuestas_estudiante: Mapped[List["RespuestaEstudiante"]] = relationship("RespuestaEstudiante", back_populates="estudiante")


class Profesor(Base):
    __tablename__ = "profesor"

    profesor_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    usuario_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("usuario.usuario_id"), nullable=False, unique=True)

    usuario: Mapped["Usuario"] = relationship("Usuario", back_populates="profesor")
    aulas: Mapped[List["Aula"]] = relationship("Aula", back_populates="profesor")
    quizzes: Mapped[List["Quiz"]] = relationship("Quiz", back_populates="profesor")


class Aula(Base):
    __tablename__ = "aula"

    aula_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    google_classroom_id: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    nombre_aula: Mapped[str] = mapped_column(String(50), nullable=False)
    grado_seccion: Mapped[str] = mapped_column(String(20), nullable=False)
    profesor_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("profesor.profesor_id"), nullable=False)

    profesor: Mapped["Profesor"] = relationship("Profesor", back_populates="aulas")
    estudiantes: Mapped[List["Estudiante"]] = relationship("Estudiante", back_populates="aula")
    quizzes: Mapped[List["Quiz"]] = relationship("Quiz", back_populates="aula")


# --- Modelos de Documentos y Chunks ---

class Documento(Base):
    __tablename__ = "documentotexto"

    documento_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    titulo_documento: Mapped[str] = mapped_column(String(120), nullable=False)
    tipo_mime: Mapped[str] = mapped_column(String(50), nullable=False)
    url: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    fecha_subida: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)

    chunks: Mapped[List["Chunk"]] = relationship("Chunk", back_populates="documento")
    quizzes: Mapped[List["Quiz"]] = relationship("Quiz", back_populates="documento_fuente")


# Tabla de asociación para referencias_rag (debe declararse antes de usarla en relaciones)
chat_mensaje_referencias_rag = Table(
    "chat_mensaje_referencias_rag",
    Base.metadata,
    Column(
        "mensaje_id",
        BigInteger,
        ForeignKey("chatmensaje.mensaje_id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "chunk_id",
        BigInteger,
        ForeignKey("chunktexto.chunk_id", ondelete="CASCADE"),
        primary_key=True,
    ),
)


class Chunk(Base):
    __tablename__ = "chunktexto"

    chunk_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    documento_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("documentotexto.documento_id"), nullable=False)
    texto_contenido: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[Optional[List[float]]] = mapped_column(Vector(768), nullable=True)
    pagina_origen: Mapped[Optional[int]] = mapped_column(Integer)
    indice_en_documento: Mapped[Optional[int]] = mapped_column(Integer)

    documento: Mapped["Documento"] = relationship("Documento", back_populates="chunks")
    chat_mensajes: Mapped[List["ChatMensaje"]] = relationship(
        "ChatMensaje",
        secondary=chat_mensaje_referencias_rag,
        back_populates="referencias_chunks",
    )
    metadata_section: Mapped[Optional["ChunkSection"]] = relationship(
        "ChunkSection",
        back_populates="chunk",
        cascade="all, delete-orphan",
        uselist=False,
    )


class ChunkSection(Base):
    __tablename__ = "chunktexto_section"

    chunk_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("chunktexto.chunk_id", ondelete="CASCADE"),
        primary_key=True,
    )
    section_label: Mapped[str] = mapped_column(String(255), nullable=False, default="General")

    chunk: Mapped["Chunk"] = relationship("Chunk", back_populates="metadata_section")


# --- Modelos de Quiz y Preguntas ---

class Quiz(Base):
    __tablename__ = "quiz"

    evaluacion_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    profesor_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("profesor.profesor_id"), nullable=False)
    titulo: Mapped[str] = mapped_column(String(120), nullable=False)
    documento_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("documentotexto.documento_id"), nullable=False)
    aula_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("aula.aula_id"), nullable=False)
    fecha_creacion: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    fecha_publicacion: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    fecha_fin: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    es_oficial: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    profesor: Mapped["Profesor"] = relationship("Profesor", back_populates="quizzes")
    documento_fuente: Mapped["Documento"] = relationship("Documento", back_populates="quizzes")
    aula: Mapped["Aula"] = relationship("Aula", back_populates="quizzes")
    preguntas: Mapped[List["Pregunta"]] = relationship("Pregunta", back_populates="quiz")


class Pregunta(Base):
    __tablename__ = "pregunta"

    pregunta_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    quiz_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("quiz.evaluacion_id"), nullable=False)
    texto_pregunta: Mapped[str] = mapped_column(Text, nullable=False)
    tipo_pregunta: Mapped[TipoPreguntaEnum] = mapped_column(
        SQLEnum(
            TipoPreguntaEnum,
            name="tipopreguntaenum",
            schema=ENUM_SCHEMA,
        ),
        nullable=False,
    )
    opciones_respuesta: Mapped[Optional[dict]] = mapped_column(JSONB) # Diccionario para opciones múltiples
    respuesta_correcta: Mapped[Optional[str]] = mapped_column(Text)
    nivel_comprension: Mapped[NivelComprensionEnum] = mapped_column(
        SQLEnum(
            NivelComprensionEnum,
            name="nivelcomprensionenum",
            schema=ENUM_SCHEMA,
        ),
        nullable=False,
    )
    competencia_evaluada: Mapped[Optional[str]] = mapped_column(String(255))
    desempeno_evaluado: Mapped[Optional[str]] = mapped_column(String(255))

    quiz: Mapped["Quiz"] = relationship("Quiz", back_populates="preguntas")
    respuestas_estudiante: Mapped[List["RespuestaEstudiante"]] = relationship("RespuestaEstudiante", back_populates="pregunta")


class RespuestaEstudiante(Base):
    __tablename__ = "respuestaestudiante"

    respuesta_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    pregunta_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("pregunta.pregunta_id"), nullable=False)
    estudiante_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("estudiante.estudiante_id"), nullable=False)
    respuesta_dada: Mapped[str] = mapped_column(Text, nullable=False)
    es_correcta_ia: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True) # Nulo si no es binario
    feedback_ia: Mapped[Optional[str]] = mapped_column(Text)
    nivel_logro_cualitativo: Mapped[Optional[NivelLogroCualitativoEnum]] = mapped_column(
        SQLEnum(
            NivelLogroCualitativoEnum,
            name="nivellogrocualitativoenum",
            schema=ENUM_SCHEMA,
        )
    )
    fecha_respuesta: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    tokens_consumidos_llm: Mapped[Optional[int]] = mapped_column(Integer, default=0)

    pregunta: Mapped["Pregunta"] = relationship("Pregunta", back_populates="respuestas_estudiante")
    estudiante: Mapped["Estudiante"] = relationship("Estudiante", back_populates="respuestas_estudiante")


# --- Modelos de Conversación y Chat ---

class Conversacion(Base):
    __tablename__ = "conversacion"

    conversacion_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    estudiante_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("estudiante.estudiante_id"), nullable=False)
    fecha_inicio: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    ultima_interaccion: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    titulo_resumen: Mapped[Optional[str]] = mapped_column(String(255))

    estudiante: Mapped["Estudiante"] = relationship("Estudiante", back_populates="conversaciones")
    mensajes: Mapped[List["ChatMensaje"]] = relationship("ChatMensaje", back_populates="conversacion")


class ChatMensaje(Base):
    __tablename__ = "chatmensaje"

    mensaje_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    conversacion_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("conversacion.conversacion_id"), nullable=False)
    remitente: Mapped[RemitenteEnum] = mapped_column(
        SQLEnum(
            RemitenteEnum,
            name="remitenteenum",
            schema=ENUM_SCHEMA,
        ),
        nullable=False,
    )
    texto_mensaje: Mapped[str] = mapped_column(Text, nullable=False)
    fecha_envio: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)
    tokens_consumidos_llm: Mapped[Optional[int]] = mapped_column(Integer, default=0)
    referencias_rag_jsonb: Mapped[Optional[dict]] = mapped_column(JSONB, name="referencias_rag") # JSONB
    latencia_ms: Mapped[Optional[int]] = mapped_column(Integer, default=0)
    num_chunks_utilizados: Mapped[Optional[int]] = mapped_column(Integer, default=0)
    score_promedio_referencas: Mapped[Optional[float]] = mapped_column(Float, default=0.0)

    conversacion: Mapped["Conversacion"] = relationship("Conversacion", back_populates="mensajes")
    referencias_chunks: Mapped[List["Chunk"]] = relationship(
        "Chunk",
        secondary=chat_mensaje_referencias_rag,
        back_populates="chat_mensajes",
    )


# --- Modelos de Cosméticos y Compra ---

class Cosmetico(Base):
    __tablename__ = "cosmetico"

    cosmetico_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    nombre: Mapped[str] = mapped_column(String(100), nullable=False)
    tipo: Mapped[TipoCosmeticoEnum] = mapped_column(
        SQLEnum(
            TipoCosmeticoEnum,
            name="tipocosmeticoenum",
            schema=ENUM_SCHEMA,
        ),
        nullable=False,
    )
    precio: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    url_imagen: Mapped[str] = mapped_column(Text, nullable=False)


class Compra(Base):
    __tablename__ = "compra"

    compra_id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True) # Cambiado de cosmetico_id a compra_id como PK
    estudiante_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("estudiante.estudiante_id"), nullable=False)
    cosmetico_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("cosmetico.cosmetico_id"), nullable=False)
    fecha_compra: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), default=datetime.utcnow)

    estudiante: Mapped["Estudiante"] = relationship("Estudiante") # Relacion a Estudiante
    cosmetico: Mapped["Cosmetico"] = relationship("Cosmetico") # Relacion a Cosmético