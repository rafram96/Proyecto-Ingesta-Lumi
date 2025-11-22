"""Routers para exponer el historial de chats alumno ↔︎ profesor."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
import logging
from pydantic import BaseModel
from sqlalchemy.orm import Session
import asyncio
from infrastructure.services import llm_service

from infrastructure.database.database import get_db
from infrastructure.database import models
from infrastructure.database.chat_repository import (
    ChatAccessError,
    ChatNotFoundError,
    append_message,
    create_conversation,
    create_conversation_for_student,
    get_conversation,
    get_conversation_for_student,
    list_conversations_for_teacher,
    list_conversations_for_student,
    list_messages,
)

router = APIRouter(prefix="/grupo3-rag/chats", tags=["Chats"])
logger = logging.getLogger("chats")


class ConversationCreateRequest(BaseModel):
    titulo: Optional[str] = None


class ConversationResponse(BaseModel):
    conversacion_id: int
    estudiante_id: int
    fecha_inicio: datetime
    ultima_interaccion: datetime
    titulo_resumen: Optional[str] = None

    @classmethod
    def from_model(cls, conversation: models.Conversacion) -> "ConversationResponse":
        return cls(
            conversacion_id=conversation.conversacion_id,
            estudiante_id=conversation.estudiante_id,
            fecha_inicio=conversation.fecha_inicio,
            ultima_interaccion=conversation.ultima_interaccion,
            titulo_resumen=conversation.titulo_resumen,
        )


class MessageCreateRequest(BaseModel):
    remitente: models.RemitenteEnum
    texto: str
    tokens_consumidos_llm: Optional[int] = 0
    referencias_rag: Optional[dict] = None
    latencia_ms: Optional[int] = None
    num_chunks_utilizados: Optional[int] = None
    score_promedio_referencias: Optional[float] = None


class MessageResponse(BaseModel):
    mensaje_id: int
    conversacion_id: int
    remitente: models.RemitenteEnum
    texto_mensaje: str
    fecha_envio: datetime
    tokens_consumidos_llm: Optional[int]
    referencias_rag: Optional[dict]
    latencia_ms: Optional[int]
    num_chunks_utilizados: Optional[int]
    score_promedio_referencias: Optional[float]

    @classmethod
    def from_model(cls, message: models.ChatMensaje) -> "MessageResponse":
        return cls(
            mensaje_id=message.mensaje_id,
            conversacion_id=message.conversacion_id,
            remitente=message.remitente,
            texto_mensaje=message.texto_mensaje,
            fecha_envio=message.fecha_envio,
            tokens_consumidos_llm=message.tokens_consumidos_llm,
            referencias_rag=message.referencias_rag_jsonb,
            latencia_ms=message.latencia_ms,
            num_chunks_utilizados=message.num_chunks_utilizados,
            score_promedio_referencias=message.score_promedio_referencias,
        )


class ConversationDetailResponse(BaseModel):
    conversacion: ConversationResponse
    mensajes: List[MessageResponse]


def _handle_repo_errors(exc: Exception):
    if isinstance(exc, ChatAccessError):
        raise HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, ChatNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc))
    logger.exception("Error inesperado en el historial de chats", exc_info=exc)
    raise HTTPException(status_code=500, detail=str(exc))


@router.post(
    "/teachers/{teacher_id}/students/{student_id}/conversations",
    response_model=ConversationResponse,
    summary="Crear conversación (Profesor)",
    description="Permite a un profesor iniciar una nueva conversación con un estudiante específico.",
)
def create_conversation_route(
    teacher_id: int,
    student_id: int,
    payload: ConversationCreateRequest,
    db: Session = Depends(get_db),
):
    try:
        conversation = create_conversation(
            db,
            teacher_id=teacher_id,
            student_id=student_id,
            titulo=payload.titulo,
        )
        return ConversationResponse.from_model(conversation)
    except Exception as exc:  # pragma: no cover - FastAPI handles responses
        _handle_repo_errors(exc)


@router.get(
    "/teachers/{teacher_id}/students/{student_id}/conversations",
    response_model=List[ConversationResponse],
    summary="Listar conversaciones (Profesor)",
    description="Devuelve el historial de conversaciones entre un profesor y un estudiante.",
)
def list_conversations_route(
    teacher_id: int,
    student_id: int,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    try:
        conversations = list_conversations_for_teacher(
            db,
            teacher_id=teacher_id,
            student_id=student_id,
            limit=limit,
            offset=offset,
        )
        return [ConversationResponse.from_model(conv) for conv in conversations]
    except Exception as exc:  # pragma: no cover
        _handle_repo_errors(exc)


@router.post(
    "/students/{student_id}/conversations",
    response_model=ConversationResponse,
    summary="Crear conversación (Estudiante)",
    description="Permite a un estudiante iniciar una nueva conversación con su profesor asignado.",
)
def student_create_conversation_route(
    student_id: int,
    payload: ConversationCreateRequest,
    db: Session = Depends(get_db),
):
    try:
        conversation = create_conversation_for_student(
            db,
            student_id=student_id,
            titulo=payload.titulo,
        )
        return ConversationResponse.from_model(conversation)
    except Exception as exc:  # pragma: no cover
        _handle_repo_errors(exc)


@router.get(
    "/students/{student_id}/conversations",
    response_model=List[ConversationResponse],
    summary="Listar conversaciones (Estudiante)",
    description="Devuelve todas las conversaciones del estudiante.",
)
def student_list_conversations_route(
    student_id: int,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    try:
        conversations = list_conversations_for_student(
            db,
            student_id=student_id,
            limit=limit,
            offset=offset,
        )
        return [ConversationResponse.from_model(conv) for conv in conversations]
    except Exception as exc:  # pragma: no cover
        _handle_repo_errors(exc)


@router.get(
    "/students/{student_id}/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Obtener detalle de conversación (Estudiante)",
    description="Devuelve los mensajes de una conversación específica para el estudiante.",
)
def student_conversation_detail_route(
    student_id: int,
    conversation_id: int,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    try:
        conversation = get_conversation_for_student(
            db,
            student_id=student_id,
            conversation_id=conversation_id,
        )
        messages = list_messages(
            db,
            conversation_id=conversation_id,
            limit=limit,
            offset=offset,
        )
        return ConversationDetailResponse(
            conversacion=ConversationResponse.from_model(conversation),
            mensajes=[MessageResponse.from_model(msg) for msg in messages],
        )
    except Exception as exc:  # pragma: no cover
        _handle_repo_errors(exc)


@router.post(
    "/students/{student_id}/conversations/{conversation_id}/messages",
    response_model=MessageResponse,
    summary="Enviar mensaje (Estudiante)",
    description="Agrega un mensaje del estudiante a la conversación.",
)
async def student_append_message_route(
    student_id: int,
    conversation_id: int,
    payload: MessageCreateRequest,
    db: Session = Depends(get_db),
):
    try:
        get_conversation_for_student(
            db,
            student_id=student_id,
            conversation_id=conversation_id,
        )
        
        # 1. Guardar mensaje del estudiante
        student_msg = append_message(
            db,
            conversation_id=conversation_id,
            remitente=payload.remitente,
            texto=payload.texto,
            tokens_consumidos_llm=payload.tokens_consumidos_llm,
            referencias_rag=payload.referencias_rag,
            latencia_ms=payload.latencia_ms,
            num_chunks_utilizados=payload.num_chunks_utilizados,
            score_promedio_referencias=payload.score_promedio_referencias,
        )

        # 2. Generar respuesta del bot (RAG)
        try:
            # A. Generar embedding de la consulta
            query_embedding = await llm_service.embed_text(payload.texto)
            
            # B. Buscar chunks relevantes (RAG)
            # Nota: Buscamos en todos los documentos por ahora. Idealmente filtrar por aula/curso.
            relevant_chunks = []
            context_text = ""
            if query_embedding:
                # Usamos cosine distance de pgvector
                chunks = (
                    db.query(models.Chunk)
                    .filter(models.Chunk.embedding.is_not(None))
                    .order_by(models.Chunk.embedding.cosine_distance(query_embedding))
                    .limit(3)
                    .all()
                )
                
                relevant_chunks = [
                    {
                        "chunk_id": c.chunk_id,
                        "texto": c.texto_contenido,
                        "documento_id": c.documento_id
                    }
                    for c in chunks
                ]
                context_text = "\n\n".join([c.texto_contenido for c in chunks])

            # C. Construir prompt
            system_prompt = (
                "Eres Lumi, un asistente educativo amigable y servicial para estudiantes."
                "Responde a la pregunta del estudiante basándote en el siguiente contexto si es relevante."
                "Si el contexto no es relevante, usa tu conocimiento general pero sé útil."
                "Sé conciso y motivador."
            )
            full_prompt = f"{system_prompt}\n\nContexto:\n{context_text}\n\nPregunta Estudiante: {payload.texto}"

            # D. Llamar al LLM
            bot_reply_text = await llm_service.generate_response(full_prompt)

            # E. Guardar respuesta del bot
            append_message(
                db,
                conversation_id=conversation_id,
                remitente=models.RemitenteEnum.LUMI,
                texto=bot_reply_text,
                referencias_rag={"chunks": [c["chunk_id"] for c in relevant_chunks]},
                tokens_consumidos_llm=0, # TODO: Calcular tokens reales
            )
            
        except Exception as e:
            logger.error(f"Error generando respuesta del bot: {e}")
            # No fallamos el request original, solo logueamos el error. 
            # El usuario verá su mensaje pero no la respuesta.
            pass

        return MessageResponse.from_model(student_msg)
    except Exception as exc:  # pragma: no cover
        _handle_repo_errors(exc)


@router.post(
    "/teachers/{teacher_id}/conversations/{conversation_id}/messages",
    response_model=MessageResponse,
    summary="Enviar mensaje (Profesor)",
    description="Agrega un mensaje del profesor a la conversación.",
)
def append_message_route(
    teacher_id: int,
    conversation_id: int,
    payload: MessageCreateRequest,
    db: Session = Depends(get_db),
):
    try:
        # Garantiza que la conversación pertenece al profesor
        get_conversation(db, teacher_id=teacher_id, conversation_id=conversation_id)
        message = append_message(
            db,
            conversation_id=conversation_id,
            remitente=payload.remitente,
            texto=payload.texto,
            tokens_consumidos_llm=payload.tokens_consumidos_llm,
            referencias_rag=payload.referencias_rag,
            latencia_ms=payload.latencia_ms,
            num_chunks_utilizados=payload.num_chunks_utilizados,
            score_promedio_referencias=payload.score_promedio_referencias,
        )
        return MessageResponse.from_model(message)
    except Exception as exc:  # pragma: no cover
        _handle_repo_errors(exc)


@router.get(
    "/teachers/{teacher_id}/conversations/{conversation_id}",
    response_model=ConversationDetailResponse,
    summary="Obtener detalle de conversación (Profesor)",
    description="Devuelve los mensajes de una conversación específica para el profesor.",
)
def conversation_detail_route(
    teacher_id: int,
    conversation_id: int,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    try:
        conversation = get_conversation(
            db,
            teacher_id=teacher_id,
            conversation_id=conversation_id,
        )
        messages = list_messages(
            db,
            conversation_id=conversation_id,
            limit=limit,
            offset=offset,
        )
        return ConversationDetailResponse(
            conversacion=ConversationResponse.from_model(conversation),
            mensajes=[MessageResponse.from_model(msg) for msg in messages],
        )
    except Exception as exc:
        _handle_repo_errors(exc)


@router.delete(
    "/{conversation_id}",
    status_code=204,
    summary="Eliminar conversación",
    description="Elimina permanentemente una conversación y todos sus mensajes.",
)
def delete_conversation_route(
    conversation_id: int,
    db: Session = Depends(get_db),
):
    try:
        conv = db.query(models.Conversacion).filter(models.Conversacion.conversacion_id == conversation_id).first()
        if not conv:
            raise ChatNotFoundError(f"Conversación {conversation_id} no encontrada")
        
        db.delete(conv)
        db.commit()
    except Exception as exc:
        db.rollback()
        _handle_repo_errors(exc)


@router.post(
    "/maintenance/fix-schema",
    summary="Corregir esquema de BD (Mantenimiento)",
    description="Endpoint temporal para agregar columnas faltantes a la tabla chatmensaje.",
)
def fix_chat_schema(db: Session = Depends(get_db)):
    from sqlalchemy import text
    
    schema = models.ENUM_SCHEMA
    try:
        stmt = text(
            f"ALTER TABLE {schema}.chatmensaje "
            "ADD COLUMN IF NOT EXISTS score_promedio_referencias FLOAT DEFAULT 0.0"
        )
        db.execute(stmt)
        db.commit()
        return {"status": "success", "message": "Schema updated successfully"}
    except Exception as exc:
        db.rollback()
        logger.error("Error updating schema", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error updating schema: {str(exc)}")
