"""Utility helpers para manejar conversaciones y mensajes de chat.

Encapsulan la lógica de acceso para reutilizarla desde la capa de API.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from infrastructure.database import models


class ChatAccessError(Exception):
    """El profesor no tiene acceso al recurso solicitado."""


class ChatNotFoundError(Exception):
    """La conversación solicitada no existe."""


def _ensure_student_for_teacher(db: Session, teacher_id: int, student_id: int) -> models.Estudiante:
    stmt = (
        select(models.Estudiante)
        .options(joinedload(models.Estudiante.aula))
        .where(models.Estudiante.estudiante_id == student_id)
    )
    estudiante = db.execute(stmt).scalar_one_or_none()
    if estudiante is None:
        raise ChatNotFoundError(
            "Estudiante no encontrado; verifique el identificador proporcionado"
        )
    if estudiante.aula is None:
        raise ChatAccessError(
            "El estudiante no tiene un aula asignada; asigne un aula antes de crear conversaciones"
        )
    if estudiante.aula.profesor_id != teacher_id:
        raise ChatAccessError(
            "El profesor no tiene acceso a este estudiante (aula asignada a otro profesor)"
        )
    return estudiante


def _get_student_with_aula(db: Session, student_id: int) -> models.Estudiante:
    stmt = (
        select(models.Estudiante)
        .options(joinedload(models.Estudiante.aula))
        .where(models.Estudiante.estudiante_id == student_id)
    )
    estudiante = db.execute(stmt).scalar_one_or_none()
    if estudiante is None:
        raise ChatNotFoundError(
            "Estudiante no encontrado; confirme que el ID existe en la tabla estudiante"
        )
    return estudiante


def create_conversation(
    db: Session,
    *,
    teacher_id: int,
    student_id: int,
    titulo: Optional[str] = None,
) -> models.Conversacion:
    _ensure_student_for_teacher(db, teacher_id, student_id)
    conversation = models.Conversacion(
        estudiante_id=student_id,
        titulo_resumen=titulo,
        fecha_inicio=datetime.utcnow(),
        ultima_interaccion=datetime.utcnow(),
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def create_conversation_for_student(
    db: Session,
    *,
    student_id: int,
    titulo: Optional[str] = None,
) -> models.Conversacion:
    estudiante = _get_student_with_aula(db, student_id)
    aula = estudiante.aula
    if aula is None:
        raise ChatAccessError(
            "El estudiante no tiene un aula asignada; asigne uno antes de crear conversaciones"
        )
    if aula.profesor_id is None:
        raise ChatAccessError(
            "El aula del estudiante no tiene profesor asignado; configure profesor_id primero"
        )
    return create_conversation(db, teacher_id=aula.profesor_id, student_id=student_id, titulo=titulo)


def list_conversations_for_teacher(
    db: Session,
    *,
    teacher_id: int,
    student_id: int,
    limit: int = 20,
    offset: int = 0,
) -> List[models.Conversacion]:
    _ensure_student_for_teacher(db, teacher_id, student_id)
    stmt = (
        select(models.Conversacion)
        .where(models.Conversacion.estudiante_id == student_id)
        .order_by(models.Conversacion.ultima_interaccion.desc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.execute(stmt).scalars())


def list_conversations_for_student(
    db: Session,
    *,
    student_id: int,
    limit: int = 20,
    offset: int = 0,
) -> List[models.Conversacion]:
    _get_student_with_aula(db, student_id)
    stmt = (
        select(models.Conversacion)
        .where(models.Conversacion.estudiante_id == student_id)
        .order_by(models.Conversacion.ultima_interaccion.desc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.execute(stmt).scalars())


def get_conversation(
    db: Session,
    *,
    teacher_id: int,
    conversation_id: int,
) -> models.Conversacion:
    stmt = (
        select(models.Conversacion)
        .options(joinedload(models.Conversacion.estudiante).joinedload(models.Estudiante.aula))
        .where(models.Conversacion.conversacion_id == conversation_id)
    )
    conversation = db.execute(stmt).scalar_one_or_none()
    if conversation is None:
        raise ChatNotFoundError("Conversación no encontrada")
    aula = conversation.estudiante.aula
    if aula is None or aula.profesor_id != teacher_id:
        raise ChatAccessError("El profesor no tiene acceso a esta conversación")
    return conversation


def get_conversation_for_student(
    db: Session,
    *,
    student_id: int,
    conversation_id: int,
) -> models.Conversacion:
    conversation = db.execute(
        select(models.Conversacion).where(models.Conversacion.conversacion_id == conversation_id)
    ).scalar_one_or_none()
    if conversation is None or conversation.estudiante_id != student_id:
        raise ChatNotFoundError("Conversación no encontrada para este estudiante")
    return conversation


def append_message(
    db: Session,
    *,
    conversation_id: int,
    remitente: models.RemitenteEnum,
    texto: str,
    tokens_consumidos_llm: Optional[int] = None,
    referencias_rag: Optional[dict] = None,
    latencia_ms: Optional[int] = None,
    num_chunks_utilizados: Optional[int] = None,
    score_promedio_referencias: Optional[float] = None,
) -> models.ChatMensaje:
    stmt = select(models.Conversacion).where(models.Conversacion.conversacion_id == conversation_id)
    conversation = db.execute(stmt).scalar_one_or_none()
    if conversation is None:
        raise ChatNotFoundError("Conversación no encontrada")

    message = models.ChatMensaje(
        conversacion_id=conversation_id,
        remitente=remitente,
        texto_mensaje=texto,
        tokens_consumidos_llm=tokens_consumidos_llm or 0,
        referencias_rag_jsonb=referencias_rag,
        latencia_ms=latencia_ms,
        num_chunks_utilizados=num_chunks_utilizados,
        score_promedio_referencias=score_promedio_referencias,
    )
    conversation.ultima_interaccion = datetime.utcnow()

    db.add(message)
    db.add(conversation)
    db.commit()
    db.refresh(message)
    return message


def list_messages(
    db: Session,
    *,
    conversation_id: int,
    limit: int = 100,
    offset: int = 0,
) -> List[models.ChatMensaje]:
    stmt = (
        select(models.ChatMensaje)
        .where(models.ChatMensaje.conversacion_id == conversation_id)
        .order_by(models.ChatMensaje.fecha_envio.asc())
        .offset(offset)
        .limit(limit)
    )
    return list(db.execute(stmt).scalars())
