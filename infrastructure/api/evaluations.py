from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from infrastructure.database import models
from infrastructure.database.database import get_db

router = APIRouter(prefix="/grupo3-rag/evaluations", tags=["Evaluations"])
logger = logging.getLogger("evaluations")
DEFAULT_DB_SCHEMA = (
    models.Base.metadata.schema
    or os.getenv("DB_SCHEMA_DEFAULT")
    or "group3_schema"
)

def _parse_doc_id(doc_id: str) -> int:
    try:
        return int(doc_id)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="doc_id debe ser un entero válido")


def _get_document_or_404(db: Session, doc_id: str) -> models.Documento:
    documento_id = _parse_doc_id(doc_id)
    documento = (
        db.query(models.Documento)
        .filter(models.Documento.documento_id == documento_id)
        .first()
    )
    if documento is None:
        raise HTTPException(status_code=404, detail="Documento no encontrado")
    return documento


def _fetch_chunk_rows(db: Session, documento_id: int):
    return (
        db.query(models.Chunk, models.ChunkSection.section_label)
        .outerjoin(
            models.ChunkSection,
            models.ChunkSection.chunk_id == models.Chunk.chunk_id,
        )
        .filter(models.Chunk.documento_id == documento_id)
        .order_by(models.Chunk.indice_en_documento)
        .all()
    )


def _available_sections(rows) -> List[str]:
    return sorted({(section or "General").strip() or "General" for _, section in rows})


class QuestionPayload(BaseModel):
    enunciado: str
    tipo: str
    nivel: Optional[str] = None
    opciones: Optional[List[str]] = None
    respuesta_correcta: Optional[str] = None
    competencia: Optional[str] = None
    desempeno: Optional[str] = None


class EvaluationRequest(BaseModel):
    doc_id: str
    profesor_id: int
    aula_id: int
    titulo: str
    section: Optional[str] = None
    topic: Optional[str] = None
    num_questions: int = 5
    top_k_chunks: int = 4


class EvaluationResponse(BaseModel):
    evaluacion_id: int
    preguntas: List[QuestionPayload]





def _sanitize_response_text(raw_text: str) -> str:
    match = re.search(r"```json(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"\[(.|\s)*\]", raw_text)
    if match:
        return match.group(0)
    return raw_text.strip()

def _friendly_db_error(exc: Exception) -> Optional[str]:
    text = str(exc).lower()

    # Error 42704 = undefined_object (tipo no existe)
    if "undefined_object" in text or "42704" in text:
        return (
            "El tipo ENUM solicitado no existe en la base de datos. "
            "Ejecuta /grupo3-rag/evaluations/maintenance/ensure-enums primero."
        )

    # Error 23505 = duplicate_object (intento de recrear tipo)
    if "duplicate_object" in text or "23505" in text:
        return (
            "El tipo ENUM ya existe, pero en otro schema o fue creado previamente. "
            "Ejecuta /grupo3-rag/evaluations/maintenance/fix-enums-schema."
        )

    # Error por schema incorrecto
    if "does not exist" in text and "schema" in text:
        return (
            "El schema del tipo ENUM es incorrecto. "
            "Verifica DEFAULT_DB_SCHEMA o usa /fix-enums-schema."
        )

    # Error CAST: cuando el ORM intenta usar el enum pero PostgreSQL no tiene el valor
    if "invalid input value for enum" in text:
        return (
            "La BD tiene el tipo ENUM pero le falta un valor requerido. "
            "Ejecuta /ensure-enums para agregar valores faltantes."
        )

    return None

def _question_from_dict(payload: dict) -> QuestionPayload:
    return QuestionPayload(
        enunciado=payload.get("enunciado") or payload.get("pregunta") or payload.get("texto") or "Pregunta generada",
        tipo=(payload.get("tipo") or "multiple_opcion"),
        nivel=payload.get("nivel") or payload.get("nivel_comprension"),
        opciones=payload.get("opciones") or payload.get("opciones_respuesta"),
        respuesta_correcta=payload.get("respuesta_correcta") or payload.get("respuesta"),
        competencia=payload.get("competencia") or payload.get("competencia_evaluada"),
        desempeno=payload.get("desempeno") or payload.get("desempeno_evaluado"),
    )


def _map_tipo(tipo_raw: str) -> models.TipoPreguntaEnum:
    tipo = (tipo_raw or "").strip().lower()
    if "abierta" in tipo:
        return models.TipoPreguntaEnum.ABIERTA
    return models.TipoPreguntaEnum.MULTIPLE_OPCION


def _map_nivel(nivel_raw: Optional[str]) -> models.NivelComprensionEnum:
    value = (nivel_raw or "Literal").strip().lower()
    if value.startswith("infer"):
        return models.NivelComprensionEnum.INFERENCIAL
    if value.startswith("crit"):
        return models.NivelComprensionEnum.CRITICO
    return models.NivelComprensionEnum.LITERAL


def _options_to_dict(options: Optional[List[str]]) -> Optional[dict]:
    if not options:
        return None
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    mapped = {}
    for idx, opt in enumerate(options):
        if idx >= len(letters):
            break
        mapped[letters[idx]] = opt
    return mapped or None


def _select_chunks(rows, section: Optional[str], topic: Optional[str], top_k: int) -> List[dict]:
    normalized = [
        {
            "chunk_id": str(chunk.chunk_id),
            "text": chunk.texto_contenido or "",
            "section": (section_label or "General").strip() or "General",
        }
        for chunk, section_label in rows
    ]
    chosen = normalized
    if section:
        target = section.strip().lower()
        chosen = [c for c in chosen if c["section"].lower() == target]
    if topic:
        lowered = topic.lower()
        filtered = [c for c in chosen if lowered in c["text"].lower()]
        if filtered:
            chosen = filtered
    return chosen[: max(top_k, 1)]


def _build_prompt(context_blocks: List[str], payload: EvaluationRequest) -> str:
    context_text = "\n\n".join(context_blocks)
    topic_hint = f"Tema objetivo: {payload.topic}\n" if payload.topic else ""
    section_hint = f"Sección seleccionada: {payload.section}\n" if payload.section else ""
    return (
        "Eres un profesor experto en comprensión lectora."
        "Genera preguntas alineadas con la competencia comunicativa peruana.\n"
        f"{section_hint}{topic_hint}"
        f"Texto de referencia:\n{context_text}\n\n"
        f"Genera exactamente {payload.num_questions} preguntas en formato JSON con el esquema:\n"
        "[{'enunciado': str, 'tipo': 'multiple_opcion'|'abierta', 'nivel': 'Literal'|'Inferencial'|'Critico',"
        " 'opciones': ['A', 'B', ...] (solo si es multiple_opcion), 'respuesta_correcta': str,"
        " 'competencia': str, 'desempeno': str}]"
    )


def _call_gemini(prompt: str) -> str:
    try:
        from google import genai
    except ImportError as exc:  # pragma: no cover
        raise HTTPException(status_code=503, detail=f"SDK google.genai no disponible: {exc}")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY no configurada")

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=503, detail=f"No se pudo crear genai.Client: {exc}")

    model_name = os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash")
    try:
        response = client.models.generate_content(model=model_name, contents=prompt)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini no pudo generar la evaluación: {exc}")

    text = getattr(response, "text", None)
    if text:
        return text
    if isinstance(response, dict):
        candidates = response.get("candidates") or []
        if candidates and isinstance(candidates[0], dict):
            for key in ("content", "text"):
                if candidates[0].get(key):
                    return candidates[0][key]
    return str(response)


def _raise_internal_error(context: str, exc: Exception) -> None:
    logger.exception("%s: %s", context, exc)
    message = _friendly_db_error(exc) or f"{context}. Detalle técnico: {exc}"
    raise HTTPException(status_code=500, detail=message)




@router.post("/", response_model=EvaluationResponse)
async def generate_evaluation(payload: EvaluationRequest, db: Session = Depends(get_db)):
    if payload.num_questions <= 0:
        raise HTTPException(status_code=400, detail="num_questions debe ser > 0")

    try:
        documento = _get_document_or_404(db, payload.doc_id)

        total_chunks = (
            db.query(func.count(models.Chunk.chunk_id))
            .filter(models.Chunk.documento_id == documento.documento_id)
            .scalar()
            or 0
        )
        if total_chunks == 0:
            raise HTTPException(status_code=404, detail="Documento sin chunks procesados")

        pending = (
            db.query(func.count(models.Chunk.chunk_id))
            .filter(
                models.Chunk.documento_id == documento.documento_id,
                models.Chunk.embedding.is_(None),
            )
            .scalar()
            or 0
        )
        if pending:
            raise HTTPException(status_code=409, detail="Embeddings no están listos para este documento")

        rows = _fetch_chunk_rows(db, documento.documento_id)

        profesor = db.query(models.Profesor).filter(models.Profesor.profesor_id == payload.profesor_id).first()
        if profesor is None:
            raise HTTPException(status_code=404, detail="Profesor no encontrado")

        aula = db.query(models.Aula).filter(
            models.Aula.aula_id == payload.aula_id,
            models.Aula.profesor_id == payload.profesor_id,
        ).first()
        if aula is None:
            raise HTTPException(status_code=403, detail="El aula no pertenece al profesor")

        selected_chunks = _select_chunks(rows, payload.section, payload.topic, payload.top_k_chunks)
        if not selected_chunks:
            available_sections = _available_sections(rows)
            detail = "No hay chunks disponibles para la sección/tópico solicitado"
            if available_sections:
                detail += f". Secciones disponibles: {', '.join(available_sections)}"
            raise HTTPException(status_code=404, detail=detail)

        context_blocks = [chunk.get("text", "") for chunk in selected_chunks]
        prompt = _build_prompt(context_blocks, payload)
        llm_output = _call_gemini(prompt)

        try:
            parsed = json.loads(_sanitize_response_text(llm_output))
        except json.JSONDecodeError:
            parsed = []

        if not isinstance(parsed, list):
            parsed = [parsed]

        questions = [_question_from_dict(item) for item in parsed if isinstance(item, dict)]
        if len(questions) < payload.num_questions:
            while len(questions) < payload.num_questions:
                questions.append(
                    QuestionPayload(
                        enunciado="Explica con tus palabras la idea principal del bloque leído.",
                        tipo="abierta",
                        nivel="Inferencial",
                    )
                )

        created_questions: List[QuestionPayload] = questions[: payload.num_questions]

        quiz = models.Quiz(
            profesor_id=payload.profesor_id,
            titulo=payload.titulo,
            documento_id=documento.documento_id,
            aula_id=payload.aula_id,
            fecha_creacion=datetime.utcnow(),
            es_oficial=False,
        )
        db.add(quiz)
        db.flush()

        for qp in created_questions:
            tipo_enum = _map_tipo(qp.tipo)
            nivel_enum = _map_nivel(qp.nivel)
            opciones_dict = _options_to_dict(qp.opciones)

            pregunta = models.Pregunta(
                quiz_id=quiz.evaluacion_id,
                texto_pregunta=qp.enunciado,
                tipo_pregunta=tipo_enum,
                opciones_respuesta=opciones_dict,
                respuesta_correcta=qp.respuesta_correcta,
                nivel_comprension=nivel_enum,
                competencia_evaluada=qp.competencia,
                desempeno_evaluado=qp.desempeno,
            )
            db.add(pregunta)

        try:
            db.commit()
        except Exception as exc:
            db.rollback()
            _raise_internal_error("No se pudo guardar la evaluación generada", exc)

        return EvaluationResponse(evaluacion_id=quiz.evaluacion_id, preguntas=created_questions)
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        _raise_internal_error(
            f"Error inesperado generando evaluación para doc_id={payload.doc_id}",
            exc,
        )
