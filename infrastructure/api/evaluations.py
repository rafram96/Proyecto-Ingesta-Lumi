from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from infrastructure.database import models
from infrastructure.database.database import get_db

router = APIRouter(prefix="/grupo3-rag/evaluations", tags=["Evaluations"])

DATA_DIR = Path("data/documents")
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _load_index(doc_dir: Path) -> dict:
    index_path = doc_dir / "index.json"
    if not index_path.exists():
        raise FileNotFoundError("Documento sin índice")
    try:
        return json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"Índice corrupto en {index_path}") from exc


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
    documento_db_id: Optional[int] = None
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


def _select_chunks(index: dict, section: Optional[str], topic: Optional[str], top_k: int) -> List[dict]:
    chosen = index.get("chunks", [])
    if section:
        chosen = [c for c in chosen if (c.get("section") or "General") == section]
    if topic:
        lowered = topic.lower()
        filtered = [c for c in chosen if lowered in c.get("text", "").lower()]
        if filtered:
            chosen = filtered
    return chosen[:max(top_k, 1)]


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


@router.post("/", response_model=EvaluationResponse)
async def generate_evaluation(payload: EvaluationRequest, db: Session = Depends(get_db)):
    if payload.num_questions <= 0:
        raise HTTPException(status_code=400, detail="num_questions debe ser > 0")

    doc_dir = DATA_DIR / payload.doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Documento no encontrado")

    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Documento sin índice")

    if not index.get("embeddings_computed"):
        raise HTTPException(status_code=409, detail="Calcula embeddings antes de generar evaluaciones")

    profesor = db.query(models.Profesor).filter(models.Profesor.profesor_id == payload.profesor_id).first()
    if profesor is None:
        raise HTTPException(status_code=404, detail="Profesor no encontrado")

    aula = db.query(models.Aula).filter(
        models.Aula.aula_id == payload.aula_id,
        models.Aula.profesor_id == payload.profesor_id,
    ).first()
    if aula is None:
        raise HTTPException(status_code=403, detail="El aula no pertenece al profesor")

    documento_db = None
    if payload.documento_db_id is not None:
        documento_db = db.query(models.Documento).filter(
            models.Documento.documento_id == payload.documento_db_id,
        ).first()
        if documento_db is None:
            raise HTTPException(status_code=404, detail="Documento en base de datos no encontrado para el profesor")

    selected_chunks = _select_chunks(index, payload.section, payload.topic, payload.top_k_chunks)
    if not selected_chunks:
        raise HTTPException(status_code=404, detail="No hay chunks disponibles para la sección/tópico solicitado")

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

    if documento_db is None:
        return EvaluationResponse(evaluacion_id=0, preguntas=created_questions)

    quiz = models.Quiz(
        profesor_id=payload.profesor_id,
        titulo=payload.titulo,
        documento_id=documento_db.documento_id,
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

    db.commit()

    return EvaluationResponse(evaluacion_id=quiz.evaluacion_id, preguntas=created_questions)
