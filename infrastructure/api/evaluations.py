from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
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
    pregunta_id: Optional[int] = None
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
    # message = _friendly_db_error(exc) or f"{context}. Detalle técnico: {exc}"
    # FORCE RAW ERROR FOR DEBUGGING
    message = f"{context}. RAW ERROR: {exc}"
    raise HTTPException(status_code=500, detail=message)


class EvaluationListItem(BaseModel):
    evaluacion_id: int
    titulo: str
    profesor_id: int
    aula_id: int
    nombre_aula: str
    fecha_creacion: datetime
    total_preguntas: int

@router.get(
    "/list",
    response_model=List[EvaluationListItem],
    summary="Listar evaluaciones",
    description="Retorna una lista de evaluaciones creadas, con filtros opcionales."
)
def list_evaluations(
    profesor_id: Optional[int] = Query(None, description="Filtrar por ID de profesor"),
    aula_id: Optional[int] = Query(None, description="Filtrar por ID de aula"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db)
):
    query = db.query(models.Quiz).join(models.Aula)
    if profesor_id:
        query = query.filter(models.Quiz.profesor_id == profesor_id)
    if aula_id:
        query = query.filter(models.Quiz.aula_id == aula_id)
    
    quizzes = query.order_by(models.Quiz.fecha_creacion.desc()).offset(offset).limit(limit).all()
    
    results = []
    for q in quizzes:
        count_q = db.query(func.count(models.Pregunta.pregunta_id)).filter(models.Pregunta.quiz_id == q.evaluacion_id).scalar()
        results.append(EvaluationListItem(
            evaluacion_id=q.evaluacion_id,
            titulo=q.titulo,
            profesor_id=q.profesor_id,
            aula_id=q.aula_id,
            nombre_aula=f"{q.aula.nombre_aula} {q.aula.grado_seccion}",
            fecha_creacion=q.fecha_creacion,
            total_preguntas=count_q or 0
        ))
    return results


class QuestionDetail(QuestionPayload):
    pregunta_id: int


class EvaluationDetailResponse(BaseModel):
    evaluacion_id: int
    titulo: str
    profesor_id: int
    aula_id: int
    nombre_aula: str
    fecha_creacion: datetime
    preguntas: List[QuestionDetail]


@router.get(
    "/{evaluacion_id}",
    response_model=EvaluationDetailResponse,
    summary="Obtener evaluación por ID",
    description="Retorna todos los detalles de una evaluación, incluyendo sus preguntas y respuestas esperadas."
)
def get_evaluation_by_id(evaluacion_id: int, db: Session = Depends(get_db)):
    quiz = (
        db.query(models.Quiz)
        .join(models.Aula)
        .filter(models.Quiz.evaluacion_id == evaluacion_id)
        .first()
    )
    if not quiz:
        raise HTTPException(status_code=404, detail="Evaluación no encontrada")

    # Fetch questions
    questions_db = (
        db.query(models.Pregunta)
        .filter(models.Pregunta.quiz_id == evaluacion_id)
        .order_by(models.Pregunta.pregunta_id)
        .all()
    )

    mapped_questions = []
    for q in questions_db:
        # Convert options dict back to list if present
        options_list = []
        if q.opciones_respuesta:
            # Assuming keys are A, B, C... sort by key and take values
            sorted_items = sorted(q.opciones_respuesta.items(), key=lambda x: x[0])
            options_list = [val for _, val in sorted_items]

        mapped_questions.append(
            QuestionDetail(
                pregunta_id=q.pregunta_id,
                enunciado=q.texto_pregunta,
                tipo=q.tipo_pregunta.value if hasattr(q.tipo_pregunta, "value") else q.tipo_pregunta,
                nivel=q.nivel_comprension.value if hasattr(q.nivel_comprension, "value") else q.nivel_comprension,
                opciones=options_list if options_list else None,
                respuesta_correcta=q.respuesta_correcta,
                competencia=q.competencia_evaluada,
                desempeno=q.desempeno_evaluado,
            )
        )

    return EvaluationDetailResponse(
        evaluacion_id=quiz.evaluacion_id,
        titulo=quiz.titulo,
        profesor_id=quiz.profesor_id,
        aula_id=quiz.aula_id,
        nombre_aula=f"{quiz.aula.nombre_aula} {quiz.aula.grado_seccion}",
        fecha_creacion=quiz.fecha_creacion,
        preguntas=mapped_questions,
    )


class SubmissionSummary(BaseModel):
    estudiante_id: int
    nombre_estudiante: str
    fecha_envio: datetime
    score_promedio: float
    nivel_logro: str  # AD, A, B, C based on average


@router.get(
    "/{evaluacion_id}/submissions",
    response_model=List[SubmissionSummary],
    summary="Listar envíos de una evaluación",
    description="Retorna la lista de estudiantes que han respondido la evaluación con su puntaje promedio."
)
def list_evaluation_submissions(evaluacion_id: int, db: Session = Depends(get_db)):
    # Verify quiz exists
    quiz = db.query(models.Quiz).filter(models.Quiz.evaluacion_id == evaluacion_id).first()
    if not quiz:
        raise HTTPException(status_code=404, detail="Evaluación no encontrada")

    # Get all questions for this quiz
    question_ids = [
        q.pregunta_id 
        for q in db.query(models.Pregunta.pregunta_id).filter(models.Pregunta.quiz_id == evaluacion_id).all()
    ]
    
    if not question_ids:
        return []

    # Get all answers for these questions
    answers = (
        db.query(models.RespuestaEstudiante)
        .filter(models.RespuestaEstudiante.pregunta_id.in_(question_ids))
        .join(models.Estudiante)
        .join(models.Usuario)
        .all()
    )

    # Group by student
    submissions_map = {}
    for ans in answers:
        sid = ans.estudiante_id
        if sid not in submissions_map:
            submissions_map[sid] = {
                "estudiante": ans.estudiante,
                "answers": [],
                "latest_date": ans.fecha_respuesta
            }
        submissions_map[sid]["answers"].append(ans)
        if ans.fecha_respuesta > submissions_map[sid]["latest_date"]:
             submissions_map[sid]["latest_date"] = ans.fecha_respuesta

    results = []
    for sid, data in submissions_map.items():
        student_answers = data["answers"]
        total_score = 0.0
        count = 0
        
        for a in student_answers:
            # Map qualitative back to numeric for average
            val = a.nivel_logro_cualitativo
            score = 0
            if val == models.NivelLogroCualitativoEnum.AD: score = 20
            elif val == models.NivelLogroCualitativoEnum.A: score = 16
            elif val == models.NivelLogroCualitativoEnum.B: score = 13
            elif val == models.NivelLogroCualitativoEnum.C: score = 5
            
            total_score += score
            count += 1
            
        avg = total_score / count if count > 0 else 0
        qualitative = _map_score_to_qualitative(avg)
        
        results.append(SubmissionSummary(
            estudiante_id=sid,
            nombre_estudiante=data["estudiante"].usuario.nombre_completo,
            fecha_envio=data["latest_date"],
            score_promedio=round(avg, 1),
            nivel_logro=qualitative.value
        ))
        
    return results


class StudentHistoryItem(BaseModel):
    evaluacion_id: int
    titulo: str
    fecha_envio: datetime
    score_promedio: float
    nivel_logro: str

@router.get(
    "/history/student/{estudiante_id}",
    response_model=List[StudentHistoryItem],
    summary="Historial de evaluaciones de un estudiante",
    description="Retorna todas las evaluaciones tomadas por un estudiante con su puntaje."
)
def get_student_history(estudiante_id: int, db: Session = Depends(get_db)):
    # Find all answers by student
    # We need to group by quiz
    
    # 1. Get all answers with question and quiz info
    results = (
        db.query(
            models.RespuestaEstudiante,
            models.Pregunta,
            models.Quiz
        )
        .join(models.Pregunta, models.Pregunta.pregunta_id == models.RespuestaEstudiante.pregunta_id)
        .join(models.Quiz, models.Quiz.evaluacion_id == models.Pregunta.quiz_id)
        .filter(models.RespuestaEstudiante.estudiante_id == estudiante_id)
        .all()
    )
    
    if not results:
        return []

    # 2. Group by Quiz
    history_map = {}
    for ans, preg, quiz in results:
        qid = quiz.evaluacion_id
        if qid not in history_map:
            history_map[qid] = {
                "quiz": quiz,
                "answers": [],
                "latest_date": ans.fecha_respuesta
            }
        history_map[qid]["answers"].append(ans)
        if ans.fecha_respuesta > history_map[qid]["latest_date"]:
            history_map[qid]["latest_date"] = ans.fecha_respuesta

    # 3. Calculate scores per quiz
    history_list = []
    for qid, data in history_map.items():
        quiz = data["quiz"]
        answers = data["answers"]
        
        # We need to know total questions to calculate score correctly if we want to be precise,
        # but here we can just sum the scores if they are stored as raw points.
        # However, we don't store the raw score in the DB, we store qualitative level and correctness.
        # Wait, the DB doesn't store the numeric score per question!
        # We only have `nivel_logro_cualitativo`.
        # We can approximate the score from the qualitative level or we should have stored the score.
        # For now, let's approximate based on the qualitative level stored.
        
        total_score_approx = 0.0
        # To do this correctly, we should probably add a 'puntaje_obtenido' column to RespuestaEstudiante,
        # but for now let's use the qualitative enum to map back to a representative score.
        # Or, since we just changed the logic to 20 points total, the 'average' logic in list_submissions
        # was assuming 0-20 per question.
        # Now that we changed it, the stored qualitative level still represents a range.
        
        # Let's count how many "AD"s, "A"s etc.
        # Actually, the user wants "historial de evaluaciones".
        # If we want to show the score out of 20, we need to sum the points.
        # But we don't have the points stored.
        # We can re-calculate if we know the weight.
        
        # Let's calculate total questions for this quiz to get the weight
        total_questions = db.query(func.count(models.Pregunta.pregunta_id)).filter(models.Pregunta.quiz_id == qid).scalar() or 1
        points_per_q = 20.0 / total_questions
        
        current_score = 0.0
        for a in answers:
            # Map qualitative to percentage of the weight?
            # AD = 100%, A = 80%, B = 65%, C = 30% (Approximation)
            val = a.nivel_logro_cualitativo
            factor = 0.0
            if val == models.NivelLogroCualitativoEnum.AD: factor = 1.0
            elif val == models.NivelLogroCualitativoEnum.A: factor = 0.8
            elif val == models.NivelLogroCualitativoEnum.B: factor = 0.65
            elif val == models.NivelLogroCualitativoEnum.C: factor = 0.3
            
            current_score += (points_per_q * factor)
            
        # Qualitative for the whole exam
        percentage = (current_score / 20.0) * 100
        overall_qualitative = _map_percentage_to_qualitative(percentage)
        
        history_list.append(StudentHistoryItem(
            evaluacion_id=qid,
            titulo=quiz.titulo,
            fecha_envio=data["latest_date"],
            score_promedio=round(current_score, 2),
            nivel_logro=overall_qualitative.value
        ))
        
    return sorted(history_list, key=lambda x: x.fecha_envio, reverse=True)

@router.delete(
    "/{evaluacion_id}",
    status_code=204,
    summary="Eliminar evaluación",
    description="Elimina una evaluación y todos sus datos asociados (preguntas, respuestas)."
)
def delete_evaluation(evaluacion_id: int, db: Session = Depends(get_db)):
    quiz = db.query(models.Quiz).filter(models.Quiz.evaluacion_id == evaluacion_id).first()
    if not quiz:
        raise HTTPException(status_code=404, detail="Evaluación no encontrada")
    
    try:
        questions = db.query(models.Pregunta.pregunta_id).filter(models.Pregunta.quiz_id == evaluacion_id).all()
        question_ids = [q.pregunta_id for q in questions]
        
        if question_ids:
            db.query(models.RespuestaEstudiante).filter(
                models.RespuestaEstudiante.pregunta_id.in_(question_ids)
            ).delete(synchronize_session=False)
        
        # 2. Delete questions
        db.query(models.Pregunta).filter(models.Pregunta.quiz_id == evaluacion_id).delete(synchronize_session=False)
        
        # 3. Delete quiz
        db.delete(quiz)
        db.commit()
    except Exception as exc:
        db.rollback()
        _raise_internal_error("Error eliminando evaluación", exc)
    
    return None




@router.post(
    "/",
    response_model=EvaluationResponse,
    summary="Generar evaluación (Quiz)",
    description="Genera un quiz de preguntas múltiples y abiertas basado en un documento y parámetros específicos.",
)
def generate_evaluation(payload: EvaluationRequest, db: Session = Depends(get_db)):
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
            db.flush()
            qp.pregunta_id = pregunta.pregunta_id

        try:
            db.commit()
        except Exception as exc:
            db.rollback()
            _raise_internal_error("No se pudo guardar la evaluación generada", exc)

        return EvaluationResponse(evaluacion_id=quiz.evaluacion_id, preguntas=created_questions)
    except HTTPException:
        raise
    except Exception as exc:
        _raise_internal_error(
            f"Error inesperado generando evaluación para doc_id={payload.doc_id}",
            exc,
        )


# --- Grading & Metrics ---

class AnswerSubmission(BaseModel):
    pregunta_id: int
    respuesta: str

class SubmissionRequest(BaseModel):
    estudiante_id: int
    respuestas: List[AnswerSubmission]

class SubmissionResponse(BaseModel):
    score_total: float
    feedback_general: str
    detalles: List[dict]

class GradeOverrideRequest(BaseModel):
    nivel_logro: str  # "AD", "A", "B", "C"
    feedback: Optional[str] = None

class AulaMetrics(BaseModel):
    aula_id: int
    nombre: str
    promedio: float
    participacion: float

class DashboardMetricsResponse(BaseModel):
    promedio_general: float
    tasa_participacion: float
    total_estudiantes: int
    evaluaciones_activas: int
    resumen_general: dict
    desglose_aulas: List[AulaMetrics]

def _map_percentage_to_qualitative(percentage: float) -> models.NivelLogroCualitativoEnum:
    if percentage >= 90:
        return models.NivelLogroCualitativoEnum.AD
    if percentage >= 75:
        return models.NivelLogroCualitativoEnum.A
    if percentage >= 60:
        return models.NivelLogroCualitativoEnum.B
    return models.NivelLogroCualitativoEnum.C

def _map_score_to_qualitative(score: float) -> models.NivelLogroCualitativoEnum:
    # Deprecated/Fallback, assumes score out of 20
    return _map_percentage_to_qualitative((score / 20.0) * 100)

def _grade_open_answer(question_text: str, correct_answer: str, student_answer: str, max_points: float) -> dict:
    prompt = (
        "Eres un asistente pedagógico experto. Evalúa la respuesta del estudiante comparándola con la respuesta correcta esperada.\n"
        f"Pregunta: {question_text}\n"
        f"Respuesta Correcta/Idea Esperada: {correct_answer}\n"
        f"Respuesta del Estudiante: {student_answer}\n\n"
        f"Asigna un puntaje de 0 a {max_points} (puede ser decimal) basándote en qué tan bien la respuesta captura la idea esperada.\n"
        "Devuelve un JSON con: {'score': float, 'feedback': str}."
    )
    try:
        response = _call_gemini(prompt)
        data = json.loads(_sanitize_response_text(response))
        score = float(data.get("score", 0))
        # Ensure score does not exceed max_points
        return {"score": min(score, max_points), "feedback": data.get("feedback", "")}
    except Exception:
        return {"score": 0.0, "feedback": "Error al evaluar automáticamente."}

@router.post(
    "/submit",
    response_model=SubmissionResponse,
    summary="Enviar respuestas de evaluación",
    description="Recibe las respuestas de un estudiante, las califica (automática o IA) y guarda los resultados.",
)
def submit_evaluation(payload: SubmissionRequest, db: Session = Depends(get_db)):
    total_score = 0.0
    detalles = []
    
    estudiante = db.query(models.Estudiante).filter(models.Estudiante.estudiante_id == payload.estudiante_id).first()
    if not estudiante:
        raise HTTPException(status_code=404, detail="Estudiante no encontrado")

    if not payload.respuestas:
        return SubmissionResponse(score_total=0, feedback_general="Sin respuestas", detalles=[])

    # Determine Quiz ID and Total Questions to calculate weight
    # Assuming all answers belong to the same quiz. Take the first one.
    first_q_id = payload.respuestas[0].pregunta_id
    first_q = db.query(models.Pregunta).filter(models.Pregunta.pregunta_id == first_q_id).first()
    if not first_q:
        raise HTTPException(status_code=404, detail="Pregunta no encontrada")
    
    quiz_id = first_q.quiz_id
    total_questions = db.query(func.count(models.Pregunta.pregunta_id)).filter(models.Pregunta.quiz_id == quiz_id).scalar() or 1
    
    points_per_question = 20.0 / total_questions

    for ans in payload.respuestas:
        pregunta = db.query(models.Pregunta).filter(models.Pregunta.pregunta_id == ans.pregunta_id).first()
        if not pregunta:
            continue

        score = 0.0
        feedback = ""
        qualitative = models.NivelLogroCualitativoEnum.C

        if pregunta.tipo_pregunta == models.TipoPreguntaEnum.MULTIPLE_OPCION:
            # Extract letter from student answer (e.g. "A) ...")
            student_letter = ans.respuesta.strip()[0].upper() if ans.respuesta else ""
            correct_letter = pregunta.respuesta_correcta.strip()[0].upper() if pregunta.respuesta_correcta else ""
            
            if student_letter == correct_letter:
                score = points_per_question
                feedback = "Correcto"
            else:
                score = 0.0
                feedback = f"Incorrecto. La respuesta correcta era {correct_letter}."
        else:
            # Open question
            grading = _grade_open_answer(pregunta.texto_pregunta, pregunta.respuesta_correcta, ans.respuesta, max_points=points_per_question)
            score = grading["score"]
            feedback = grading["feedback"]

        # Calculate percentage for this specific question to assign qualitative level
        percentage = (score / points_per_question) * 100 if points_per_question > 0 else 0
        qualitative = _map_percentage_to_qualitative(percentage)
        
        total_score += score

        # Save response
        respuesta_db = models.RespuestaEstudiante(
            pregunta_id=pregunta.pregunta_id,
            estudiante_id=payload.estudiante_id,
            respuesta_dada=ans.respuesta,
            es_correcta_ia=(score >= (points_per_question * 0.6)), # Considered correct if >= 60%
            feedback_ia=feedback,
            nivel_logro_cualitativo=qualitative,
            fecha_respuesta=datetime.utcnow()
        )
        db.add(respuesta_db)
        
        detalles.append({
            "pregunta_id": pregunta.pregunta_id,
            "score": round(score, 2),
            "qualitative": qualitative,
            "feedback": feedback
        })

    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        _raise_internal_error("Error guardando respuestas", exc)

    return SubmissionResponse(
        score_total=round(total_score, 2),
        feedback_general=f"Puntaje Total: {total_score:.2f}/20",
        detalles=detalles
    )

@router.patch(
    "/grades/{respuesta_id}",
    summary="Corregir nota (Profesor)",
    description="Permite a un profesor sobrescribir la calificación cualitativa y feedback de una respuesta.",
)
def override_grade(respuesta_id: int, payload: GradeOverrideRequest, db: Session = Depends(get_db)):
    respuesta = db.query(models.RespuestaEstudiante).filter(models.RespuestaEstudiante.respuesta_id == respuesta_id).first()
    if not respuesta:
        raise HTTPException(status_code=404, detail="Respuesta no encontrada")

    # Validate enum
    try:
        new_level = models.NivelLogroCualitativoEnum(payload.nivel_logro)
    except ValueError:
        raise HTTPException(status_code=400, detail="Nivel de logro inválido (AD, A, B, C)")

    respuesta.nivel_logro_cualitativo = new_level
    if payload.feedback:
        respuesta.feedback_ia = payload.feedback
    
    db.commit()
    return {"status": "updated", "new_level": new_level}

@router.delete(
    "/submissions/{evaluacion_id}",
    status_code=204,
    summary="Eliminar envíos de evaluación",
    description="Elimina todos los envíos (respuestas) de estudiantes para una evaluación específica. Opcionalmente, filtra por estudiante."
)
def delete_submissions(
    evaluacion_id: int, 
    estudiante_id: Optional[int] = Query(None, description="ID del estudiante (opcional, si se omite elimina todos los envíos)"),
    db: Session = Depends(get_db)
):
    # Verify quiz exists
    quiz = db.query(models.Quiz).filter(models.Quiz.evaluacion_id == evaluacion_id).first()
    if not quiz:
        raise HTTPException(status_code=404, detail="Evaluación no encontrada")
    
    # Get all question IDs for this quiz
    question_ids = [
        q.pregunta_id 
        for q in db.query(models.Pregunta.pregunta_id).filter(models.Pregunta.quiz_id == evaluacion_id).all()
    ]
    
    if not question_ids:
        return None
    
    try:
        # Build query to delete responses
        query = db.query(models.RespuestaEstudiante).filter(
            models.RespuestaEstudiante.pregunta_id.in_(question_ids)
        )
        
        # Filter by student if provided
        if estudiante_id is not None:
            query = query.filter(models.RespuestaEstudiante.estudiante_id == estudiante_id)
        
        query.delete(synchronize_session=False)
        db.commit()
    except Exception as exc:
        db.rollback()
        _raise_internal_error("Error eliminando envíos", exc)
    
    return None

class StudentAnswerDetail(BaseModel):
    pregunta_id: int
    enunciado: str
    tipo_pregunta: str
    respuesta_dada: str
    respuesta_correcta: Optional[str]
    es_correcta_ia: Optional[bool]
    score: float # Approximate or calculated
    feedback_ia: Optional[str]
    nivel_logro: str

class StudentSubmissionResponse(BaseModel):
    evaluacion_id: int
    titulo_evaluacion: str
    fecha_envio: datetime
    respuestas: List[StudentAnswerDetail]

@router.get(
    "/submissions/student/{estudiante_id}/details",
    response_model=List[StudentSubmissionResponse],
    summary="Obtener detalle de respuestas de estudiante",
    description="Retorna el detalle de las respuestas de un estudiante, opcionalmente filtrado por evaluación."
)
def get_student_submission_details(
    estudiante_id: int, 
    evaluacion_id: Optional[int] = Query(None, description="Filtrar por ID de evaluación"),
    db: Session = Depends(get_db)
):
    # Base query
    query = (
        db.query(models.RespuestaEstudiante, models.Pregunta, models.Quiz)
        .join(models.Pregunta, models.Pregunta.pregunta_id == models.RespuestaEstudiante.pregunta_id)
        .join(models.Quiz, models.Quiz.evaluacion_id == models.Pregunta.quiz_id)
        .filter(models.RespuestaEstudiante.estudiante_id == estudiante_id)
    )
    
    if evaluacion_id:
        query = query.filter(models.Quiz.evaluacion_id == evaluacion_id)
        
    results = query.all()
    
    if not results:
        return []
        
    # Group by Quiz
    grouped = {}
    for ans, preg, quiz in results:
        qid = quiz.evaluacion_id
        if qid not in grouped:
            grouped[qid] = {
                "quiz": quiz,
                "answers": [],
                "latest_date": ans.fecha_respuesta
            }
        grouped[qid]["answers"].append((ans, preg))
        if ans.fecha_respuesta > grouped[qid]["latest_date"]:
            grouped[qid]["latest_date"] = ans.fecha_respuesta
            
    response = []
    for qid, data in grouped.items():
        quiz = data["quiz"]
        answers_list = []
        
        # Calculate weight for score approximation
        total_questions = db.query(func.count(models.Pregunta.pregunta_id)).filter(models.Pregunta.quiz_id == qid).scalar() or 1
        points_per_q = 20.0 / total_questions

        for ans, preg in data["answers"]:
            # Approximate score based on qualitative level
            val = ans.nivel_logro_cualitativo
            factor = 0.0
            if val == models.NivelLogroCualitativoEnum.AD: factor = 1.0
            elif val == models.NivelLogroCualitativoEnum.A: factor = 0.8
            elif val == models.NivelLogroCualitativoEnum.B: factor = 0.65
            elif val == models.NivelLogroCualitativoEnum.C: factor = 0.3
            
            score = points_per_q * factor
            
            answers_list.append(StudentAnswerDetail(
                pregunta_id=preg.pregunta_id,
                enunciado=preg.texto_pregunta,
                tipo_pregunta=preg.tipo_pregunta.value if hasattr(preg.tipo_pregunta, "value") else str(preg.tipo_pregunta),
                respuesta_dada=ans.respuesta_dada,
                respuesta_correcta=preg.respuesta_correcta,
                es_correcta_ia=ans.es_correcta_ia,
                score=round(score, 2),
                feedback_ia=ans.feedback_ia,
                nivel_logro=ans.nivel_logro_cualitativo.value if hasattr(ans.nivel_logro_cualitativo, "value") else str(ans.nivel_logro_cualitativo)
            ))
            
        response.append(StudentSubmissionResponse(
            evaluacion_id=qid,
            titulo_evaluacion=quiz.titulo,
            fecha_envio=data["latest_date"],
            respuestas=answers_list
        ))
        
    return response

def _calculate_classroom_metrics(db: Session, aula_id: int) -> dict:
    """Helper to calculate average score and participation for a specific classroom."""
    # Total students in aula
    total_students = db.query(func.count(models.Estudiante.estudiante_id)).filter(models.Estudiante.aula_id == aula_id).scalar() or 0
    
    # Quizzes in this aula
    quiz_ids = [r[0] for r in db.query(models.Quiz.evaluacion_id).filter(models.Quiz.aula_id == aula_id).all()]
    
    if not quiz_ids:
        return {"promedio": 0.0, "participacion": 0.0}

    # Participating students
    participating = db.query(func.count(func.distinct(models.RespuestaEstudiante.estudiante_id)))\
        .join(models.Pregunta)\
        .filter(models.Pregunta.quiz_id.in_(quiz_ids))\
        .scalar() or 0
        
    participation_rate = (participating / total_students * 100) if total_students > 0 else 0

    # Average Score
    grades = db.query(models.RespuestaEstudiante.nivel_logro_cualitativo)\
        .join(models.Pregunta)\
        .filter(models.Pregunta.quiz_id.in_(quiz_ids))\
        .all()
    
    total_points = 0
    count_grades = 0
    for g in grades:
        val = g[0]
        if val == models.NivelLogroCualitativoEnum.AD: total_points += 19
        elif val == models.NivelLogroCualitativoEnum.A: total_points += 16
        elif val == models.NivelLogroCualitativoEnum.B: total_points += 13
        elif val == models.NivelLogroCualitativoEnum.C: total_points += 5
        count_grades += 1
    
    avg_score_20 = (total_points / count_grades) if count_grades > 0 else 0
    
    return {"promedio": round(avg_score_20, 1), "participacion": round(participation_rate, 1)}

@router.get(
    "/dashboard/metrics",
    response_model=DashboardMetricsResponse,
    summary="Obtener métricas del dashboard",
    description="Devuelve métricas de rendimiento y participación, globales o filtradas por aula.",
)
def get_metrics(profesor_id: int, aula_id: Optional[int] = None, db: Session = Depends(get_db)):
    # 1. Total Students (Global or Filtered)
    q_students = db.query(func.count(models.Estudiante.estudiante_id)).join(models.Aula).filter(models.Aula.profesor_id == profesor_id)
    if aula_id:
        q_students = q_students.filter(models.Aula.aula_id == aula_id)
    total_students = q_students.scalar() or 0

    # 2. Active Evaluations
    q_evals = db.query(func.count(models.Quiz.evaluacion_id)).filter(models.Quiz.profesor_id == profesor_id)
    if aula_id:
        q_evals = q_evals.filter(models.Quiz.aula_id == aula_id)
    active_evals = q_evals.scalar() or 0

    # 3. Global Metrics (Average & Participation)
    # If aula_id is present, these are specific to that aula. If not, they are global.
    # We reuse the helper but logic might slightly differ for "Global" if we want average of averages or pooled average.
    # For simplicity, we'll calculate pooled average for the requested scope.
    
    # Identify scope of quizzes
    q_quizzes = db.query(models.Quiz.evaluacion_id).filter(models.Quiz.profesor_id == profesor_id)
    if aula_id:
        q_quizzes = q_quizzes.filter(models.Quiz.aula_id == aula_id)
    quiz_ids = [r[0] for r in q_quizzes.all()]

    avg_accuracy_percent = 0.0
    participation_rate = 0.0

    if quiz_ids:
        # Participation
        q_participating = db.query(func.count(func.distinct(models.RespuestaEstudiante.estudiante_id)))\
            .join(models.Pregunta)\
            .filter(models.Pregunta.quiz_id.in_(quiz_ids))
        participating_students = q_participating.scalar() or 0
        participation_rate = (participating_students / total_students * 100) if total_students > 0 else 0

        # Average Score
        grades = db.query(models.RespuestaEstudiante.nivel_logro_cualitativo)\
            .join(models.Pregunta)\
            .filter(models.Pregunta.quiz_id.in_(quiz_ids))\
            .all()
        
        total_points = 0
        count_grades = 0
        for g in grades:
            val = g[0]
            if val == models.NivelLogroCualitativoEnum.AD: total_points += 19
            elif val == models.NivelLogroCualitativoEnum.A: total_points += 16
            elif val == models.NivelLogroCualitativoEnum.B: total_points += 13
            elif val == models.NivelLogroCualitativoEnum.C: total_points += 5
            count_grades += 1
        
        avg_score_20 = (total_points / count_grades) if count_grades > 0 else 0
        avg_accuracy_percent = (avg_score_20 / 20) * 100

    # 4. Breakdown by Classroom (Desglose)
    # Fetch all classrooms for this professor
    aulas = db.query(models.Aula).filter(models.Aula.profesor_id == profesor_id).all()
    desglose = []
    for aula in aulas:
        metrics = _calculate_classroom_metrics(db, aula.aula_id)
        desglose.append(AulaMetrics(
            aula_id=aula.aula_id,
            nombre=f"{aula.nombre_aula} {aula.grado_seccion}",
            promedio=metrics["promedio"],
            participacion=metrics["participacion"]
        ))

    return DashboardMetricsResponse(
        promedio_general=round(avg_accuracy_percent, 1),
        tasa_participacion=round(participation_rate, 1),
        total_estudiantes=total_students,
        evaluaciones_activas=active_evals,
        resumen_general={
            "promedio_aciertos": round(avg_accuracy_percent, 1),
            "mejora": 12, 
            "participacion": round(participation_rate, 1)
        },
        desglose_aulas=desglose
    )
