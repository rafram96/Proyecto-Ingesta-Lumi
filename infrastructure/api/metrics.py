from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from infrastructure.database import models
from infrastructure.database.database import get_db

router = APIRouter(prefix="/grupo3-rag/evaluations", tags=["Metrics"])

# --- Evaluation History Endpoints ---

class EvaluationHistoryItem(BaseModel):
    evaluacion_id: int
    titulo: str
    fecha_creacion: datetime
    fecha_respuesta: Optional[datetime]
    puntaje_promedio: float
    nivel_logro: Optional[str]
    total_preguntas: int
    preguntas_respondidas: int

class StudentHistoryResponse(BaseModel):
    estudiante_id: int
    nombre_estudiante: str
    total_evaluaciones: int
    evaluaciones: List[EvaluationHistoryItem]

class ClassroomHistoryResponse(BaseModel):
    aula_id: int
    nombre_aula: str
    total_evaluaciones: int
    promedio_participacion: float
    evaluaciones: List[dict]

class EvaluationDetailResponse(BaseModel):
    evaluacion_id: int
    titulo: str
    fecha_creacion: datetime
    total_estudiantes: int
    estudiantes_participantes: int
    puntaje_promedio: float
    respuestas_por_estudiante: List[dict]

@router.get(
    "/history/student/{estudiante_id}",
    response_model=StudentHistoryResponse,
    summary="Historial de evaluaciones por alumno",
    description="Retorna todas las evaluaciones completadas por un estudiante específico.",
)
def get_student_history(
    estudiante_id: int,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db)
):
    # Verify student exists
    estudiante = db.query(models.Estudiante).join(models.Usuario).filter(
        models.Estudiante.estudiante_id == estudiante_id
    ).first()
    if not estudiante:
        raise HTTPException(status_code=404, detail="Estudiante no encontrado")
    
    # Get all quizzes for student's classroom
    quiz_ids = [r[0] for r in db.query(models.Quiz.evaluacion_id).filter(
        models.Quiz.aula_id == estudiante.aula_id
    ).all()]
    
    if not quiz_ids:
        return StudentHistoryResponse(
            estudiante_id=estudiante_id,
            nombre_estudiante=estudiante.usuario.nombre_completo,
            total_evaluaciones=0,
            evaluaciones=[]
        )
    
    # Get student's responses grouped by quiz
    evaluaciones = []
    for quiz_id in quiz_ids:
        quiz = db.query(models.Quiz).filter(models.Quiz.evaluacion_id == quiz_id).first()
        
        # Get all questions for this quiz
        preguntas = db.query(models.Pregunta).filter(models.Pregunta.quiz_id == quiz_id).all()
        total_preguntas = len(preguntas)
        
        # Get student's responses for this quiz
        respuestas = db.query(models.RespuestaEstudiante).join(models.Pregunta).filter(
            models.Pregunta.quiz_id == quiz_id,
            models.RespuestaEstudiante.estudiante_id == estudiante_id
        ).all()
        
        if not respuestas:
            continue
        
        # Calculate average score
        total_points = 0
        for r in respuestas:
            if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
                total_points += 19
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
                total_points += 16
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
                total_points += 13
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
                total_points += 5
        
        puntaje_promedio = (total_points / len(respuestas)) if respuestas else 0
        
        # Get most recent response date
        fecha_respuesta = max([r.fecha_respuesta for r in respuestas]) if respuestas else None
        
        # Determine overall achievement level
        nivel_logro = None
        if puntaje_promedio >= 18:
            nivel_logro = "AD"
        elif puntaje_promedio >= 15:
            nivel_logro = "A"
        elif puntaje_promedio >= 12:
            nivel_logro = "B"
        else:
            nivel_logro = "C"
        
        evaluaciones.append(EvaluationHistoryItem(
            evaluacion_id=quiz.evaluacion_id,
            titulo=quiz.titulo,
            fecha_creacion=quiz.fecha_creacion,
            fecha_respuesta=fecha_respuesta,
            puntaje_promedio=round(puntaje_promedio, 1),
            nivel_logro=nivel_logro,
            total_preguntas=total_preguntas,
            preguntas_respondidas=len(respuestas)
        ))
    
    # Sort by date (most recent first)
    evaluaciones.sort(key=lambda x: x.fecha_respuesta or x.fecha_creacion, reverse=True)
    
    # Apply pagination
    paginated = evaluaciones[offset:offset + limit]
    
    return StudentHistoryResponse(
        estudiante_id=estudiante_id,
        nombre_estudiante=estudiante.usuario.nombre_completo,
        total_evaluaciones=len(evaluaciones),
        evaluaciones=paginated
    )

@router.get(
    "/history/classroom/{aula_id}",
    response_model=ClassroomHistoryResponse,
    summary="Historial de evaluaciones por clase",
    description="Retorna todas las evaluaciones para una clase específica con estadísticas de participación.",
)
def get_classroom_history(
    aula_id: int,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db)
):
    # Verify classroom exists
    aula = db.query(models.Aula).filter(models.Aula.aula_id == aula_id).first()
    if not aula:
        raise HTTPException(status_code=404, detail="Aula no encontrada")
    
    # Get total students in classroom
    total_estudiantes = db.query(func.count(models.Estudiante.estudiante_id)).filter(
        models.Estudiante.aula_id == aula_id
    ).scalar() or 0
    
    # Get all quizzes for this classroom
    quizzes = db.query(models.Quiz).filter(
        models.Quiz.aula_id == aula_id
    ).order_by(models.Quiz.fecha_creacion.desc()).offset(offset).limit(limit).all()
    
    evaluaciones = []
    total_participacion = 0
    
    for quiz in quizzes:
        # Get unique students who participated
        estudiantes_participantes = db.query(func.count(func.distinct(models.RespuestaEstudiante.estudiante_id)))\
            .join(models.Pregunta)\
            .filter(models.Pregunta.quiz_id == quiz.evaluacion_id)\
            .scalar() or 0
        
        participacion = (estudiantes_participantes / total_estudiantes * 100) if total_estudiantes > 0 else 0
        total_participacion += participacion
        
        # Calculate average score
        respuestas = db.query(models.RespuestaEstudiante).join(models.Pregunta).filter(
            models.Pregunta.quiz_id == quiz.evaluacion_id
        ).all()
        
        total_points = 0
        for r in respuestas:
            if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
                total_points += 19
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
                total_points += 16
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
                total_points += 13
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
                total_points += 5
        
        puntaje_promedio = (total_points / len(respuestas)) if respuestas else 0
        
        evaluaciones.append({
            "evaluacion_id": quiz.evaluacion_id,
            "titulo": quiz.titulo,
            "fecha_creacion": quiz.fecha_creacion,
            "estudiantes_participantes": estudiantes_participantes,
            "total_estudiantes": total_estudiantes,
            "participacion_porcentaje": round(participacion, 1),
            "puntaje_promedio": round(puntaje_promedio, 1)
        })
    
    promedio_participacion = (total_participacion / len(evaluaciones)) if evaluaciones else 0
    
    total_quizzes = db.query(func.count(models.Quiz.evaluacion_id)).filter(
        models.Quiz.aula_id == aula_id
    ).scalar() or 0
    
    return ClassroomHistoryResponse(
        aula_id=aula_id,
        nombre_aula=f"{aula.nombre_aula} {aula.grado_seccion}",
        total_evaluaciones=total_quizzes,
        promedio_participacion=round(promedio_participacion, 1),
        evaluaciones=evaluaciones
    )

@router.get(
    "/history/evaluation/{evaluacion_id}",
    response_model=EvaluationDetailResponse,
    summary="Historial detallado de una evaluación",
    description="Retorna resultados detallados para una evaluación específica con todas las respuestas de estudiantes.",
)
def get_evaluation_history(
    evaluacion_id: int,
    db: Session = Depends(get_db)
):
    # Verify quiz exists
    quiz = db.query(models.Quiz).filter(models.Quiz.evaluacion_id == evaluacion_id).first()
    if not quiz:
        raise HTTPException(status_code=404, detail="Evaluación no encontrada")
    
    # Get total students in classroom
    total_estudiantes = db.query(func.count(models.Estudiante.estudiante_id)).filter(
        models.Estudiante.aula_id == quiz.aula_id
    ).scalar() or 0
    
    # Get unique students who participated
    estudiantes_participantes = db.query(func.count(func.distinct(models.RespuestaEstudiante.estudiante_id)))\
        .join(models.Pregunta)\
        .filter(models.Pregunta.quiz_id == evaluacion_id)\
        .scalar() or 0
    
    # Get all student responses grouped by student
    estudiantes_ids = db.query(func.distinct(models.RespuestaEstudiante.estudiante_id))\
        .join(models.Pregunta)\
        .filter(models.Pregunta.quiz_id == evaluacion_id)\
        .all()
    
    respuestas_por_estudiante = []
    total_points_all = 0
    total_responses = 0
    
    for (est_id,) in estudiantes_ids:
        estudiante = db.query(models.Estudiante).join(models.Usuario).filter(
            models.Estudiante.estudiante_id == est_id
        ).first()
        
        respuestas = db.query(models.RespuestaEstudiante).join(models.Pregunta).filter(
            models.Pregunta.quiz_id == evaluacion_id,
            models.RespuestaEstudiante.estudiante_id == est_id
        ).all()
        
        total_points = 0
        for r in respuestas:
            if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
                total_points += 19
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
                total_points += 16
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
                total_points += 13
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
                total_points += 5
        
        puntaje_promedio = (total_points / len(respuestas)) if respuestas else 0
        total_points_all += total_points
        total_responses += len(respuestas)
        
        # Determine achievement level
        if puntaje_promedio >= 18:
            nivel_logro = "AD"
        elif puntaje_promedio >= 15:
            nivel_logro = "A"
        elif puntaje_promedio >= 12:
            nivel_logro = "B"
        else:
            nivel_logro = "C"
        
        respuestas_por_estudiante.append({
            "estudiante_id": est_id,
            "nombre": estudiante.usuario.nombre_completo,
            "puntaje_promedio": round(puntaje_promedio, 1),
            "nivel_logro": nivel_logro,
            "preguntas_respondidas": len(respuestas)
        })
    
    puntaje_promedio_general = (total_points_all / total_responses) if total_responses > 0 else 0
    
    return EvaluationDetailResponse(
        evaluacion_id=evaluacion_id,
        titulo=quiz.titulo,
        fecha_creacion=quiz.fecha_creacion,
        total_estudiantes=total_estudiantes,
        estudiantes_participantes=estudiantes_participantes,
        puntaje_promedio=round(puntaje_promedio_general, 1),
        respuestas_por_estudiante=respuestas_por_estudiante
    )


# --- Metrics Endpoints ---

class EvaluationMetricsResponse(BaseModel):
    evaluacion_id: int
    titulo: str
    puntaje_promedio: float
    tasa_completacion: float
    distribucion_niveles: dict
    analisis_preguntas: List[dict]

class ClassroomMetricsResponse(BaseModel):
    aula_id: int
    nombre_aula: str
    puntaje_promedio_general: float
    total_evaluaciones: int
    desglose_por_nivel_comprension: dict
    tendencia_participacion: List[dict]

class StudentMetricsResponse(BaseModel):
    estudiante_id: int
    nombre_estudiante: str
    puntaje_promedio_general: float
    total_evaluaciones_completadas: int
    fortalezas_debilidades: dict
    comparacion_con_aula: dict
    progreso_temporal: List[dict]

@router.get(
    "/metrics/evaluation/{evaluacion_id}",
    response_model=EvaluationMetricsResponse,
    summary="Métricas de una evaluación",
    description="Calcula métricas detalladas para una evaluación específica.",
)
def get_evaluation_metrics(
    evaluacion_id: int,
    db: Session = Depends(get_db)
):
    # Verify quiz exists
    quiz = db.query(models.Quiz).filter(models.Quiz.evaluacion_id == evaluacion_id).first()
    if not quiz:
        raise HTTPException(status_code=404, detail="Evaluación no encontrada")
    
    # Get total students in classroom
    total_estudiantes = db.query(func.count(models.Estudiante.estudiante_id)).filter(
        models.Estudiante.aula_id == quiz.aula_id
    ).scalar() or 0
    
    # Get participating students
    estudiantes_participantes = db.query(func.count(func.distinct(models.RespuestaEstudiante.estudiante_id)))\
        .join(models.Pregunta)\
        .filter(models.Pregunta.quiz_id == evaluacion_id)\
        .scalar() or 0
    
    tasa_completacion = (estudiantes_participantes / total_estudiantes * 100) if total_estudiantes > 0 else 0
    
    # Get all responses
    respuestas = db.query(models.RespuestaEstudiante).join(models.Pregunta).filter(
        models.Pregunta.quiz_id == evaluacion_id
    ).all()
    
    # Calculate average score
    total_points = 0
    distribucion = {"AD": 0, "A": 0, "B": 0, "C": 0}
    
    for r in respuestas:
        nivel = r.nivel_logro_cualitativo
        if nivel:
            distribucion[nivel.value] += 1
        
        if nivel == models.NivelLogroCualitativoEnum.AD:
            total_points += 19
        elif nivel == models.NivelLogroCualitativoEnum.A:
            total_points += 16
        elif nivel == models.NivelLogroCualitativoEnum.B:
            total_points += 13
        elif nivel == models.NivelLogroCualitativoEnum.C:
            total_points += 5
    
    puntaje_promedio = (total_points / len(respuestas)) if respuestas else 0
    
    # Analyze questions
    preguntas = db.query(models.Pregunta).filter(models.Pregunta.quiz_id == evaluacion_id).all()
    analisis_preguntas = []
    
    for pregunta in preguntas:
        respuestas_pregunta = db.query(models.RespuestaEstudiante).filter(
            models.RespuestaEstudiante.pregunta_id == pregunta.pregunta_id
        ).all()
        
        if pregunta.tipo_pregunta == models.TipoPreguntaEnum.MULTIPLE_OPCION:
            correctas = sum(1 for r in respuestas_pregunta if r.es_correcta_ia)
            porcentaje_correcto = (correctas / len(respuestas_pregunta) * 100) if respuestas_pregunta else 0
        else:
            # For open questions, consider scores >= 12 as correct
            correctas = sum(1 for r in respuestas_pregunta if r.nivel_logro_cualitativo in [
                models.NivelLogroCualitativoEnum.A, models.NivelLogroCualitativoEnum.AD
            ])
            porcentaje_correcto = (correctas / len(respuestas_pregunta) * 100) if respuestas_pregunta else 0
        
        analisis_preguntas.append({
            "pregunta_id": pregunta.pregunta_id,
            "texto": pregunta.texto_pregunta[:100] + "..." if len(pregunta.texto_pregunta) > 100 else pregunta.texto_pregunta,
            "tipo": pregunta.tipo_pregunta.value,
            "nivel_comprension": pregunta.nivel_comprension.value,
            "total_respuestas": len(respuestas_pregunta),
            "porcentaje_correcto": round(porcentaje_correcto, 1)
        })
    
    return EvaluationMetricsResponse(
        evaluacion_id=evaluacion_id,
        titulo=quiz.titulo,
        puntaje_promedio=round(puntaje_promedio, 1),
        tasa_completacion=round(tasa_completacion, 1),
        distribucion_niveles=distribucion,
        analisis_preguntas=analisis_preguntas
    )

@router.get(
    "/metrics/classroom/{aula_id}",
    response_model=ClassroomMetricsResponse,
    summary="Métricas de una clase",
    description="Calcula métricas de rendimiento para una clase específica.",
)
def get_classroom_metrics(
    aula_id: int,
    db: Session = Depends(get_db)
):
    # Verify classroom exists
    aula = db.query(models.Aula).filter(models.Aula.aula_id == aula_id).first()
    if not aula:
        raise HTTPException(status_code=404, detail="Aula no encontrada")
    
    # Get all quizzes for this classroom
    quiz_ids = [r[0] for r in db.query(models.Quiz.evaluacion_id).filter(
        models.Quiz.aula_id == aula_id
    ).all()]
    
    if not quiz_ids:
        return ClassroomMetricsResponse(
            aula_id=aula_id,
            nombre_aula=f"{aula.nombre_aula} {aula.grado_seccion}",
            puntaje_promedio_general=0.0,
            total_evaluaciones=0,
            desglose_por_nivel_comprension={},
            tendencia_participacion=[]
        )
    
    # Get all responses for this classroom
    respuestas = db.query(models.RespuestaEstudiante, models.Pregunta).join(models.Pregunta).filter(
        models.Pregunta.quiz_id.in_(quiz_ids)
    ).all()
    
    # Calculate average score
    total_points = 0
    for r, _ in respuestas:
        if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
            total_points += 19
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
            total_points += 16
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
            total_points += 13
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
            total_points += 5
    
    puntaje_promedio = (total_points / len(respuestas)) if respuestas else 0
    
    # Breakdown by comprehension level
    desglose = {"Literal": [], "Inferencial": [], "Critico": []}
    
    for r, p in respuestas:
        nivel = p.nivel_comprension.value
        if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
            desglose[nivel].append(19)
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
            desglose[nivel].append(16)
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
            desglose[nivel].append(13)
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
            desglose[nivel].append(5)
    
    desglose_promedio = {
        nivel: round(sum(scores) / len(scores), 1) if scores else 0
        for nivel, scores in desglose.items()
    }
    
    # Participation trends
    total_estudiantes = db.query(func.count(models.Estudiante.estudiante_id)).filter(
        models.Estudiante.aula_id == aula_id
    ).scalar() or 0
    
    tendencia = []
    quizzes = db.query(models.Quiz).filter(models.Quiz.aula_id == aula_id).order_by(models.Quiz.fecha_creacion).all()
    
    for quiz in quizzes:
        participantes = db.query(func.count(func.distinct(models.RespuestaEstudiante.estudiante_id)))\
            .join(models.Pregunta)\
            .filter(models.Pregunta.quiz_id == quiz.evaluacion_id)\
            .scalar() or 0
        
        participacion = (participantes / total_estudiantes * 100) if total_estudiantes > 0 else 0
        
        tendencia.append({
            "evaluacion_id": quiz.evaluacion_id,
            "titulo": quiz.titulo,
            "fecha": quiz.fecha_creacion,
            "participacion_porcentaje": round(participacion, 1)
        })
    
    return ClassroomMetricsResponse(
        aula_id=aula_id,
        nombre_aula=f"{aula.nombre_aula} {aula.grado_seccion}",
        puntaje_promedio_general=round(puntaje_promedio, 1),
        total_evaluaciones=len(quiz_ids),
        desglose_por_nivel_comprension=desglose_promedio,
        tendencia_participacion=tendencia
    )

@router.get(
    "/metrics/student/{estudiante_id}",
    response_model=StudentMetricsResponse,
    summary="Métricas de un estudiante",
    description="Calcula métricas de rendimiento para un estudiante específico.",
)
def get_student_metrics(
    estudiante_id: int,
    db: Session = Depends(get_db)
):
    # Verify student exists
    estudiante = db.query(models.Estudiante).join(models.Usuario).filter(
        models.Estudiante.estudiante_id == estudiante_id
    ).first()
    if not estudiante:
        raise HTTPException(status_code=404, detail="Estudiante no encontrado")
    
    # Get all quizzes for student's classroom
    quiz_ids = [r[0] for r in db.query(models.Quiz.evaluacion_id).filter(
        models.Quiz.aula_id == estudiante.aula_id
    ).all()]
    
    if not quiz_ids:
        return StudentMetricsResponse(
            estudiante_id=estudiante_id,
            nombre_estudiante=estudiante.usuario.nombre_completo,
            puntaje_promedio_general=0.0,
            total_evaluaciones_completadas=0,
            fortalezas_debilidades={},
            comparacion_con_aula={},
            progreso_temporal=[]
        )
    
    # Get student's responses
    respuestas = db.query(models.RespuestaEstudiante, models.Pregunta).join(models.Pregunta).filter(
        models.Pregunta.quiz_id.in_(quiz_ids),
        models.RespuestaEstudiante.estudiante_id == estudiante_id
    ).all()
    
    # Calculate average score
    total_points = 0
    for r, _ in respuestas:
        if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
            total_points += 19
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
            total_points += 16
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
            total_points += 13
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
            total_points += 5
    
    puntaje_promedio_estudiante = (total_points / len(respuestas)) if respuestas else 0
    
    # Count completed evaluations
    evaluaciones_completadas = db.query(func.count(func.distinct(models.Pregunta.quiz_id)))\
        .join(models.RespuestaEstudiante)\
        .filter(
            models.Pregunta.quiz_id.in_(quiz_ids),
            models.RespuestaEstudiante.estudiante_id == estudiante_id
        ).scalar() or 0
    
    # Strengths and weaknesses by comprehension level
    desglose = {"Literal": [], "Inferencial": [], "Critico": []}
    
    for r, p in respuestas:
        nivel = p.nivel_comprension.value
        if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
            desglose[nivel].append(19)
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
            desglose[nivel].append(16)
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
            desglose[nivel].append(13)
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
            desglose[nivel].append(5)
    
    fortalezas_debilidades = {
        nivel: {
            "promedio": round(sum(scores) / len(scores), 1) if scores else 0,
            "total_preguntas": len(scores)
        }
        for nivel, scores in desglose.items()
    }
    
    # Compare with classroom average
    all_classroom_responses = db.query(models.RespuestaEstudiante).join(models.Pregunta).join(
        models.Estudiante
    ).filter(
        models.Pregunta.quiz_id.in_(quiz_ids),
        models.Estudiante.aula_id == estudiante.aula_id
    ).all()
    
    total_points_aula = 0
    for r in all_classroom_responses:
        if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
            total_points_aula += 19
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
            total_points_aula += 16
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
            total_points_aula += 13
        elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
            total_points_aula += 5
    
    puntaje_promedio_aula = (total_points_aula / len(all_classroom_responses)) if all_classroom_responses else 0
    diferencia = puntaje_promedio_estudiante - puntaje_promedio_aula
    
    comparacion_con_aula = {
        "promedio_estudiante": round(puntaje_promedio_estudiante, 1),
        "promedio_aula": round(puntaje_promedio_aula, 1),
        "diferencia": round(diferencia, 1),
        "percentil": "superior" if diferencia > 0 else "inferior" if diferencia < 0 else "igual"
    }
    
    # Temporal progress
    progreso = []
    quizzes = db.query(models.Quiz).filter(models.Quiz.aula_id == estudiante.aula_id).order_by(
        models.Quiz.fecha_creacion
    ).all()
    
    for quiz in quizzes:
        respuestas_quiz = db.query(models.RespuestaEstudiante).join(models.Pregunta).filter(
            models.Pregunta.quiz_id == quiz.evaluacion_id,
            models.RespuestaEstudiante.estudiante_id == estudiante_id
        ).all()
        
        if not respuestas_quiz:
            continue
        
        points = 0
        for r in respuestas_quiz:
            if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
                points += 19
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
                points += 16
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
                points += 13
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
                points += 5
        
        puntaje = (points / len(respuestas_quiz)) if respuestas_quiz else 0
        
        progreso.append({
            "evaluacion_id": quiz.evaluacion_id,
            "titulo": quiz.titulo,
            "fecha": quiz.fecha_creacion,
            "puntaje": round(puntaje, 1)
        })
    
    return StudentMetricsResponse(
        estudiante_id=estudiante_id,
        nombre_estudiante=estudiante.usuario.nombre_completo,
        puntaje_promedio_general=round(puntaje_promedio_estudiante, 1),
        total_evaluaciones_completadas=evaluaciones_completadas,
        fortalezas_debilidades=fortalezas_debilidades,
        comparacion_con_aula=comparacion_con_aula,
        progreso_temporal=progreso
    )


# --- Leaderboard Endpoints ---

class LeaderboardEntry(BaseModel):
    estudiante_id: int
    nombre: str
    aula_nombre: Optional[str]
    puntaje_promedio: float
    total_evaluaciones: int
    posicion: int

class LeaderboardResponse(BaseModel):
    tipo: str
    total_estudiantes: int
    ranking: List[LeaderboardEntry]

@router.get(
    "/leaderboard/global",
    response_model=LeaderboardResponse,
    summary="Leaderboard global",
    description="Mejores estudiantes en todas las clases para un profesor específico.",
)
def get_global_leaderboard(
    profesor_id: int,
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db)
):
    # Verify professor exists
    profesor = db.query(models.Profesor).filter(models.Profesor.profesor_id == profesor_id).first()
    if not profesor:
        raise HTTPException(status_code=404, detail="Profesor no encontrado")
    
    # Get all classrooms for this professor
    aula_ids = [r[0] for r in db.query(models.Aula.aula_id).filter(
        models.Aula.profesor_id == profesor_id
    ).all()]
    
    if not aula_ids:
        return LeaderboardResponse(
            tipo="global",
            total_estudiantes=0,
            ranking=[]
        )
    
    # Get all students in these classrooms
    estudiantes = db.query(models.Estudiante).join(models.Usuario).filter(
        models.Estudiante.aula_id.in_(aula_ids)
    ).all()
    
    # Calculate average score for each student
    estudiantes_scores = []
    
    for estudiante in estudiantes:
        # Get all quizzes for student's classroom
        quiz_ids = [r[0] for r in db.query(models.Quiz.evaluacion_id).filter(
            models.Quiz.aula_id == estudiante.aula_id
        ).all()]
        
        if not quiz_ids:
            continue
        
        # Get student's responses
        respuestas = db.query(models.RespuestaEstudiante).join(models.Pregunta).filter(
            models.Pregunta.quiz_id.in_(quiz_ids),
            models.RespuestaEstudiante.estudiante_id == estudiante.estudiante_id
        ).all()
        
        if not respuestas:
            continue
        
        total_points = 0
        for r in respuestas:
            if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
                total_points += 19
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
                total_points += 16
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
                total_points += 13
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
                total_points += 5
        
        puntaje_promedio = (total_points / len(respuestas)) if respuestas else 0
        
        # Count completed evaluations
        evaluaciones_completadas = db.query(func.count(func.distinct(models.Pregunta.quiz_id)))\
            .join(models.RespuestaEstudiante)\
            .filter(
                models.Pregunta.quiz_id.in_(quiz_ids),
                models.RespuestaEstudiante.estudiante_id == estudiante.estudiante_id
            ).scalar() or 0
        
        aula = db.query(models.Aula).filter(models.Aula.aula_id == estudiante.aula_id).first()
        
        estudiantes_scores.append({
            "estudiante_id": estudiante.estudiante_id,
            "nombre": estudiante.usuario.nombre_completo,
            "aula_nombre": f"{aula.nombre_aula} {aula.grado_seccion}" if aula else None,
            "puntaje_promedio": puntaje_promedio,
            "total_evaluaciones": evaluaciones_completadas
        })
    
    # Sort by score (descending)
    estudiantes_scores.sort(key=lambda x: x["puntaje_promedio"], reverse=True)
    
    # Assign positions and limit
    ranking = []
    for idx, est in enumerate(estudiantes_scores[:limit], start=1):
        ranking.append(LeaderboardEntry(
            estudiante_id=est["estudiante_id"],
            nombre=est["nombre"],
            aula_nombre=est["aula_nombre"],
            puntaje_promedio=round(est["puntaje_promedio"], 1),
            total_evaluaciones=est["total_evaluaciones"],
            posicion=idx
        ))
    
    return LeaderboardResponse(
        tipo="global",
        total_estudiantes=len(estudiantes_scores),
        ranking=ranking
    )

@router.get(
    "/leaderboard/classroom/{aula_id}",
    response_model=LeaderboardResponse,
    summary="Leaderboard por clase",
    description="Mejores estudiantes dentro de una clase específica.",
)
def get_classroom_leaderboard(
    aula_id: int,
    limit: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db)
):
    # Verify classroom exists
    aula = db.query(models.Aula).filter(models.Aula.aula_id == aula_id).first()
    if not aula:
        raise HTTPException(status_code=404, detail="Aula no encontrada")
    
    # Get all students in this classroom
    estudiantes = db.query(models.Estudiante).join(models.Usuario).filter(
        models.Estudiante.aula_id == aula_id
    ).all()
    
    # Get all quizzes for this classroom
    quiz_ids = [r[0] for r in db.query(models.Quiz.evaluacion_id).filter(
        models.Quiz.aula_id == aula_id
    ).all()]
    
    if not quiz_ids:
        return LeaderboardResponse(
            tipo="classroom",
            total_estudiantes=len(estudiantes),
            ranking=[]
        )
    
    # Calculate average score for each student
    estudiantes_scores = []
    
    for estudiante in estudiantes:
        # Get student's responses
        respuestas = db.query(models.RespuestaEstudiante).join(models.Pregunta).filter(
            models.Pregunta.quiz_id.in_(quiz_ids),
            models.RespuestaEstudiante.estudiante_id == estudiante.estudiante_id
        ).all()
        
        if not respuestas:
            continue
        
        total_points = 0
        for r in respuestas:
            if r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.AD:
                total_points += 19
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.A:
                total_points += 16
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.B:
                total_points += 13
            elif r.nivel_logro_cualitativo == models.NivelLogroCualitativoEnum.C:
                total_points += 5
        
        puntaje_promedio = (total_points / len(respuestas)) if respuestas else 0
        
        # Count completed evaluations
        evaluaciones_completadas = db.query(func.count(func.distinct(models.Pregunta.quiz_id)))\
            .join(models.RespuestaEstudiante)\
            .filter(
                models.Pregunta.quiz_id.in_(quiz_ids),
                models.RespuestaEstudiante.estudiante_id == estudiante.estudiante_id
            ).scalar() or 0
        
        estudiantes_scores.append({
            "estudiante_id": estudiante.estudiante_id,
            "nombre": estudiante.usuario.nombre_completo,
            "puntaje_promedio": puntaje_promedio,
            "total_evaluaciones": evaluaciones_completadas
        })
    
    # Sort by score (descending)
    estudiantes_scores.sort(key=lambda x: x["puntaje_promedio"], reverse=True)
    
    # Assign positions and limit
    ranking = []
    for idx, est in enumerate(estudiantes_scores[:limit], start=1):
        ranking.append(LeaderboardEntry(
            estudiante_id=est["estudiante_id"],
            nombre=est["nombre"],
            aula_nombre=None,
            puntaje_promedio=round(est["puntaje_promedio"], 1),
            total_evaluaciones=est["total_evaluaciones"],
            posicion=idx
        ))
    
    return LeaderboardResponse(
        tipo="classroom",
        total_estudiantes=len(estudiantes_scores),
        ranking=ranking
    )
