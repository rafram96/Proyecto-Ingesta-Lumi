import asyncio
import logging
import os
import re
import shutil
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as _np

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from infrastructure.database import models
from infrastructure.database.database import engine, get_db

router = APIRouter(prefix="/grupo3-rag/documents", tags=["Documents"])

DATA_DIR = Path("data/documents")
DATA_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("documents")

_SECTION_PATTERNS = [
    re.compile(r"^(cap[ií]tulo|unidad|sección)\s+[0-9]+(\.[0-9]+)*", re.IGNORECASE),
    re.compile(r"^[0-9]{1,2}(\.[0-9]{1,2})*\s+[A-ZÁÉÍÓÚÑ].+"),
]

AUTO_EMBED_ON_UPLOAD = os.getenv("AUTO_EMBED_ON_UPLOAD", "false").lower() in ("1", "true", "yes")

# Ensure ChunkSection table exists (as before)
try:
    models.ChunkSection.__table__.create(bind=engine, checkfirst=True)
except Exception as exc:  # pragma: no cover
    logger.warning("No se pudo asegurar la tabla chunk_texto_section: %s", exc)


# -----------------------------
# Models / Pydantic
# -----------------------------
class UploadResponse(BaseModel):
    doc_id: str
    chunks: int
    status: str


class EvalRequest(BaseModel):
    query: str
    top_k: int = 3
    use_llm: bool = False
    section: Optional[str]


class EvalHit(BaseModel):
    chunk_id: str
    text: str
    score: float


class EvalResponse(BaseModel):
    doc_id: str
    hits: List[EvalHit]
    evaluation: Optional[str] = None


class SectionSummary(BaseModel):
    name: str
    chunks: int


class ChunkSummary(BaseModel):
    chunk_id: str
    section: str
    text: str


class DocumentChunksResponse(BaseModel):
    doc_id: str
    filename: str
    status: str
    sections: List[SectionSummary]
    chunks: List[ChunkSummary]


# -----------------------------
# Helpers (unchanged names)
# -----------------------------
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


def _document_status(db: Session, documento_id: int) -> str:
    total_chunks = (
        db.query(func.count(models.Chunk.chunk_id))
        .filter(models.Chunk.documento_id == documento_id)
        .scalar()
        or 0
    )
    if total_chunks == 0:
        return "pending_text_extraction"
    pending = (
        db.query(func.count(models.Chunk.chunk_id))
        .filter(models.Chunk.documento_id == documento_id, models.Chunk.embedding.is_(None))
        .scalar()
        or 0
    )
    return "stored" if pending else "embeddings_done"


def _embedding_to_list(value: Optional[List[float]]) -> Optional[List[float]]:
    if value is None:
        return None
    if isinstance(value, list):
        return value
    try:
        return list(value)
    except TypeError:
        return None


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


def _sections_from_rows(rows) -> List[SectionSummary]:
    ordered_sections: List[str] = []
    counts: Dict[str, int] = {}
    for _, section_label in rows:
        section = (section_label or "General").strip() or "General"
        if section not in counts:
            counts[section] = 0
            ordered_sections.append(section)
        counts[section] += 1
    return [SectionSummary(name=sec, chunks=counts.get(sec, 0)) for sec in ordered_sections]


def _store_pdf(documento_id: int, content: bytes) -> Path:
    doc_dir = DATA_DIR / str(documento_id)
    shutil.rmtree(doc_dir, ignore_errors=True)
    doc_dir.mkdir(parents=True, exist_ok=True)
    file_path = doc_dir / "file.pdf"
    file_path.write_bytes(content)
    return file_path


def _reset_document_contents(documento: models.Documento, db: Session) -> None:
    db.query(models.Chunk).filter(models.Chunk.documento_id == documento.documento_id).delete(synchronize_session=False)
    doc_dir = DATA_DIR / str(documento.documento_id)
    shutil.rmtree(doc_dir, ignore_errors=True)


def _raise_internal_error(context: str, exc: Exception) -> None:
    logger.exception("%s: %s", context, exc)
    raise HTTPException(status_code=500, detail=f"{context}. Detalle técnico: {exc}")


def _serialize_document(documento: models.Documento, rows, status: str) -> dict:
    return {
        "doc_id": str(documento.documento_id),
        "filename": documento.titulo_documento,
        "status": status,
        "chunks": [
            {
                "chunk_id": str(chunk.chunk_id),
                "text": chunk.texto_contenido,
                "section": (section_label or "General").strip() or "General",
                "embedding": _embedding_to_list(chunk.embedding),
            }
            for chunk, section_label in rows
        ],
    }


def _sections_for_document(db: Session, documento_id: int) -> List[SectionSummary]:
    rows = _fetch_chunk_rows(db, documento_id)
    return _sections_from_rows(rows)


# -----------------------------
# Embeddings: refactor conservando nombres
# -----------------------------
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))


async def _embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        logger.error("Llamada a embeddings sin GEMINI_API_KEY configurada")
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY no está configurada.")
    logger.debug("Solicitando %s embeddings a Gemini", len(texts))
    try:
        return await asyncio.to_thread(_run_embedding_batches, texts, api_key)
    except RuntimeError as exc:
        logger.error("Fallo generando embeddings: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc))


def _normalize_vector(vec: List[float]) -> List[float]:
    arr = _np.array(vec, dtype=float)
    norm = _np.linalg.norm(arr)
    if norm == 0 or _np.isnan(norm):
        raise RuntimeError("Embedding con norma inválida")
    arr = arr / norm
    return arr.tolist()


def _validate_embedding_shape(vec: List[float], expected: int = EMBEDDING_DIM) -> None:
    if vec is None:
        raise RuntimeError("Embedding es None")
    if not isinstance(vec, (list, tuple, _np.ndarray)):
        raise RuntimeError(f"Embedding tiene tipo inválido: {type(vec)}")
    if len(vec) != expected:
        raise RuntimeError(f"Dimensión inesperada en embedding: {len(vec)} (esperada={expected})")


def _run_embedding_batches(texts: List[str], api_key: str, model_name: str = "gemini-embedding-001") -> List[List[float]]:
    try:
        from google import genai  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("google.genai no está instalado; instala 'google-genai' o configura el SDK") from exc

    try:
        client = genai.Client(api_key=api_key)
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"No se pudo crear genai.Client: {exc}")

    embed_cfg = None
    try:
        from google.genai import types as genai_types  # type: ignore

        embed_cfg = genai_types.EmbedContentConfig(
            task_type="SEMANTIC_SIMILARITY",
            output_dimensionality=EMBEDDING_DIM,
        )
    except Exception:
        embed_cfg = None

    def _extract_single_embedding(resp):
        embeddings_obj = getattr(resp, "embeddings", None)
        if embeddings_obj:
            first = embeddings_obj[0] if isinstance(embeddings_obj, (list, tuple)) else embeddings_obj
            vector = getattr(first, "values", None) or getattr(first, "embedding", None)
            if vector is not None:
                return vector
        if isinstance(resp, dict):
            vector = resp.get("embedding") or resp.get("values")
            if vector is not None:
                return vector
        return getattr(resp, "embedding", None) or getattr(resp, "values", None)


    results: List[List[float]] = []
    batch_size = int(os.getenv("EMBED_BATCH_SIZE", "32"))
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        last_error = None

        if not all(isinstance(text, str) for text in batch):
            raise RuntimeError("Batch contiene elementos no string")

        if hasattr(client, "models") and hasattr(client.models, "embed_content"):
            try:
                kwargs = {"model": model_name, "contents": batch}
                if embed_cfg is not None:
                    kwargs["config"] = embed_cfg
                resp = client.models.embed_content(**kwargs)
                embeddings = getattr(resp, "embeddings", None) or (
                    resp.get("embeddings") if isinstance(resp, dict) else None
                )
                if not embeddings:
                    raise RuntimeError("Respuesta sin embeddings")
                for emb in embeddings:
                    values = getattr(emb, "values", None) or (
                        emb.get("values") if isinstance(emb, dict) else None
                    )
                    if values is None:
                        values = getattr(emb, "embedding", None) or (
                            emb.get("embedding") if isinstance(emb, dict) else None
                        )
                    if values is None:
                        raise RuntimeError("Objeto embedding sin valores")
                    _validate_embedding_shape(values, EMBEDDING_DIM)
                    normalized = _normalize_vector(values)
                    results.append(list(normalized))
                continue
            except Exception as exc:  # pragma: no cover
                last_error = exc
                logger.debug("client.models.embed_content falló: %s", exc, exc_info=True)

        for text in batch:
            try:
                kwargs = {"model": model_name, "contents": [text]}
                if embed_cfg is not None:
                    kwargs["config"] = embed_cfg
                resp2 = client.models.embed_content(**kwargs)
            except TypeError:
                kwargs = {"model": model_name, "content": text}
                if embed_cfg is not None:
                    kwargs["config"] = embed_cfg
                resp2 = client.models.embed_content(**kwargs)
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(f"Fallo obteniendo embeddings (primario: {last_error}; fallback: {exc})")

            vector = _extract_single_embedding(resp2)
            if not vector:
                raise RuntimeError(f"Gemini no devolvió embedding (fallback). Resp: {resp2!r}")
            _validate_embedding_shape(vector, EMBEDDING_DIM)
            normalized = _normalize_vector(vector)
            results.append(list(normalized))

    if not results:
        raise RuntimeError("Gemini devolvió 0 embeddings en todo el proceso")
    return results


async def _compute_embeddings_for_document(documento: models.Documento, db: Session) -> dict:
    pending_chunks = (
        db.query(models.Chunk)
        .filter(models.Chunk.documento_id == documento.documento_id, models.Chunk.embedding.is_(None))
        .order_by(models.Chunk.indice_en_documento)
        .all()
    )
    logger.debug("doc_id=%s pending_chunks=%s", documento.documento_id, len(pending_chunks))
    if pending_chunks:
        sample = pending_chunks[:3]
        logger.debug(
            "Primeros chunks doc_id=%s: %s",
            documento.documento_id,
            [chunk.texto_contenido[:80].strip() for chunk in sample],
        )
    if not pending_chunks:
        return {
            "doc_id": str(documento.documento_id),
            "status": "All chunks already have embeddings.",
            "chunks_processed": 0,
        }

    logger.info(
        "Computando embeddings para doc_id=%s (pendientes=%s)",
        documento.documento_id,
        len(pending_chunks),
    )
    texts = [chunk.texto_contenido for chunk in pending_chunks]
    try:
        embeddings = await _embed_texts(texts)
    except HTTPException as exc:
        logger.error("Fallo al calcular embeddings doc_id=%s: %s", documento.documento_id, exc.detail)
        try:
            embeddings = await _embed_texts(texts)
        except HTTPException as exc:
            logger.error("Fallo al calcular embeddings doc_id=%s: %s", documento.documento_id, exc.detail)
            raise
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error("Fallo inesperado llamando embeddings doc_id=%s: %s", documento.documento_id, tb)
            raise HTTPException(
                status_code=500,
                detail={
                    "message": f"Error inesperado generando embeddings: {exc}",
                    "traceback": tb,
                },
            )
        if not embeddings or len(embeddings) != len(pending_chunks):
            raise HTTPException(status_code=500, detail="Gemini devolvió una cantidad inconsistente de embeddings")

    try:
        for chunk, vector in zip(pending_chunks, embeddings):
            _validate_embedding_shape(vector, EMBEDDING_DIM)
            chunk.embedding = list(vector)

        db.commit()
    except Exception as exc:
        db.rollback()
        tb = traceback.format_exc()
        logger.error("Fallo guardando embeddings doc_id=%s: %s", documento.documento_id, tb)
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Error guardando embeddings",
                "error": str(exc),
                "traceback": tb,
            },
        )
    return {
        "doc_id": str(documento.documento_id),
        "status": "Embeddings computed successfully.",
        "chunks_processed": len(pending_chunks),
    }


# -----------------------------
# El resto del código (endpoints) se mantiene igual
# -----------------------------
def _strip_embeddings_from_payload(payload: dict) -> dict:
    sanitized = dict(payload)
    sanitized["chunks"] = [
        {k: v for k, v in chunk.items() if k != "embedding"}
        for chunk in payload.get("chunks", [])
    ]
    return sanitized


def _guess_section_label(line: str, current_section: str) -> str:
    stripped = line.strip()
    if not stripped:
        return current_section
    for pattern in _SECTION_PATTERNS:
        if pattern.match(stripped):
            return stripped[:120]
    if stripped.isupper() and 1 <= len(stripped.split()) <= 8:
        return stripped[:120]
    return current_section


def _chunk_text(text: str, words_per_chunk: int = 200):
    chunks = []
    buffer = []
    word_count = 0
    current_section = "General"
    for line in text.splitlines():
        new_section = _guess_section_label(line, current_section)
        if new_section != current_section:
            if buffer:
                chunks.append({"text": " ".join(buffer), "section": current_section})
                buffer.clear()
                word_count = 0
            current_section = new_section
            continue
        words = line.split()
        for word in words:
            buffer.append(word)
            word_count += 1
            if word_count >= words_per_chunk:
                chunks.append({"text": " ".join(buffer), "section": current_section})
                buffer.clear()
                word_count = 0
    if buffer:
        chunks.append({"text": " ".join(buffer), "section": current_section})
    return chunks


@router.post(
    "/upload",
    response_model=UploadResponse,
    summary="Subir documento PDF",
    description="Sube un archivo PDF, extrae su texto y lo divide en chunks.",
)
async def upload_pdf(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Solo se aceptan archivos PDF")

    documento: Optional[models.Documento] = None
    chunks_created = 0

    try:
        existing = (
            db.query(models.Documento)
            .filter(models.Documento.titulo_documento == file.filename)
            .first()
        )

        if existing:
            documento = existing
            _reset_document_contents(documento, db)
            documento.fecha_subida = datetime.utcnow()
            documento.tipo_mime = file.content_type or documento.tipo_mime
            logger.info(
                "Reemplazando documento existente doc_id=%s filename=%s",
                documento.documento_id,
                file.filename,
            )
        else:
            documento = models.Documento(
                titulo_documento=file.filename,
                tipo_mime=file.content_type or "application/pdf",
                url="",
                fecha_subida=datetime.utcnow(),
            )
            db.add(documento)
            db.flush()
            logger.info("Registrando nuevo documento doc_id=%s filename=%s", documento.documento_id, file.filename)

        file_bytes = await file.read()
        file_path = _store_pdf(documento.documento_id, file_bytes)
        documento.url = str(file_path.resolve())
        logger.debug("Archivo persistido en %s (doc_id=%s)", documento.url, documento.documento_id)

        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail="Dependencia pypdf no está instalada; instale 'pypdf' para procesar PDFs.",
            ) from exc

        try:
            reader = PdfReader(str(file_path))
            pages = [page.extract_text() or "" for page in reader.pages]
            full_text = "\n".join(pages).strip()
            if full_text:
                chunk_dicts = _chunk_text(full_text)
                for idx, chunk_data in enumerate(chunk_dicts):
                    chunk_row = models.Chunk(
                        documento_id=documento.documento_id,
                        texto_contenido=chunk_data["text"],
                        embedding=None,
                        pagina_origen=None,
                        indice_en_documento=idx,
                    )
                    section_label = (chunk_data.get("section") or "General").strip() or "General"
                    chunk_row.metadata_section = models.ChunkSection(section_label=section_label[:255])
                    db.add(chunk_row)
                chunks_created = len(chunk_dicts)
                logger.debug(
                    "Doc_id=%s chunking completado con %s chunks",
                    documento.documento_id,
                    chunks_created,
                )
            else:
                logger.warning("El PDF %s no arrojó texto; no se generaron chunks", file.filename)
        except Exception as exc:  # pragma: no cover
            raise HTTPException(
                status_code=500,
                detail=f"No se pudo extraer texto del PDF '{file.filename}'. Detalle técnico: {exc}",
            ) from exc

        db.commit()
    except HTTPException:
        db.rollback()
        raise
    except Exception as exc:
        db.rollback()
        context = f"Error inesperado al guardar el documento '{file.filename}'"
        _raise_internal_error(context, exc)

    status_out = _document_status(db, documento.documento_id)

    if AUTO_EMBED_ON_UPLOAD and chunks_created:
        try:
            await _compute_embeddings_for_document(documento, db)
            status_out = "embeddings_done"
        except HTTPException as exc:  # pragma: no cover
            logger.warning(
                "Auto compute embeddings falló para doc_id=%s: %s",
                documento.documento_id,
                exc.detail,
            )

    return UploadResponse(doc_id=str(documento.documento_id), chunks=chunks_created, status=status_out)


@router.get(
    "/",
    summary="Listar documentos",
    description="Devuelve una lista de todos los documentos subidos y su estado.",
)
async def list_documents(db: Session = Depends(get_db)):
    documentos = (
        db.query(models.Documento)
        .order_by(models.Documento.fecha_subida.desc())
        .all()
    )
    return [
        {
            "doc_id": str(doc.documento_id),
            "filename": doc.titulo_documento,
            "status": _document_status(db, doc.documento_id),
        }
        for doc in documentos
    ]


@router.get(
    "/{doc_id}",
    summary="Obtener documento",
    description="Devuelve los metadatos y contenido (chunks) de un documento específico.",
)
async def get_document(doc_id: str, db: Session = Depends(get_db)):
    documento = _get_document_or_404(db, doc_id)
    rows = _fetch_chunk_rows(db, documento.documento_id)
    payload = _serialize_document(
        documento,
        rows,
        _document_status(db, documento.documento_id)
    )
    return _strip_embeddings_from_payload(payload)


@router.get(
    "/{doc_id}/file",
    summary="Descargar archivo PDF",
    description="Descarga el archivo PDF original asociado al documento.",
)
async def download_file(doc_id: str, db: Session = Depends(get_db)):
    documento = _get_document_or_404(db, doc_id)
    file_path = Path(documento.url) if documento.url else DATA_DIR / str(documento.documento_id) / "file.pdf"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    media_type = documento.tipo_mime or "application/pdf"
    return FileResponse(str(file_path), filename=file_path.name, media_type=media_type)


@router.get(
    "/{doc_id}/chunks",
    response_model=DocumentChunksResponse,
    summary="Obtener chunks del documento",
    description="Devuelve los chunks de texto del documento organizados por secciones.",
)
async def document_chunks(doc_id: str, db: Session = Depends(get_db)):
    documento = _get_document_or_404(db, doc_id)
    rows = _fetch_chunk_rows(db, documento.documento_id)
    status = _document_status(db, documento.documento_id)
    sections = _sections_from_rows(rows)
    chunks_payload = [
        ChunkSummary(
            chunk_id=str(chunk.chunk_id),
            section=(section_label or "General").strip() or "General",
            text=chunk.texto_contenido,
        )
        for chunk, section_label in rows
    ]

    return DocumentChunksResponse(
        doc_id=str(documento.documento_id),
        filename=documento.titulo_documento,
        status=status,
        sections=sections,
        chunks=chunks_payload,
    )


@router.get(
    "/{doc_id}/sections",
    summary="Listar secciones del documento",
    description="Devuelve un resumen de las secciones detectadas en el documento.",
)
async def list_sections(doc_id: str, db: Session = Depends(get_db)):
    documento = _get_document_or_404(db, doc_id)
    sections_payload = [summary.model_dump() for summary in _sections_for_document(db, documento.documento_id)]
    return {"doc_id": str(documento.documento_id), "sections": sections_payload}


@router.delete(
    "/{doc_id}",
    summary="Eliminar documento",
    description="Elimina un documento, sus chunks y evaluaciones asociadas.",
)
async def delete_document(doc_id: str, db: Session = Depends(get_db)):
    documento = _get_document_or_404(db, doc_id)

    try:
        quiz_query = db.query(models.Quiz).filter(models.Quiz.documento_id == documento.documento_id)
        quiz_ids = [quiz.evaluacion_id for quiz in quiz_query.all()]
        if quiz_ids:
            db.query(models.Pregunta).filter(models.Pregunta.quiz_id.in_(quiz_ids)).delete(synchronize_session=False)
            db.query(models.Quiz).filter(models.Quiz.evaluacion_id.in_(quiz_ids)).delete(synchronize_session=False)

        _reset_document_contents(documento, db)
        db.delete(documento)
        db.commit()
    except Exception as exc:
        db.rollback()
        _raise_internal_error(f"Error eliminando documento doc_id={doc_id}", exc)

    return {"doc_id": str(documento.documento_id), "status": "deleted"}


@router.post(
    "/{doc_id}/embeddings/compute",
    summary="Calcular embeddings",
    description="Genera embeddings vectoriales para los chunks del documento usando Gemini.",
)
async def compute_embeddings(doc_id: str, db: Session = Depends(get_db)):
    documento = _get_document_or_404(db, doc_id)
    logger.debug("Embeddings compute requested doc_id=%s", documento.documento_id)
    try:
        response = await _compute_embeddings_for_document(documento, db)
        logger.debug(
            "Embeddings compute completed doc_id=%s chunks_processed=%s",
            documento.documento_id,
            response.get("chunks_processed"),
        )
        return response
    except HTTPException:
        raise
    except Exception as exc:
        rows = _fetch_chunk_rows(db, documento.documento_id)
        pending_chunks = [chunk for chunk, _ in rows if chunk.embedding is None]
        pending_ids = [str(chunk.chunk_id) for chunk in pending_chunks[:5]]
        status = _document_status(db, documento.documento_id)
        tb = traceback.format_exc()
        logger.error(
            "Fallo inesperado en embeddings compute doc_id=%s status=%s pending=%s pending_ids=%s",
            documento.documento_id,
            status,
            len(pending_chunks),
            pending_ids,
            exc_info=True,
        )
        logger.debug("Traceback completo: %s", tb)
        raise HTTPException(
            status_code=500,
            detail={
                "message": f"Error inesperado generando embeddings para doc_id={doc_id}",
                "error": str(exc),
                "pending_chunks": len(pending_chunks),
                "pending_sample": pending_ids,
                "traceback": tb,
            },
        )


@router.post(
    "/embeddings/purge",
    summary="Purgar embeddings",
    description="Elimina los embeddings generados para un documento (o todos si no se especifica ID).",
)
async def purge_embeddings(
    documento_id: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
):
    query = db.query(models.Chunk)
    if documento_id is not None:
        documento = _get_document_or_404(db, documento_id)
        query = query.filter(models.Chunk.documento_id == documento.documento_id)
    updated = query.update({models.Chunk.embedding: None}, synchronize_session=False)
    db.commit()
    return {"chunks_updated": int(updated or 0)}




# EVALUAR
@router.post(
    "/{doc_id}/evaluate",
    response_model=EvalResponse,
    summary="Evaluar documento (RAG)",
    description="Realiza una búsqueda semántica (RAG) sobre el documento para responder una pregunta.",
)
async def evaluate_doc(doc_id: str, body: EvalRequest, db: Session = Depends(get_db)):
    try:
        documento = _get_document_or_404(db, doc_id)
        pending = (
            db.query(func.count(models.Chunk.chunk_id))
            .filter(models.Chunk.documento_id == documento.documento_id, models.Chunk.embedding.is_(None))
            .scalar()
            or 0
        )
        if pending:
            raise HTTPException(status_code=409, detail="Embeddings no están listos para este documento")

        rows = _fetch_chunk_rows(db, documento.documento_id)
        available_chunks = [
            {
                "chunk_id": str(chunk.chunk_id),
                "text": chunk.texto_contenido,
                "section": (section_label or "General").strip() or "General",
                "embedding": _embedding_to_list(chunk.embedding),
            }
            for chunk, section_label in rows
            if chunk.embedding is not None
        ]

        if body.section:
            available_chunks = [c for c in available_chunks if c["section"] == body.section]

        if not available_chunks:
            raise HTTPException(
                status_code=404,
                detail="No hay chunks con embeddings para la sección solicitada (verifique /sections)",
            )

        query_vector_list = await _embed_texts([body.query])
        if not query_vector_list:
            raise HTTPException(status_code=502, detail="No se pudo obtener embedding para la query")
        q_emb = query_vector_list[0]

        hits = []
        for chunk in available_chunks:
            emb = chunk.get("embedding")
            if not emb:
                continue
            a = _np.array(emb, dtype=float)
            b = _np.array(q_emb, dtype=float)
            score = float(a.dot(b) / (_np.linalg.norm(a) * _np.linalg.norm(b) + 1e-8))
            hits.append({"chunk_id": chunk["chunk_id"], "text": chunk["text"], "score": score})

        if not hits:
            raise HTTPException(
                status_code=404,
                detail="No se pudieron calcular scores; verifique que existan embeddings almacenados",
            )

        top_k = max(body.top_k, 1)
        hits_sorted = sorted(hits, key=lambda x: x["score"], reverse=True)[:top_k]
        eval_text = None

        if body.use_llm:
            try:
                from google import genai
            except ImportError as exc:
                raise HTTPException(status_code=503, detail=f"google.genai no está instalado: {exc}")

            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise HTTPException(status_code=503, detail="GEMINI_API_KEY no está configurada.")

            try:
                gen_client = genai.Client(api_key=api_key)
            except Exception as exc:  # pragma: no cover
                raise HTTPException(status_code=502, detail=f"No se pudo crear genai.Client: {exc}")

            prompt_parts = [f"Query: {body.query}\n\nTop context:\n"]
            for hit in hits_sorted:
                prompt_parts.append(f"- {hit['text']}\n")
            prompt = "\n".join(prompt_parts) + "\n\nProvide a short evaluation/answer."

            try:
                resp = gen_client.models.generate_content(
                    model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"),
                    contents=prompt,
                )
                eval_text = getattr(resp, "text", None)
                if not eval_text and isinstance(resp, dict):
                    candidates = resp.get("candidates") or []
                    if candidates and isinstance(candidates[0], dict):
                        eval_text = candidates[0].get("content") or candidates[0].get("text")
                if not eval_text:
                    eval_text = str(resp)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"LLM evaluation failed: {exc}")

        hits_out = [EvalHit(chunk_id=h["chunk_id"], text=h["text"], score=h["score"]) for h in hits_sorted]
        return EvalResponse(doc_id=str(documento.documento_id), hits=hits_out, evaluation=eval_text)
    except HTTPException:
        raise
    except Exception as exc:
        _raise_internal_error(f"Error inesperado ejecutando evaluate para doc_id={doc_id}", exc)


