from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional, Callable, NamedTuple
from pathlib import Path
import re
import uuid
import json
import os
import asyncio
import logging
from datetime import timedelta

from sqlalchemy.orm import Session

router = APIRouter(prefix="/grupo3-rag/documents", tags=["Documents"])

DATA_DIR = Path("data/documents")
DATA_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("documents")

from infrastructure.config import settings
from infrastructure.database import models
from infrastructure.database.database import get_db, try_configure_engine

USE_DB_BACKEND = settings.STORE_DOCUMENTS_IN_DB
if USE_DB_BACKEND and not try_configure_engine():
    logger.warning("DB backend deshabilitado: no se pudo establecer conexión inicial. Usando almacenamiento basado en archivos.")
    USE_DB_BACKEND = False

VECTOR_DIMENSION = 768
DB_SESSION_DEP = Depends(get_db) if USE_DB_BACKEND else None


def _require_db(db: Optional[Session]) -> Session:
    if db is None:
        raise HTTPException(status_code=500, detail="Database session not configured")
    return db

_SECTION_PATTERNS = [
    re.compile(r"^(cap[ií]tulo|unidad|sección)\s+[0-9]+(\.[0-9]+)*", re.IGNORECASE),
    re.compile(r"^[0-9]{1,2}(\.[0-9]{1,2})*\s+[A-ZÁÉÍÓÚÑ].+"),
]

# MinIO optional persistence
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "rag-documents")
MINIO_SECURE = os.getenv("MINIO_SECURE", "true").lower() in ("1", "true", "yes")
AUTO_EMBED_ON_UPLOAD = os.getenv("AUTO_EMBED_ON_UPLOAD", "false").lower() in ("1", "true", "yes")

_minio_client = None
if MINIO_ENDPOINT and MINIO_ACCESS_KEY and MINIO_SECRET_KEY:
    try:
        from minio import Minio

        _minio_client = Minio(MINIO_ENDPOINT, access_key=MINIO_ACCESS_KEY, secret_key=MINIO_SECRET_KEY, secure=MINIO_SECURE)
        # ensure bucket exists
        try:
            if not _minio_client.bucket_exists(MINIO_BUCKET):
                _minio_client.make_bucket(MINIO_BUCKET)
        except Exception as e:
            logger.warning("No se pudo verificar/crear bucket en MinIO: %s", e)
            _minio_client = None
    except Exception as e:
        logger.warning("MinIO client no disponible: %s", e)
        _minio_client = None


class UploadResponse(BaseModel):
    doc_id: str
    chunks: int
    status: str


class EvalRequest(BaseModel):
    query: str
    top_k: int = 3
    use_llm: bool = False


class EvalHit(BaseModel):
    chunk_id: str
    text: str
    score: float


class EvalResponse(BaseModel):
    doc_id: str
    hits: List[EvalHit]
    evaluation: Optional[str] = None


def _save_index(doc_dir: Path, index: dict):
    with (doc_dir / "index.json").open("w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    # upload index to MinIO if available
    try:
        if _minio_client is not None:
            object_name = f"{doc_dir.name}/index.json"
            _minio_client.fput_object(MINIO_BUCKET, object_name, str(doc_dir / "index.json"))
    except Exception as e:
        logger.warning("Failed to upload index.json to MinIO: %s", e)


def _load_index(doc_dir: Path):
    p = doc_dir / "index.json"
    if not p.exists():
        raise FileNotFoundError("Index not found")
    return json.loads(p.read_text(encoding="utf-8"))


def _zero_vector() -> List[float]:
    return [0.0] * VECTOR_DIMENSION


def _get_doc_from_db(doc_id: str, db: Optional[Session]) -> models.Documento:
    if db is None:
        raise HTTPException(status_code=500, detail="Database session not configured")
    doc = (
        db.query(models.Documento)
        .filter(models.Documento.doc_key == doc_id)
        .first()
    )
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found in database")
    return doc


def _db_chunks_payload(doc: models.Documento) -> List[dict]:
    chunks_payload = []
    ordered_chunks = sorted(doc.chunks, key=lambda c: c.indice_en_documento or 0)
    for chunk in ordered_chunks:
        embedding_values = None
        if chunk.embedding_ready:
            try:
                embedding_values = list(chunk.embedding)  # type: ignore[arg-type]
            except TypeError:
                embedding_values = chunk.embedding
        chunks_payload.append(
            {
                "chunk_id": f"db-{chunk.chunk_id}",
                "text": chunk.texto_contenido,
                "section": chunk.section_label or "General",
                "embedding": embedding_values,
            }
        )
    return chunks_payload


def _db_index_payload(doc: models.Documento) -> dict:
    minio_url = None
    if doc.url and doc.url.startswith("http"):
        minio_url = doc.url
    return {
        "doc_id": doc.doc_key,
        "filename": doc.titulo_documento,
        "chunks": _db_chunks_payload(doc),
        "embeddings_computed": doc.embeddings_computed,
        "status": doc.status or "stored",
        "minio_object": doc.minio_object,
        "minio_url": minio_url,
    }


def _db_sections_payload(doc: models.Documento) -> List[dict]:
    counts = {}
    ordered_sections: List[str] = []
    for chunk in sorted(doc.chunks, key=lambda c: c.indice_en_documento or 0):
        section = (chunk.section_label or "General").strip() or "General"
        if section not in counts:
            counts[section] = 0
            ordered_sections.append(section)
        counts[section] += 1
    return [{"name": section, "chunks": counts.get(section, 0)} for section in ordered_sections]


def _get_chunk_vectors(doc_id: str, db: Optional[Session]) -> List[dict]:
    if USE_DB_BACKEND:
        doc = _get_doc_from_db(doc_id, db)
        if not doc.embeddings_computed:
            raise HTTPException(status_code=409, detail="Embeddings not computed for this document")

        chunk_rows = (
            db.query(models.Chunk)
            .filter(
                models.Chunk.documento_id == doc.documento_id,
                models.Chunk.embedding_ready.is_(True),
            )
            .order_by(models.Chunk.indice_en_documento)
            .all()
        )
        if not chunk_rows:
            raise HTTPException(status_code=404, detail="No hay chunks embebidos en la base de datos")

        payload = []
        for chunk in chunk_rows:
            try:
                vector = list(chunk.embedding)  # type: ignore[arg-type]
            except TypeError:
                vector = chunk.embedding
            payload.append(
                {
                    "chunk_id": f"db-{chunk.chunk_id}",
                    "text": chunk.texto_contenido,
                    "embedding": vector,
                }
            )
        return payload

    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")

    if not index.get("embeddings_computed"):
        raise HTTPException(status_code=409, detail="Embeddings not computed for this document")

    payload = [chunk for chunk in index.get("chunks", []) if chunk.get("embedding")]
    if not payload:
        raise HTTPException(status_code=404, detail="No embeddings stored in index")
    return payload


class EmbeddingContext(NamedTuple):
    texts: List[str]
    apply_embeddings: Callable[[List[List[float]]], None]
    already_response: Optional[dict]
    success_response: Callable[[int], dict]


def _build_embedding_context(doc_id: str, db: Optional[Session]) -> EmbeddingContext:
    if USE_DB_BACKEND:
        doc = _get_doc_from_db(doc_id, db)
        pending_chunks = (
            db.query(models.Chunk)
            .filter(
                models.Chunk.documento_id == doc.documento_id,
                models.Chunk.embedding_ready.is_(False),
            )
            .order_by(models.Chunk.indice_en_documento)
            .all()
        )
        if not pending_chunks:
            return EmbeddingContext(
                texts=[],
                apply_embeddings=lambda _: None,
                already_response={"doc_id": doc_id, "status": "All chunks already have embeddings."},
                success_response=lambda processed: {
                    "doc_id": doc_id,
                    "status": "Embeddings computed successfully.",
                    "chunks_processed": processed,
                },
            )

        def apply(vectors: List[List[float]]):
            for chunk, vector in zip(pending_chunks, vectors):
                chunk.embedding = vector
                chunk.embedding_ready = True
            doc.embeddings_computed = True
            doc.status = "embeddings_done"
            db.commit()

        return EmbeddingContext(
            texts=[chunk.texto_contenido for chunk in pending_chunks],
            apply_embeddings=apply,
            already_response=None,
            success_response=lambda processed: {
                "doc_id": doc_id,
                "status": "Embeddings computed successfully.",
                "chunks_processed": processed,
            },
        )

    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")

    pending_chunks = [chunk for chunk in index.get("chunks", []) if not chunk.get("embedding")]
    if not pending_chunks:
        return EmbeddingContext(
            texts=[],
            apply_embeddings=lambda _: None,
            already_response={"doc_id": doc_id, "status": "All chunks already have embeddings."},
            success_response=lambda processed: {
                "doc_id": doc_id,
                "status": "Embeddings computed successfully.",
                "chunks_processed": processed,
            },
        )

    def apply_json(vectors: List[List[float]]):
        for chunk, vector in zip(pending_chunks, vectors):
            chunk["embedding"] = vector
        index["embeddings_computed"] = True
        index["status"] = "embeddings_done"
        _save_index(doc_dir, index)

    return EmbeddingContext(
        texts=[chunk["text"] for chunk in pending_chunks],
        apply_embeddings=apply_json,
        already_response=None,
        success_response=lambda processed: {
            "doc_id": doc_id,
            "status": "Embeddings computed successfully.",
            "chunks_processed": processed,
        },
    )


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
                chunk_text = " ".join(buffer)
                chunks.append({"text": chunk_text, "section": current_section})
                buffer.clear()
                word_count = 0
    if buffer:
        chunks.append({"text": " ".join(buffer), "section": current_section})
    return chunks


@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    profesor_id: Optional[int] = None,
    titulo: Optional[str] = None,
    db: Optional[Session] = DB_SESSION_DEP,
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Solo se aceptan archivos PDF")

    doc_id = uuid.uuid4().hex
    doc_dir = DATA_DIR / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    file_path = doc_dir / "file.pdf"
    content = await file.read()
    file_path.write_bytes(content)

    # upload file to MinIO if available
    minio_object = None
    minio_url = None
    if _minio_client is not None:
        try:
            object_name = f"{doc_id}/{file.filename}"
            _minio_client.fput_object(MINIO_BUCKET, object_name, str(file_path))
            try:
                minio_url = _minio_client.presigned_get_object(MINIO_BUCKET, object_name, expires=timedelta(hours=24))
            except Exception:
                minio_url = None
            minio_object = object_name
        except Exception as e:
            logger.warning("Error subiendo a MinIO: %s", e)

    # extract text using pypdf if available
    try:
        from pypdf import PdfReader
    except Exception:
        index = {
            "doc_id": doc_id,
            "filename": file.filename,
            "chunks": [],
            "embeddings_computed": False,
            "status": "pending_text_extraction",
        }
        _save_index(doc_dir, index)
        return UploadResponse(doc_id=doc_id, chunks=0, status="pending_text_extraction")

    try:
        reader = PdfReader(str(file_path))
        full_text = []
        for page in reader.pages:
            text = page.extract_text() or ""
            full_text.append(text)
        full_text = "\n".join(full_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF extraction error: {e}")

    chunks = _chunk_text(full_text)
    index_chunks = []
    for i, c in enumerate(chunks):
        index_chunks.append({"chunk_id": f"c{i}", "text": c["text"], "section": c.get("section", "General"), "embedding": None})

    status_out = "stored"

    if USE_DB_BACKEND:
        db_session = _require_db(db)
        if profesor_id is None:
            raise HTTPException(status_code=400, detail="profesor_id es obligatorio cuando STORE_DOCUMENTS_IN_DB=true")

        profesor = db_session.query(models.Profesor).filter(models.Profesor.profesor_id == profesor_id).first()
        if profesor is None:
            raise HTTPException(status_code=404, detail="Profesor no encontrado")

        doc_record = models.Documento(
            titulo_documento=titulo or file.filename,
            tipo_mime=file.content_type or "application/pdf",
            url=minio_url or str(file_path),
            profesor_id=profesor.profesor_id,
            doc_key=doc_id,
            storage_path=str(file_path),
            minio_object=minio_object,
            status="stored",
            embeddings_computed=False,
        )
        db_session.add(doc_record)
        db_session.flush()

        for idx, chunk in enumerate(index_chunks):
            db_session.add(
                models.Chunk(
                    documento_id=doc_record.documento_id,
                    texto_contenido=chunk["text"],
                    embedding=_zero_vector(),
                    indice_en_documento=idx,
                    section_label=chunk.get("section"),
                    embedding_ready=False,
                )
            )

        db_session.commit()

        if AUTO_EMBED_ON_UPLOAD and index_chunks:
            try:
                await _compute_embeddings_internal(doc_id, db_session)
                status_out = "embeddings_done"
            except HTTPException as exc:  # pragma: no cover
                logger.warning("Auto compute embeddings (DB) falló para %s: %s", doc_id, exc.detail)

        return UploadResponse(doc_id=doc_id, chunks=len(index_chunks), status=status_out)

    index = {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks": index_chunks,
        "embeddings_computed": False,
        "status": "stored",
        "minio_object": minio_object,
        "minio_url": minio_url,
    }
    _save_index(doc_dir, index)

    if AUTO_EMBED_ON_UPLOAD and index_chunks:
        try:
            await _compute_embeddings_internal(doc_id, db)
            status_out = "embeddings_done"
        except HTTPException as exc:  # pragma: no cover
            logger.warning("Auto compute embeddings falló para %s: %s", doc_id, exc.detail)

    return UploadResponse(doc_id=doc_id, chunks=len(index_chunks), status=status_out)


@router.get("/")
async def list_documents(db: Optional[Session] = DB_SESSION_DEP):
    if USE_DB_BACKEND:
        db_session = _require_db(db)
        query = (
            db_session.query(models.Documento)
            .filter(models.Documento.doc_key.isnot(None))
            .order_by(models.Documento.fecha_subida.desc())
        )
        docs = []
        for doc in query:
            docs.append(
                {
                    "doc_id": doc.doc_key,
                    "filename": doc.titulo_documento,
                    "status": doc.status or "stored",
                }
            )
        return docs

    docs = []
    for d in DATA_DIR.iterdir():
        if d.is_dir():
            idx = d / "index.json"
            if idx.exists():
                try:
                    meta = json.loads(idx.read_text(encoding="utf-8"))
                    docs.append({"doc_id": meta.get("doc_id"), "filename": meta.get("filename"), "status": meta.get("status")})
                except Exception:
                    docs.append({"doc_id": d.name, "status": "corrupt"})
    return docs


@router.get("/{doc_id}")
async def get_document(doc_id: str, db: Optional[Session] = DB_SESSION_DEP):
    if USE_DB_BACKEND:
        doc = _get_doc_from_db(doc_id, db)
        return _db_index_payload(doc)

    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")
    return index


@router.get("/{doc_id}/file")
async def download_file(doc_id: str, db: Optional[Session] = DB_SESSION_DEP):
    if USE_DB_BACKEND:
        doc = _get_doc_from_db(doc_id, db)
        if doc.minio_object and _minio_client is not None:
            try:
                signed = _minio_client.presigned_get_object(MINIO_BUCKET, doc.minio_object, expires=timedelta(hours=24))
                return {"minio_url": signed}
            except Exception as exc:
                logger.warning("No se pudo generar URL presignada para %s: %s", doc.minio_object, exc)
        if doc.url and doc.url.startswith("http"):
            return {"minio_url": doc.url}
        storage_path = doc.storage_path or str((DATA_DIR / doc_id / "file.pdf"))
        file_path = Path(storage_path)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found")
        filename = Path(doc.url).name if doc.url else file_path.name
        return FileResponse(str(file_path), filename=filename, media_type='application/pdf')

    doc_dir = DATA_DIR / doc_id
    # prefer MinIO presigned URL if present in index
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Document not found")

    minio_object = index.get("minio_object")
    if minio_object and _minio_client is not None:
        try:
            signed = _minio_client.presigned_get_object(MINIO_BUCKET, minio_object, expires=timedelta(hours=24))
            return {"minio_url": signed}
        except Exception as exc:
            logger.warning("No se pudo generar URL presignada para %s: %s", minio_object, exc)

    if index.get("minio_url"):
        return {"minio_url": index.get("minio_url")}

    file_path = doc_dir / "file.pdf"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(file_path), filename=file_path.name, media_type='application/pdf')


@router.get("/{doc_id}/sections")
async def list_sections(doc_id: str, db: Optional[Session] = DB_SESSION_DEP):
    if USE_DB_BACKEND:
        doc = _get_doc_from_db(doc_id, db)
        return {"doc_id": doc_id, "sections": _db_sections_payload(doc)}

    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")

    ordered_sections: List[str] = []
    counts = {}
    for chunk in index.get("chunks", []):
        section = (chunk.get("section") or "General").strip() or "General"
        if section not in counts:
            counts[section] = 0
            ordered_sections.append(section)
        counts[section] += 1

    sections_payload = [{"name": section, "chunks": counts.get(section, 0)} for section in ordered_sections]
    return {"doc_id": doc_id, "sections": sections_payload}


@router.post("/{doc_id}/embeddings/compute")
async def compute_embeddings(doc_id: str, db: Optional[Session] = DB_SESSION_DEP):
    return await _compute_embeddings_internal(doc_id, db)


async def _compute_embeddings_internal(doc_id: str, db: Optional[Session]):
    """Backend-agnostic embedding computation helper."""
    try:
        context = _build_embedding_context(doc_id, db)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover
        logger.exception("Fallo preparando el contexto de embeddings para %s", doc_id)
        raise HTTPException(status_code=500, detail=f"Error preparando embeddings: {exc}")

    if context.already_response:
        return context.already_response

    try:
        from google import genai
    except ImportError:
        raise HTTPException(status_code=503, detail="google.genai SDK no está instalado.")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY no está configurada.")

    texts = context.texts
    batch_size = int(os.getenv("EMBED_BATCH_SIZE", "32"))
    model_name = "gemini-embedding-001"

    def run_batches():
        try:
            client = genai.Client(api_key=api_key)
        except Exception as exc:
            raise RuntimeError(f"No se pudo crear genai.Client: {exc}")

        embed_cfg = None
        try:
            from google.genai import types as genai_types  # type: ignore
            embed_cfg = genai_types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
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
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            last_error = None

            if hasattr(client, "models") and hasattr(client.models, "embed_content"):
                try:
                    if embed_cfg is not None:
                        resp = client.models.embed_content(model=model_name, contents=batch, config=embed_cfg)
                    else:
                        resp = client.models.embed_content(model=model_name, contents=batch)

                    embeddings = getattr(resp, "embeddings", None) or (resp.get("embeddings") if isinstance(resp, dict) else None)
                    if not embeddings:
                        raise RuntimeError("Respuesta sin embeddings")

                    for emb in embeddings:
                        values = getattr(emb, "values", None) or (emb.get("values") if isinstance(emb, dict) else None)
                        if values is None:
                            values = getattr(emb, "embedding", None) or (emb.get("embedding") if isinstance(emb, dict) else None)
                        if values is None:
                            raise RuntimeError("Objeto embedding sin valores")
                        results.append(list(values))
                    continue
                except Exception as e:  # pragma: no cover
                    last_error = e
                    logger.debug("client.models.embed_content falló: %s", e, exc_info=True)

            try:
                for text in batch:
                    try:
                        if embed_cfg is not None:
                            resp2 = client.models.embed_content(
                                model=model_name,
                                contents=[text],
                                config=embed_cfg,
                            )
                        else:
                            resp2 = client.models.embed_content(
                                model=model_name,
                                contents=[text],
                            )
                    except TypeError:
                        if embed_cfg is not None:
                            resp2 = client.models.embed_content(
                                model=model_name,
                                content=text,
                                config=embed_cfg,
                            )
                        else:
                            resp2 = client.models.embed_content(
                                model=model_name,
                                content=text,
                            )

                    vector = _extract_single_embedding(resp2)

                    if not vector:
                        raise RuntimeError(f"Gemini no devolvió embedding (fallback). Resp: {resp2!r}")

                    results.append(list(vector))
            except Exception as e2:  # pragma: no cover
                msg = f"Fallo obteniendo embeddings (primario: {last_error}; fallback: {e2})"
                logger.error(msg)
                raise RuntimeError(msg)

        if not results:
            raise RuntimeError("Gemini devolvió 0 embeddings en todo el proceso")

        return results

    try:
        embeddings = await asyncio.to_thread(run_batches)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    if len(embeddings) != len(texts):
        raise HTTPException(status_code=500, detail="Mismatch entre embeddings devueltos y chunks enviados")

    context.apply_embeddings(embeddings)
    return context.success_response(len(texts))


@router.post("/{doc_id}/evaluate", response_model=EvalResponse)
async def evaluate_doc(doc_id: str, body: EvalRequest, db: Optional[Session] = DB_SESSION_DEP):
    chunks_with_embeddings = _get_chunk_vectors(doc_id, db)

    try:
        import numpy as _np
        from google import genai
    except ImportError:
        raise HTTPException(status_code=503, detail="Dependencias (google.genai, numpy) no instaladas.")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY no está configurada.")

    try:
        gen_client = genai.Client(api_key=api_key)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"No se pudo crear genai.Client: {exc}")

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

    q_emb: Optional[List[float]] = None

    try:
        from google.genai import types as genai_types  # type: ignore
        query_cfg = genai_types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
    except Exception:
        query_cfg = None

    try:
        kwargs = {
            "model": "gemini-embedding-001",
            "contents": [body.query],
        }
        if query_cfg is not None:
            kwargs["config"] = query_cfg
        resp_q = gen_client.models.embed_content(**kwargs)
        q_emb = _extract_single_embedding(resp_q)
    except Exception as e:
        logger.debug("client.models.embed_content para query falló: %s", e, exc_info=True)

    if q_emb is None:
        try:
            resp_q2 = gen_client.models.embed_content(model="gemini-embedding-001", contents=[body.query])
            q_emb = _extract_single_embedding(resp_q2)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Embedding query failed: {e}")

    if q_emb is None:
        raise HTTPException(status_code=502, detail="No se pudo obtener embedding para la query")

    hits = []
    for ch in chunks_with_embeddings:
        emb = ch.get("embedding")
        if not emb:
            continue
        a = _np.array(emb, dtype=float)
        b = _np.array(q_emb, dtype=float)
        score = float(a.dot(b) / (_np.linalg.norm(a) * _np.linalg.norm(b) + 1e-8))
        hits.append({"chunk_id": ch["chunk_id"], "text": ch["text"], "score": score})

    hits_sorted = sorted(hits, key=lambda x: x["score"], reverse=True)[: body.top_k]
    eval_text = None

    if body.use_llm:
        try:
            prompt_parts = [f"Query: {body.query}\n\nTop context:\n"]
            for h in hits_sorted:
                prompt_parts.append(f"- {h['text']}\n")
            prompt = "\n".join(prompt_parts) + "\n\nProvide a short evaluation/answer."

            resp = gen_client.models.generate_content(
                model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"),
                contents=prompt,
            )
            text = getattr(resp, "text", None)
            if not text and isinstance(resp, dict):
                candidates = resp.get("candidates") or []
                if candidates and isinstance(candidates[0], dict):
                    text = candidates[0].get("content") or candidates[0].get("text")
            eval_text = text or str(resp)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"LLM evaluation failed: {e}")

    hits_out = [EvalHit(chunk_id=h["chunk_id"], text=h["text"], score=h["score"]) for h in hits_sorted]
    return EvalResponse(doc_id=doc_id, hits=hits_out, evaluation=eval_text)


