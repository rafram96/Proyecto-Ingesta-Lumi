from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
from pathlib import Path
import uuid
import json
import os
import asyncio
import logging
from datetime import timedelta

router = APIRouter(prefix="/grupo3-rag/documents", tags=["Documents"])
professor_router = APIRouter(prefix="/teachers", tags=["Documents - Profesores"])

DATA_DIR = Path("data/documents")
DATA_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("documents")

# MinIO optional persistence
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "rag-documents")
MINIO_SECURE = os.getenv("MINIO_SECURE", "true").lower() in ("1", "true", "yes")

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


def _chunk_text(text: str, words_per_chunk: int = 200):
    words = text.split()
    chunks = []
    for i in range(0, len(words), words_per_chunk):
        chunk = " ".join(words[i: i + words_per_chunk])
        chunks.append(chunk)
    return chunks


@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")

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
        index_chunks.append({"chunk_id": f"c{i}", "text": c, "embedding": None})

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

    return UploadResponse(doc_id=doc_id, chunks=len(chunks), status="stored")


@router.get("/")
async def list_documents():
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
async def get_document(doc_id: str):
    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")
    return index


@router.get("/{doc_id}/file")
async def download_file(doc_id: str):
    doc_dir = DATA_DIR / doc_id
    # prefer MinIO presigned URL if present in index
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Document not found")

    if index.get("minio_url"):
        return {"minio_url": index.get("minio_url")}

    file_path = doc_dir / "file.pdf"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(file_path), filename=file_path.name, media_type='application/pdf')


@router.post("/{doc_id}/embeddings/compute")
async def compute_embeddings(doc_id: str):
    """Calcula embeddings de todos los chunks en lotes usando el SDK de Gemini."""
    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")

    pending_chunks = [chunk for chunk in index.get("chunks", []) if not chunk.get("embedding")]
    if not pending_chunks:
        return {"doc_id": doc_id, "status": "All chunks already have embeddings."}

    try:
        from google import genai
    except ImportError:
        raise HTTPException(status_code=503, detail="google.genai SDK no está instalado.")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY no está configurada.")

    texts = [chunk["text"] for chunk in pending_chunks]
    batch_size = int(os.getenv("EMBED_BATCH_SIZE", "32"))
    model_name = "gemini-embedding-001"

    def run_batches():
        genai.configure(api_key=api_key)
        client = None
        try:
            client = genai.Client()
        except Exception:
            client = None

        embed_cfg = None
        try:
            from google.genai import types as genai_types  # type: ignore
            embed_cfg = genai_types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
        except Exception:
            embed_cfg = None

        results: List[List[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            last_error = None

            # Prefer client.models.embed_content si está disponible
            if client is not None and hasattr(client, "models") and hasattr(client.models, "embed_content"):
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

            # Fallback: llamar embed_content por cada texto para maximizar compatibilidad
            try:
                for text in batch:
                    resp2 = None
                    try:
                        resp2 = genai.embed_content(
                            model=model_name,
                            content=text,
                            task_type="RETRIEVAL_DOCUMENT",
                        )
                    except TypeError:
                        resp2 = genai.embed_content(
                            model=model_name,
                            contents=[text],
                            task_type="SEMANTIC_SIMILARITY",
                        )

                    if isinstance(resp2, dict):
                        vector = resp2.get("embedding") or resp2.get("values")
                    else:
                        vector = getattr(resp2, "embedding", None) or getattr(resp2, "values", None)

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

    if len(embeddings) != len(pending_chunks):
        raise HTTPException(status_code=500, detail="Mismatch entre embeddings devueltos y chunks enviados")

    for chunk, vector in zip(pending_chunks, embeddings):
        chunk["embedding"] = vector

    index["embeddings_computed"] = True
    index["status"] = "embeddings_done"
    _save_index(doc_dir, index)

    return {"doc_id": doc_id, "status": "Embeddings computed successfully.", "chunks_processed": len(pending_chunks)}


@router.post("/{doc_id}/evaluate", response_model=EvalResponse)
async def evaluate_doc(doc_id: str, body: EvalRequest):
    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")

    if not index.get("embeddings_computed"):
        raise HTTPException(status_code=409, detail="Embeddings not computed for this document")

    try:
        import numpy as _np
        from google import genai
    except ImportError:
        raise HTTPException(status_code=503, detail="Dependencias (google.genai, numpy) no instaladas.")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY no está configurada.")
    
    genai.configure(api_key=api_key)
    
    q_emb: Optional[List[float]] = None
    gen_client = None
    try:
        gen_client = genai.Client()
    except Exception:
        gen_client = None

    try:
        from google.genai import types as genai_types  # type: ignore
        query_cfg = genai_types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
    except Exception:
        query_cfg = None

    if gen_client is not None and hasattr(gen_client, "models") and hasattr(gen_client.models, "embed_content"):
        try:
            if query_cfg is not None:
                resp_q = gen_client.models.embed_content(model="gemini-embedding-001", contents=[body.query], config=query_cfg)
            else:
                resp_q = gen_client.models.embed_content(model="gemini-embedding-001", contents=[body.query])
            embeddings = getattr(resp_q, "embeddings", None) or (resp_q.get("embeddings") if isinstance(resp_q, dict) else None)
            if embeddings:
                first = embeddings[0]
                q_emb = getattr(first, "values", None) or (first.get("values") if isinstance(first, dict) else None)
                if q_emb is None:
                    q_emb = getattr(first, "embedding", None) or (first.get("embedding") if isinstance(first, dict) else None)
        except Exception as e:
            logger.debug("client.models.embed_content para query falló: %s", e, exc_info=True)

    if q_emb is None:
        try:
            resp_q2 = genai.embed_content(model="gemini-embedding-001", content=body.query, task_type="RETRIEVAL_QUERY")
            q_emb = resp_q2.get("embedding") if isinstance(resp_q2, dict) else getattr(resp_q2, "embedding", None)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Embedding query failed: {e}")

    if q_emb is None:
        raise HTTPException(status_code=502, detail="No se pudo obtener embedding para la query")

    hits = []
    for ch in index.get("chunks", []):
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

            llm_client = gen_client
            if llm_client is None:
                try:
                    llm_client = genai.Client()
                except Exception:
                    genai.configure(api_key=api_key)
                    llm_client = genai.Client()

            resp = llm_client.models.generate_content(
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


# --- Role-specific wrappers -------------------------------------------------

@professor_router.post("/documents/upload", response_model=UploadResponse)
async def professor_upload_pdf(file: UploadFile = File(...)):
    return await upload_pdf(file)


@professor_router.get("/documents")
async def professor_list_documents():
    return await list_documents()


@professor_router.get("/documents/{doc_id}")
async def professor_get_document(doc_id: str):
    return await get_document(doc_id)


@professor_router.get("/documents/{doc_id}/file")
async def professor_download_file(doc_id: str):
    return await download_file(doc_id)


@professor_router.post("/documents/{doc_id}/embeddings/compute")
async def professor_compute_embeddings(doc_id: str):
    return await compute_embeddings(doc_id)


@professor_router.post("/documents/{doc_id}/evaluate", response_model=EvalResponse)
async def professor_evaluate_doc(doc_id: str, body: EvalRequest):
    return await evaluate_doc(doc_id, body)


router.include_router(professor_router)
