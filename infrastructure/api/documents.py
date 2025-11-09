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
    """
    Calcula los embeddings para todos los chunks de un documento en un solo lote (batch).
    Es más eficiente y robusto que el procesamiento individual.
    """
    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")

    # 1. Recopilar todos los chunks que aún no tienen embedding
    chunks_to_process = [chunk for chunk in index.get("chunks", []) if not chunk.get("embedding")]
    
    if not chunks_to_process:
        return {"doc_id": doc_id, "status": "All chunks already have embeddings."}

    texts_to_embed = [chunk["text"] for chunk in chunks_to_process]

    # 2. Preparar la llamada al SDK de Gemini
    try:
        from google import genai
    except ImportError:
        raise HTTPException(status_code=503, detail="google.genai SDK no está instalado.")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY no está configurada.")
    
    model_name = "gemini-embedding-001"

    def embed_batch():
        """Función síncrona para ejecutar en un hilo separado."""
        try:
            genai.configure(api_key=api_key)
            
            # Realizar una única llamada para todos los textos
            result = genai.embed_content(
                model=model_name,
                content=texts_to_embed,
                task_type="RETRIEVAL_DOCUMENT"  # 'RETRIEVAL_DOCUMENT' es ideal para RAG
            )
            
            return result['embedding']
        except Exception as e:
            logger.error(f"Error en la llamada batch a Gemini: {e}", exc_info=True)
            raise RuntimeError(f"Gemini API call failed: {e}")

    # 3. Ejecutar la llamada en lote en un hilo para no bloquear la aplicación
    try:
        embeddings_list = await asyncio.to_thread(embed_batch)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))

    if len(embeddings_list) != len(chunks_to_process):
        raise HTTPException(status_code=500, detail="Error: El número de embeddings devueltos no coincide con el número de chunks enviados.")

    # 4. Asignar los embeddings a sus chunks correspondientes
    for chunk, embedding in zip(chunks_to_process, embeddings_list):
        chunk["embedding"] = embedding

    # 5. Actualizar el índice y guardarlo
    index["embeddings_computed"] = True
    index["status"] = "embeddings_done"
    _save_index(doc_dir, index)

    return {
        "doc_id": doc_id,
        "status": "Embeddings computed successfully.",
        "chunks_processed": len(chunks_to_process)
    }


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
    
    try:
        # Generar embedding para la consulta (query)
        result = genai.embed_content(
            model="gemini-embedding-001",
            content=body.query,
            task_type="RETRIEVAL_QUERY" # Usar 'RETRIEVAL_QUERY' para las consultas
        )
        q_emb = result['embedding']
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding query failed: {e}")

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

            gen_client = client
            if gen_client is None:
                try:
                    gen_client = genai.Client()
                except Exception:
                    genai.configure(api_key=api_key)
                    gen_client = genai.Client()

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
