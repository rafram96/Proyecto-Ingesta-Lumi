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

router = APIRouter(prefix="/grupo3-rag/documents", tags=["Documents"])

DATA_DIR = Path("data/documents")
DATA_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("documents")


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
    file_path = doc_dir / "file.pdf"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(file_path), filename=file_path.name, media_type='application/pdf')


# Robust helpers to work with multiple SDK shapes
def _extract_embedding_from_resp(resp):
    if resp is None:
        return None
    # dict-like
    if isinstance(resp, dict):
        data = resp.get("data") or resp.get("embeddings") or resp.get("results") or []
        if data and isinstance(data[0], dict):
            return data[0].get("embedding") or data[0].get("vector") or data[0].get("values")
        if "embedding" in resp:
            return resp.get("embedding")
    # object-like
    if hasattr(resp, "data"):
        data = getattr(resp, "data")
        if data:
            first = data[0]
            if hasattr(first, "embedding"):
                return getattr(first, "embedding")
            if isinstance(first, dict) and "embedding" in first:
                return first["embedding"]
    if hasattr(resp, "embedding"):
        return getattr(resp, "embedding")
    # list/tuple of numbers
    if isinstance(resp, (list, tuple)) and resp and all(isinstance(x, (int, float)) for x in resp):
        return list(resp)
    return resp


def _call_embedding(genai, client, model, text):
    errs = []
    # 0) Prefer the newer models.embed_content API returning .embeddings[].values
    try:
        # lazy import types because not all SDKs expose it at top-level
        try:
            from google.genai import types as _types
        except Exception:
            _types = None

        # client.models.embed_content
        if client is not None and hasattr(client, "models") and hasattr(client.models, "embed_content"):
            try:
                cfg = None
                if _types is not None:
                    try:
                        cfg = _types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
                    except Exception:
                        cfg = None
                if cfg is not None:
                    resp = client.models.embed_content(model=model, contents=[text], config=cfg)
                else:
                    resp = client.models.embed_content(model=model, contents=[text])
                embeds = getattr(resp, "embeddings", None)
                if embeds and len(embeds) > 0:
                    first = embeds[0]
                    # prefer .values attribute
                    if hasattr(first, "values"):
                        return list(getattr(first, "values"))
                    if isinstance(first, dict) and "values" in first:
                        return first["values"]
                # fallback to generic extractor
                return _extract_embedding_from_resp(resp)
            except Exception as e:
                errs.append(f"client.models.embed_content: {e}")

        # try genai.models.embed_content (module-level)
        if hasattr(genai, "models") and hasattr(genai.models, "embed_content"):
            try:
                cfg = None
                if _types is not None:
                    try:
                        cfg = _types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
                    except Exception:
                        cfg = None
                if cfg is not None:
                    resp = genai.models.embed_content(model=model, contents=[text], config=cfg)
                else:
                    resp = genai.models.embed_content(model=model, contents=[text])
                embeds = getattr(resp, "embeddings", None)
                if embeds and len(embeds) > 0:
                    first = embeds[0]
                    if hasattr(first, "values"):
                        return list(getattr(first, "values"))
                    if isinstance(first, dict) and "values" in first:
                        return first["values"]
                return _extract_embedding_from_resp(resp)
            except Exception as e:
                errs.append(f"genai.models.embed_content: {e}")
    except Exception as e:
        errs.append(f"embed_content branch failed: {e}")

    # 1) client.embeddings.create
    try:
        if client is not None and hasattr(client, "embeddings"):
            resp = client.embeddings.create(model=model, input=text)
            return _extract_embedding_from_resp(resp)
    except Exception as e:
        errs.append(f"client.embeddings.create: {e}")
    # 2) genai.embeddings.create
    try:
        if hasattr(genai, "embeddings"):
            resp = genai.embeddings.create(model=model, input=text)
            return _extract_embedding_from_resp(resp)
    except Exception as e:
        errs.append(f"genai.embeddings.create: {e}")
    # 3) genai.create_embeddings
    try:
        if hasattr(genai, "create_embeddings"):
            resp = genai.create_embeddings(model=model, input=text)
            return _extract_embedding_from_resp(resp)
    except Exception as e:
        errs.append(f"genai.create_embeddings: {e}")
    # 4) client.create_embedding(s)
    try:
        if client is not None and hasattr(client, "create_embedding"):
            resp = client.create_embedding(model=model, input=text)
            return _extract_embedding_from_resp(resp)
        if client is not None and hasattr(client, "create_embeddings"):
            resp = client.create_embeddings(model=model, input=text)
            return _extract_embedding_from_resp(resp)
    except Exception as e:
        errs.append(f"client.create_embedding(s): {e}")
    raise RuntimeError("Embedding call failed; attempts: " + " | ".join(errs))


@router.post("/{doc_id}/embeddings/compute")
async def compute_embeddings(doc_id: str):
    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")

    try:
        from google import genai
    except Exception:
        raise HTTPException(status_code=503, detail="google.genai SDK is not installed")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not set")

    model = os.getenv("RAG_EMBEDDING_MODEL", "gemini-embedding-001")

    client = None
    try:
        client = genai.Client()
    except Exception:
        try:
            genai.configure(api_key=api_key)
            client = genai.Client()
        except Exception:
            client = None

    for chunk in index.get("chunks", []):
        if chunk.get("embedding"):
            continue
        try:
            emb = await asyncio.to_thread(_call_embedding, genai, client, model, chunk["text"])
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Embedding error: {e}")
        chunk["embedding"] = emb

    index["embeddings_computed"] = True
    index["status"] = "embeddings_done"
    _save_index(doc_dir, index)
    return {"doc_id": doc_id, "embeddings": len(index.get("chunks", []))}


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
    except Exception:
        raise HTTPException(status_code=503, detail="numpy not installed")

    try:
        from google import genai
    except Exception:
        raise HTTPException(status_code=503, detail="google.genai SDK is not installed")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not set")

    model = os.getenv("RAG_EMBEDDING_MODEL", "gemini-embedding-001")

    client = None
    try:
        client = genai.Client()
    except Exception:
        try:
            genai.configure(api_key=api_key)
            client = genai.Client()
        except Exception:
            client = None

    try:
        q_emb = await asyncio.to_thread(_call_embedding, genai, client, model, body.query)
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
