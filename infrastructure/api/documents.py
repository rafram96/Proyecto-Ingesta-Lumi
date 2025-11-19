from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Dict, List, Optional
from pathlib import Path
import shutil
import re
import uuid
import json
import os
import asyncio
import logging

router = APIRouter(prefix="/grupo3-rag/documents", tags=["Documents"])

DATA_DIR = Path("data/documents")
DATA_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("documents")

_SECTION_PATTERNS = [
    re.compile(r"^(cap[ií]tulo|unidad|sección)\s+[0-9]+(\.[0-9]+)*", re.IGNORECASE),
    re.compile(r"^[0-9]{1,2}(\.[0-9]{1,2})*\s+[A-ZÁÉÍÓÚÑ].+"),
]

AUTO_EMBED_ON_UPLOAD = os.getenv("AUTO_EMBED_ON_UPLOAD", "false").lower() in ("1", "true", "yes")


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


def _save_index(doc_dir: Path, index: dict):
    with (doc_dir / "index.json").open("w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)


def _load_index(doc_dir: Path):
    idx_path = doc_dir / "index.json"
    if not idx_path.exists():
        raise FileNotFoundError("Index not found")
    return json.loads(idx_path.read_text(encoding="utf-8"))


def _find_doc_dir_by_filename(filename: str) -> Optional[Path]:
    for doc_dir in DATA_DIR.iterdir():
        if not doc_dir.is_dir():
            continue
        idx_path = doc_dir / "index.json"
        if not idx_path.exists():
            continue
        try:
            meta = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("filename") == filename:
            return doc_dir
    return None


def _summarize_sections(chunks: List[dict]) -> List[SectionSummary]:
    ordered_sections: List[str] = []
    counts: Dict[str, int] = {}
    for chunk in chunks:
        section = (chunk.get("section") or "General").strip() or "General"
        if section not in counts:
            counts[section] = 0
            ordered_sections.append(section)
        counts[section] += 1

    return [SectionSummary(name=sec, chunks=counts.get(sec, 0)) for sec in ordered_sections]


def _strip_embeddings(index: dict) -> dict:
    sanitized = dict(index)
    sanitized_chunks = []
    for chunk in index.get("chunks", []):
        sanitized_chunk = {k: v for k, v in chunk.items() if k != "embedding"}
        sanitized_chunks.append(sanitized_chunk)
    sanitized["chunks"] = sanitized_chunks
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


@router.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Solo se aceptan archivos PDF")

    existing_dir = _find_doc_dir_by_filename(file.filename)
    if existing_dir is not None:
        doc_id = existing_dir.name
        shutil.rmtree(existing_dir, ignore_errors=True)
    else:
        doc_id = uuid.uuid4().hex
    doc_dir = DATA_DIR / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    file_path = doc_dir / "file.pdf"
    content = await file.read()
    file_path.write_bytes(content)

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
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        full_text = "\n".join(pages)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF extraction error: {exc}")

    chunks = _chunk_text(full_text)
    index_chunks = []
    for idx, chunk in enumerate(chunks):
        index_chunks.append(
            {
                "chunk_id": f"c{idx}",
                "text": chunk["text"],
                "section": chunk.get("section", "General"),
                "embedding": None,
            }
        )

    index = {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunks": index_chunks,
        "embeddings_computed": False,
        "status": "stored",
    }
    _save_index(doc_dir, index)

    status_out = "stored"
    if AUTO_EMBED_ON_UPLOAD and index_chunks:
        try:
            await compute_embeddings(doc_id)
            status_out = "embeddings_done"
        except HTTPException as exc:  # pragma: no cover
            logger.warning("Auto compute embeddings falló para %s: %s", doc_id, exc.detail)

    return UploadResponse(doc_id=doc_id, chunks=len(index_chunks), status=status_out)


@router.get("/")
async def list_documents():
    docs = []
    for doc_dir in DATA_DIR.iterdir():
        if not doc_dir.is_dir():
            continue
        idx = doc_dir / "index.json"
        if not idx.exists():
            continue
        try:
            meta = json.loads(idx.read_text(encoding="utf-8"))
            docs.append(
                {
                    "doc_id": meta.get("doc_id"),
                    "filename": meta.get("filename"),
                    "status": meta.get("status"),
                }
            )
        except Exception:  # pragma: no cover
            docs.append({"doc_id": doc_dir.name, "status": "corrupt"})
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


@router.get("/{doc_id}/no-embeddings")
async def get_document_without_embeddings(doc_id: str):
    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")
    return _strip_embeddings(index)


@router.get("/{doc_id}/file")
async def download_file(doc_id: str):
    doc_dir = DATA_DIR / doc_id
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Document not found")

    file_path = doc_dir / "file.pdf"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(str(file_path), filename=file_path.name, media_type="application/pdf")


@router.get("/{doc_id}/chunks", response_model=DocumentChunksResponse)
async def document_chunks(doc_id: str):
    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")

    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")

    sections = _summarize_sections(index.get("chunks", []))
    chunks_payload = [
        ChunkSummary(
            chunk_id=chunk.get("chunk_id") or f"c{idx}",
            section=(chunk.get("section") or "General").strip() or "General",
            text=chunk.get("text", ""),
        )
        for idx, chunk in enumerate(index.get("chunks", []))
    ]

    return DocumentChunksResponse(
        doc_id=index.get("doc_id", doc_id),
        filename=index.get("filename", ""),
        status=index.get("status", "unknown"),
        sections=sections,
        chunks=chunks_payload,
    )


@router.get("/{doc_id}/sections")
async def list_sections(doc_id: str):
    doc_dir = DATA_DIR / doc_id
    if not doc_dir.exists():
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        index = _load_index(doc_dir)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Index not found")

    sections_payload = [
        summary.model_dump() for summary in _summarize_sections(index.get("chunks", []))
    ]
    return {"doc_id": doc_id, "sections": sections_payload}


@router.post("/{doc_id}/embeddings/compute")
async def compute_embeddings(doc_id: str):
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
                        results.append(list(values))
                    continue
                except Exception as exc:  # pragma: no cover
                    last_error = exc
                    logger.debug("client.models.embed_content falló: %s", exc, exc_info=True)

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
                            resp2 = client.models.embed_content(model=model_name, contents=[text])
                    except TypeError:
                        if embed_cfg is not None:
                            resp2 = client.models.embed_content(
                                model=model_name,
                                content=text,
                                config=embed_cfg,
                            )
                        else:
                            resp2 = client.models.embed_content(model=model_name, content=text)

                    vector = _extract_single_embedding(resp2)
                    if not vector:
                        raise RuntimeError(
                            f"Gemini no devolvió embedding (fallback). Resp: {resp2!r}"
                        )
                    results.append(list(vector))
            except Exception as exc2:  # pragma: no cover
                msg = f"Fallo obteniendo embeddings (primario: {last_error}; fallback: {exc2})"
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

    return {
        "doc_id": doc_id,
        "status": "Embeddings computed successfully.",
        "chunks_processed": len(pending_chunks),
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
        kwargs = {"model": "gemini-embedding-001", "contents": [body.query]}
        if query_cfg is not None:
            kwargs["config"] = query_cfg
        resp_q = gen_client.models.embed_content(**kwargs)
        q_emb = _extract_single_embedding(resp_q)
    except Exception as exc:
        logger.debug("client.models.embed_content para query falló: %s", exc, exc_info=True)

    if q_emb is None:
        try:
            resp_q2 = gen_client.models.embed_content(
                model="gemini-embedding-001",
                contents=[body.query],
            )
            q_emb = _extract_single_embedding(resp_q2)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Embedding query failed: {exc}")

    if q_emb is None:
        raise HTTPException(status_code=502, detail="No se pudo obtener embedding para la query")

    hits = []
    for chunk in index.get("chunks", []):
        emb = chunk.get("embedding")
        if not emb:
            continue
        a = _np.array(emb, dtype=float)
        b = _np.array(q_emb, dtype=float)
        score = float(a.dot(b) / (_np.linalg.norm(a) * _np.linalg.norm(b) + 1e-8))
        hits.append({"chunk_id": chunk["chunk_id"], "text": chunk["text"], "score": score})

    hits_sorted = sorted(hits, key=lambda x: x["score"], reverse=True)[: body.top_k]
    eval_text = None

    if body.use_llm:
        try:
            prompt_parts = [f"Query: {body.query}\n\nTop context:\n"]
            for hit in hits_sorted:
                prompt_parts.append(f"- {hit['text']}\n")
            prompt = "\n".join(prompt_parts) + "\n\nProvide a short evaluation/answer."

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
    return EvalResponse(doc_id=doc_id, hits=hits_out, evaluation=eval_text)


