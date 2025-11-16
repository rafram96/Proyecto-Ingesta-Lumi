import os
import logging
import asyncio
import time
from typing import Optional

from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.engine.url import make_url

try:
    import google.generativeai as genai
except Exception:
    genai = None

from infrastructure.config import settings
from infrastructure.database.database import engine

API_ROOT = os.getenv("API_ROOT_PATH", "")

app = FastAPI(title="RAG System API", version="1.0.0", root_path=API_ROOT)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter(prefix="/grupo3-rag")


class PromptRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 500


class LLMResponse(BaseModel):
    response: str
    model: str


class DBHealthResponse(BaseModel):
    status: str
    latency_ms: float
    database: dict


class DBInfoResponse(BaseModel):
    status: str
    database: dict


def _get_gemini_client():
    if genai is None:
        raise RuntimeError("google.generativeai SDK not installed")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")

    # genai.Client exists in newer SDKs
    try:
        client = genai.Client()
    except Exception:
        # Fallback: configure global
        genai.configure(api_key=api_key)
        client = genai

    return client


@router.get("/health")
async def health():
    return {"status": "ok"}


def _database_metadata() -> dict:
    try:
        url = make_url(settings.DATABASE_URL)
        return {
            "driver": url.get_driver_name(),
            "database": url.database,
            "host": url.host,
            "port": url.port,
        }
    except Exception:
        return {"database": "unknown"}


async def _ping_database() -> float:
    start = time.perf_counter()

    def _run_ping():
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

    await asyncio.to_thread(_run_ping)
    elapsed = (time.perf_counter() - start) * 1000
    return round(elapsed, 2)


@router.get("/health/db", response_model=DBHealthResponse)
async def db_health():
    try:
        latency = await _ping_database()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unreachable: {exc}")

    return DBHealthResponse(status="ok", latency_ms=latency, database=_database_metadata())


@router.get("/health/db/info", response_model=DBInfoResponse)
async def db_health_info():
    def _fetch_info():
        with engine.connect() as connection:
            current_db = connection.execute(text("SELECT current_database()"))
            db_name = current_db.scalar() or "unknown"
            server_version = connection.execute(text("SHOW server_version")).scalar()
            search_path = connection.execute(text("SHOW search_path")).scalar()
        return {
            "name": db_name,
            "server_version": server_version,
            "search_path": search_path,
        }

    try:
        info = await asyncio.to_thread(_fetch_info)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database info unavailable: {exc}")

    payload = _database_metadata()
    payload.update(info)
    return DBInfoResponse(status="ok", database=payload)


@router.post("/llm/generate", response_model=LLMResponse)
async def generate(request: PromptRequest):
    """Genera texto usando Google Gemini (genai).

    Esta implementación maneja errores del SDK de forma robusta y
    evita acceder a variables locales no inicializadas.
    """
    # Validaciones básicas
    try:
        from google import genai
    except Exception:
        raise HTTPException(status_code=503, detail="google.genai SDK is not installed")

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not set")

    # Llamada al SDK en hilo de bloqueo para no bloquear el event loop
    def call_genai():
        try:
            # Intentar crear un cliente (algunas versiones usan genai.Client())
            try:
                client = genai.Client()
            except Exception:
                # Si la creación falla, configurar y volver a intentar
                try:
                    genai.configure(api_key=api_key)
                except Exception:
                    # genai.configure puede no existir en todas las versiones
                    pass
                # Reintentar obtener client; si no existe, usar genai como fallback
                client = genai.Client() if hasattr(genai, "Client") else genai

            # Ejecutar la llamada (algunos SDKs exponen client.models.generate_content)
            if hasattr(client, "models"):
                resp = client.models.generate_content(
                    model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"),
                    contents=request.prompt,
                )
            else:
                # Fallback genai usage
                resp = client.generate_content(
                    model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"),
                    contents=request.prompt,
                )
        except Exception as e:
            # Normalizar y propagar error para que el hilo lo devuelva
            raise RuntimeError(f"genai call failed: {e}")

        # Extraer texto de forma robusta
        try:
            text = getattr(resp, "text", None)
            if text:
                return str(text)

            if isinstance(resp, dict):
                candidates = resp.get("candidates") or []
                if candidates and isinstance(candidates[0], dict):
                    return candidates[0].get("content") or candidates[0].get("text") or ""
                return resp.get("text") or str(resp)

            return str(resp)
        except Exception as e:
            raise RuntimeError(f"failed to extract text from genai response: {e}")

    try:
        text = await asyncio.to_thread(call_genai)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=f"Error calling Gemini: {e}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Unexpected error calling Gemini: {e}")

    return LLMResponse(response=text, model=os.getenv("RAG_LLM_MODEL", "gemini-2.5-flash"))


app.include_router(router)

# Documents endpoints (upload PDFs, compute embeddings, evaluate)
try:
    from infrastructure.api.documents import router as documents_router
    app.include_router(documents_router)
except Exception:
    # If import fails, continue without documents router to avoid app crash
    logger = logging.getLogger(__name__)
    logger.warning("Could not include documents router: documents module missing or has errors")

try:
    from infrastructure.api.chats import router as chats_router
    app.include_router(chats_router)
except Exception:
    logger = logging.getLogger(__name__)
    logger.warning("Could not include chats router: chats module missing or has errors")

try:
    from infrastructure.api.evaluations import router as evaluations_router
    app.include_router(evaluations_router)
except Exception:
    logger = logging.getLogger(__name__)
    logger.warning("Could not include evaluations router: module missing or has errors")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("API_PORT", 7001))
    host = os.getenv("API_HOST", "0.0.0.0")
    uvicorn.run("infrastructure.api.fastapi_app:app", host=host, port=port, reload=False)
