import os
import logging
import asyncio
import time
from typing import Optional, List

from fastapi import FastAPI, APIRouter, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import text, inspect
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


class DBTableInfo(BaseModel):
    schema: str
    table: str
    columns: List[str]
    rows: int


class DBTablePreview(BaseModel):
    schema: str
    table: str
    rows_returned: int
    total_rows: int
    data: List[dict]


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


def _non_system_schemas(insp) -> List[str]:
    excluded = {"information_schema", "pg_catalog"}
    return [schema for schema in insp.get_schema_names() if schema not in excluded]


@router.get("/health/db/tables", response_model=List[DBTableInfo])
async def db_tables(
    schema: Optional[str] = Query(default=None, description="Schema específico a inspeccionar"),
):
    def _collect_tables():
        insp = inspect(engine)
        target_schemas = [schema] if schema else _non_system_schemas(insp)
        info: List[DBTableInfo] = []
        with engine.connect() as connection:
            for sch in target_schemas:
                tables = insp.get_table_names(schema=sch)
                for table in tables:
                    columns = [col["name"] for col in insp.get_columns(table, schema=sch)]
                    stmt = text(f'SELECT COUNT(*) FROM "{sch}"."{table}"')
                    row_count = connection.execute(stmt).scalar() or 0
                    info.append(DBTableInfo(schema=sch, table=table, columns=columns, rows=row_count))
        return info

    try:
        return await asyncio.to_thread(_collect_tables)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not list tables: {exc}")


@router.get("/health/db/table/{table_name}", response_model=DBTablePreview)
async def db_table_preview(
    table_name: str,
    schema: Optional[str] = Query(default=None, description="Schema al que pertenece la tabla"),
    limit: int = Query(default=10, ge=1, le=100, description="Número máximo de filas a devolver"),
    email: Optional[str] = Query(
        default=None,
        description="Filtro exacto por correo (solo aplica para la tabla 'usuario')",
    ),
):
    def _preview():
        insp = inspect(engine)
        target_schema = schema
        if target_schema is None:
            for sch in _non_system_schemas(insp):
                if table_name in insp.get_table_names(schema=sch):
                    target_schema = sch
                    break

        if target_schema is None or table_name not in insp.get_table_names(schema=target_schema):
            raise ValueError("Tabla no encontrada en los esquemas disponibles")

        filters = []
        params = {"limit": limit}
        if email and table_name.lower() == "usuario":
            filters.append("email = :email")
            params["email"] = email

        where_clause = f" WHERE {' AND '.join(filters)}" if filters else ""

        with engine.connect() as connection:
            data_stmt = text(
                f'SELECT * FROM "{target_schema}"."{table_name}"{where_clause} LIMIT :limit'
            ).bindparams(**params)
            rows = connection.execute(data_stmt).mappings().all()
            preview_rows = [dict(row) for row in rows]

            count_stmt = text(
                f'SELECT COUNT(*) FROM "{target_schema}"."{table_name}"{where_clause}'
            ).bindparams(**{k: v for k, v in params.items() if k != "limit"})
            total_rows = connection.execute(count_stmt).scalar() or 0

        return DBTablePreview(
            schema=target_schema,
            table=table_name,
            rows_returned=len(preview_rows),
            total_rows=total_rows,
            data=preview_rows,
        )

    try:
        preview = await asyncio.to_thread(_preview)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"No se pudo consultar la tabla: {exc}")

    return preview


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
